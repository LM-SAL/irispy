"""
Calibrate IRIS cubes, estimate their uncertainty and subtract their background.
"""

import numpy as np

import astropy.units as u
from astropy import constants
from astropy.nddata import StdDevUncertainty

from irispy._wcs import _wavelength_indices
from irispy.sji import SJICube
from irispy.spectrograph import SpectrogramCube
from irispy.utils._pixels import _boolean_mask, _in_memory, _saturated_pixels
from irispy.utils._spectral import check_positive_scalar, make_map_cube, standard_deviation
from irispy.utils.constants import DN_UNIT, RADIANCE_UNIT, RADIANCE_UNIT_PER_HZ
from irispy.utils.response import _interpolated_effective_area, get_latest_response

__all__ = [
    "calculate_dn_to_radiance_factor",
    "calculate_uncertainty",
    "radiation_temperature",
    "radiometric_calibration",
    "subtract_background",
]


@u.quantity_input
def radiometric_calibration(
    cube: SpectrogramCube | SJICube,
    *,
    line: u.AA = None,
) -> SpectrogramCube | SJICube:
    """
    Convert a cube from DN to radiance.

    The data are divided by their exposure times and converted with the effective areas at the
    observation time (`~irispy.utils.response.get_latest_response`).
    Calibrate spectra before binning wavelengths. Slit rows, or the pixels of slit-jaw images, can be
    averaged before or after calibration.

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube` | `irispy.sji.SJICube`
        The input cube to be calibrated, in DN.
    line : `astropy.units.Quantity`, optional
        Only for slit-jaw cubes. If all counts come from one line, pass its wavelength to get the
        line intensity in :math:`erg s^{-1} sr^{-1} cm^{-2}`. The default, `None`, assumes a continuum that
        is flat across the passband and gives :math:`erg s^{-1} sr^{-1} cm^{-2} Å^{-1}`.
        See :ref:`irispy-tutorial-calibration` for when to use each.

    Returns
    -------
    `irispy.spectrograph.SpectrogramCube` or `irispy.sji.SJICube`
        New cube with the data type and mask of ``cube``, in :math:`erg s^{-1} sr^{-1} cm^{-2} Å^{-1}`,
        or :math:`erg s^{-1} sr^{-1} cm^{-2}` for a slit-jaw cube with ``line``.
        Pixels with zero exposure time have NaN radiance and uncertainty.
        Spectra are NaN, but not masked, where the response has no effective area: outside
        1331-1359 Å and 1388-1408 Å in the FUV and 2782-2835 Å in the NUV. An example is the blue end
        of a full-CCD Si IV 1394 window.

    Raises
    ------
    ValueError
        If the cube has no observation time, is already calibrated or corrected for
        exposure time, is binned in wavelength, or has images that are not from an IRIS
        slit-jaw passband. Also if ``line`` is given for spectra, is not a single wavelength,
        or is where the passband has no effective area.

    Notes
    -----
    For spectra, this uses the method and units of SolarSoft's `iris_calib_spectrum.pro <https://hesperia.gsfc.nasa.gov/ssw/iris/idl/lmsal/iris2/iris_calib_spectrum.pro>`__.
    It takes the dispersion, plate scale and exposure times from the cube, while the IDL routine uses fixed
    values and keywords. It gives NaN where the IDL routine gives infinities.
    The NRL routine `iris_calib.pro <https://hesperia.gsfc.nasa.gov/ssw/iris/idl/nrl/iris_calib.pro>`__
    gives the intensity of a whole line, in :math:`erg s^{-1} sr^{-1} cm^{-2}`. To compare with it, sum the
    calibrated spectra over the line and multiply by ``abs(cube.spectral_dispersion)``.
    """
    # apply_exposure_time_correction uses the same check
    if u.s in cube.unit.decompose().bases:
        msg = f"The cube must be in DN, not {cube.unit}; do not correct or calibrate it first"
        raise ValueError(msg)
    if line is not None and not line.isscalar:
        msg = f"line must be one wavelength, not {line}"
        raise ValueError(msg)
    if isinstance(cube, SJICube):
        return _calibrate_sji(cube, line)
    if line is not None:
        msg = "line is for slit-jaw cubes; spectra are calibrated at each of their wavelengths"
        raise ValueError(msg)
    solid_angle = cube.solid_angle
    if factors := cube._raster_binning:
        if factors["wavelength"] > 1:
            msg = "Calibrate spectra before binning along the wavelength axis."
            raise ValueError(msg)
        # Binned pixels are means in DN, so use the solid angle of one detector row.
        solid_angle /= factors["slit row"]
    wavelength = cube.axis_world_coords(cube.wavelength_axis)[0]

    def conversion(date):
        return calculate_dn_to_radiance_factor(
            iris_response=get_latest_response(date),
            wavelength=wavelength,
            detector_band=cube.meta.detector_band,
            spectral_dispersion=cube.spectral_dispersion,
            solid_angle=solid_angle,
        )

    dates = cube.meta.date_reference
    if dates is None or dates.isscalar:
        factor = conversion(dates)
    else:
        # Each raster has its own response even when only one step per raster remains.
        factor = np.stack([conversion(date) for date in dates])
        factor = factor.reshape(len(dates), *([1] * (cube.data.ndim - 2)), -1)
    return _calibrate(cube, factor, RADIANCE_UNIT)


def _calibrate(cube, factor, unit):
    # Multiply cube by factor, which converts DN or photons per second to unit, and divide by the exposure times.
    # Keep the data type of cube. The exposure axes come before the slit and wavelength axes.
    exposure_time = cube.exposure_time.to_value(u.s)
    exposure_time = exposure_time.reshape(exposure_time.shape + (1,) * (cube.data.ndim - exposure_time.ndim))
    exposure_time = np.where(exposure_time == 0, np.nan, exposure_time)
    factor = ((cube.unit / u.s * factor).to_value(unit) / exposure_time).astype(cube.data.dtype)
    cube = _in_memory(cube)
    sigma = standard_deviation(cube, dtype=None)
    uncertainty = None if sigma is None else StdDevUncertainty(sigma * factor)
    # NDCube arithmetic would deep-copy the meta and, through the coordinates, the whole cube
    return make_map_cube(cube, cube.data * factor, unit, uncertainty=uncertainty)


def _calibrate_sji(cube, line):
    response = get_latest_response(cube.meta.date_reference)
    # NAME_SJI holds the first three digits of each passband, "133" to "283"
    names = [name.decode() for name in response["NAME_SJI"]]
    if cube.meta.spectral_window[:3] not in names:
        msg = f"There is no IRIS slit-jaw response for {cube.meta.spectral_window}"
        raise ValueError(msg)
    band = names.index(cube.meta.spectral_window[:3])
    area, wavelength = response["AREA_SJI"][band], response["LAMBDA"]
    # The intensity for one detected photon, times the exposure time t and the solid angle Ω
    if line is None:
        # DN2PHOT DN = t Ω ∫ A(λ) I_λ λ / (hc) dλ, solved for a constant I_λ
        per_photon = constants.h * constants.c / np.trapezoid(area * wavelength, wavelength)
        unit = RADIANCE_UNIT
    else:
        # Wavelengths outside the response table have no effective area
        line_area = np.interp(line, wavelength, area, left=0, right=0)
        if not line_area > 0:
            msg = f"The {cube.meta.spectral_window} slit-jaw passband has no effective area at line={line}"
            raise ValueError(msg)
        per_photon = constants.h * constants.c / line / line_area
        unit = RADIANCE_UNIT * u.AA
    solid_angle = cube.meta["CDELT1"] * cube.meta["CDELT2"] * u.arcsec**2
    # The unit of the cube, DN_IRIS_SJI_<passband>, converts to photons with the same factor as DN2PHOT_SJI
    return _calibrate(cube, per_photon / u.photon / solid_angle, unit)


def radiation_temperature(cube: SpectrogramCube) -> SpectrogramCube:
    r"""
    Convert a radiometrically calibrated cube to radiation temperature.

    The radiation (or brightness) temperature is the temperature of the blackbody whose
    Planck function equals the observed specific intensity, :math:`I_\nu = B_\nu(T_\mathrm{rad})`
    (:cite:t:`rybicki1985`, Section 1.5). Inverting the Planck function at each wavelength gives

    .. math::

       T_\mathrm{rad} = \frac{h \nu / k}{\ln \left( 1 + 2 h \nu^3 / (c^2 I_\nu) \right)}.

    :cite:t:`leenaarts2013` and :cite:t:`pereira2013` express Mg II h & k and NUV
    intensities this way.

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube`
        Cube in radiance per unit wavelength or frequency, such as the output of
        `~irispy.utils.calibration.radiometric_calibration`.

    Returns
    -------
    `irispy.spectrograph.SpectrogramCube`
        New cube in K, with a `~astropy.nddata.StdDevUncertainty` if ``cube`` has an uncertainty.

    Notes
    -----
    * Do not use the `astropy.units.brightness_temperature` equivalency for this: it is the
      Rayleigh-Jeans limit, which is wrong by orders of magnitude in the UV.
    * The radiation temperature is not the gas temperature. They are equal only for optically thick
      radiation whose source function is the Planck function (:cite:t:`rybicki1985`, Sections 1.4
      and 1.5), which holds only approximately for Mg II h & k :cite:p:`leenaarts2013` and not at
      all for optically thin lines.
    * Pixels with zero, negative or NaN radiance are NaN and masked. Pixels of +Inf stay +Inf and
      are masked. The input mask is kept. Noise just above zero still gives several thousand kelvin.
    * The uncertainty is propagated to first order, so it is unreliable where it is comparable to the radiance.
    """
    wavelength = cube.axis_world_coords(cube.wavelength_axis)[0]
    try:
        to_radiance = cube.unit.to(RADIANCE_UNIT_PER_HZ, equivalencies=u.spectral_density(wavelength))
    except u.UnitConversionError:
        msg = (
            f"The cube must be in radiance per unit wavelength or frequency, not {cube.unit}; "
            "convert it with radiometric_calibration first"
        )
        raise ValueError(msg) from None
    frequency = wavelength.to(u.Hz, equivalencies=u.spectral())
    temperature_scale = (constants.h * frequency / constants.k_B).to_value(u.K)
    planck_scale = (2 * constants.h * frequency**3 / constants.c**2 / u.sr).to_value(RADIANCE_UNIT_PER_HZ)
    radiance = np.asarray(cube.data, dtype=float) * to_radiance
    sigma = standard_deviation(cube)
    uncertainty = None
    with np.errstate(divide="ignore", invalid="ignore"):
        temperature = np.where(radiance > 0, temperature_scale / np.log1p(planck_scale / radiance), np.nan)
        if sigma is not None:
            # First-order propagation with dT/dI from differentiating the expression above.
            derivative = temperature**2 * planck_scale / (temperature_scale * radiance * (radiance + planck_scale))
            uncertainty = StdDevUncertainty(derivative * sigma * to_radiance)
    return make_map_cube(cube, temperature, u.K, mask_invalid=True, uncertainty=uncertainty)


@u.quantity_input
def calculate_dn_to_radiance_factor(
    *,
    iris_response,
    wavelength: u.AA,
    detector_band,
    spectral_dispersion: u.AA,
    solid_angle: u.sr,
):
    """
    Calculate the factor that converts DN per second to spectral radiance.

    For a cube averaged along the slit with ``rebin``, pass the solid angle it had before, because its DN are means.
    Average along wavelength only after the calibration, because the response depends on wavelength.

    Parameters
    ----------
    iris_response: dict
        The IRIS response data loaded from `irispy.utils.response.get_latest_response`.
    wavelength: `astropy.units.Quantity`
        Wavelengths for which the factor is to be calculated.
    detector_band: `str`
        The detector band: ``"FUV"`` or ``"NUV"``. The detector names ``"FUV1"`` and ``"FUV2"`` also work.
    spectral_dispersion: scalar `astropy.units.Quantity`
        Wavelength interval of one pixel, in units such as Å.
    solid_angle: scalar `astropy.units.Quantity`
        Solid angle of one spatial pixel, in units such as sr or arcsec².

    Returns
    -------
    `astropy.units.Quantity`
        The factor at each wavelength. It converts DN/s of this detector to `~irispy.utils.constants.RADIANCE_UNIT`.
        Values outside the response range are NaN.

    Raises
    ------
    ValueError
        If the wavelength interval or solid angle is not a positive finite scalar.
    """
    check_positive_scalar(spectral_dispersion, "spectral_dispersion")
    check_positive_scalar(solid_angle, "solid_angle")
    area = _interpolated_effective_area(iris_response, detector_band, wavelength)
    photon_energy = constants.h * constants.c / wavelength / u.photon
    factor = photon_energy / spectral_dispersion / area / solid_angle
    # FUV1 and FUV2 share the DN unit of the FUV
    return factor.to(RADIANCE_UNIT / (DN_UNIT[detector_band[:3]] / u.s))


def subtract_background(cube, wavelength_ranges, *, degree=1):
    r"""
    Fit a polynomial to wavelength ranges without lines in each spectrum and subtract
    it.

    Only unmasked, finite pixels within ``wavelength_ranges`` determine the polynomial.
    The fitted background is then evaluated and subtracted at every wavelength in the spectrum.

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube`
        Input cube with a wavelength axis.
    wavelength_ranges : `astropy.units.Quantity`
        A ``(lower, upper)`` wavelength range without spectral lines, or an ``(n, 2)`` array of them.
    degree : `int`, optional
        Degree of the polynomial in wavelength, fitted by unweighted least squares.
        Defaults to 1, a straight line.

    Returns
    -------
    `irispy.spectrograph.SpectrogramCube`
        ``cube`` minus the fitted background, with the same mask, uncertainty and coordinates, in
        the floating-point type of the data: float32 for Level 2 data.
        Spectra with ``degree`` or fewer pixels to fit are NaN, except for their saturated pixels,
        which keep their value.

    Notes
    -----
    The uncertainty of the fitted background is not included in the result. It is correlated between the
    pixels of a spectrum, so it does not average out in a sum over wavelength. For a constant
    (``degree=0``) fitted to :math:`n` pixels of uncertainty :math:`\sigma`, it is :math:`\sigma / \sqrt{n}`.

    Saturated pixels (see :ref:`irispy-tutorial-saturated-data`) are left out of the fit and stay marked.
    """
    wavelengths = cube.axis_world_coords(cube.wavelength_axis)[0]
    index = np.flatnonzero(_in_ranges(wavelengths, wavelength_ranges))
    cube = _in_memory(cube)
    background = _fit_background(cube, wavelengths, index, degree)
    # Saturated pixels keep their value where there is no fit
    background[np.isnan(background) & _saturated_pixels(cube)] = 0
    values = np.subtract(cube.data, background, out=background)
    return make_map_cube(cube, values, cube.unit, uncertainty=cube.uncertainty)


def _in_ranges(wavelengths, wavelength_ranges):
    """
    Return a boolean array, `True` where ``wavelengths`` are inside any of
    ``wavelength_ranges``.

    Each range is ``(lower, upper)``, ends included. Ranges without any of the
    wavelengths are ignored. Raise a `ValueError` if no range has one.
    """
    wavelength_ranges = u.Quantity(wavelength_ranges)
    if not wavelength_ranges.unit.is_equivalent(u.AA):
        msg = f"wavelength_ranges must be wavelengths, such as [1401.5, 1402.0] * u.AA, not {wavelength_ranges}"
        raise u.UnitConversionError(msg)
    if wavelength_ranges.shape == (2,):
        wavelength_ranges = wavelength_ranges[np.newaxis]
    if wavelength_ranges.ndim != 2 or wavelength_ranges.shape[1] != 2:
        msg = "wavelength_ranges must have shape (2,) or (n, 2)"
        raise ValueError(msg)
    inside = np.zeros(wavelengths.shape, dtype=bool)
    for limits in wavelength_ranges:
        inside[_wavelength_indices(wavelengths, limits, allow_empty=True)] = True
    if not inside.any():
        msg = f"No wavelengths in any of the ranges: {wavelength_ranges}"
        raise ValueError(msg)
    return inside


def _fit_background(cube, wavelengths, index, degree):
    """
    Fit the background that `~irispy.utils.calibration.subtract_background` removes.

    The polynomial is fitted to the pixels ``index`` along the wavelength axis. The
    result has the shape of ``cube``. Spectra with ``degree`` or fewer pixels to fit are
    NaN.
    """
    wavelength_axis = cube.wavelength_axis
    # Wavelengths centered on the fitted pixels keep the fit well conditioned
    vander = np.polynomial.polynomial.polyvander((wavelengths - wavelengths[index].mean()).to_value(u.AA), degree)
    values = np.moveaxis(cube.data, wavelength_axis, -1)[..., index].astype(float)
    kept = np.isfinite(values)
    kept &= ~np.moveaxis(_boolean_mask(cube), wavelength_axis, -1)[..., index]
    # Subtract the first usable pixel of each spectrum, so that a constant spectrum gives residuals of exactly
    # zero. Rounding could make them slightly negative, and calculate_moments drops negative pixels.
    anchor = np.take_along_axis(values, np.argmax(kept, axis=-1)[..., np.newaxis], axis=-1)
    anchor = np.where(kept.any(axis=-1)[..., np.newaxis], anchor, 0.0)
    values = np.where(kept, values - anchor, 0)
    # The normal equations differ between spectra, as each has its own usable pixels
    normal = np.einsum("...k,ki,kj->...ij", kept, vander[index], vander[index], optimize=True)
    enough = kept.sum(axis=-1) > degree
    normal[~enough] = np.eye(degree + 1)
    rhs = np.einsum("...k,ki->...i", values, vander[index], optimize=True)
    coefficients = np.linalg.solve(normal, rhs[..., np.newaxis])[..., 0]
    # The background is as large as the cube, so store it in the floating-point type of the data. Evaluate it in
    # float64, in blocks of spectra, because float32 is not precise enough for polynomials of degree 3 and higher.
    background = np.empty((*coefficients.shape[:-1], len(vander)), np.promote_types(cube.data.dtype, np.float32))
    flat, flat_coefficients, flat_anchor = (
        background.reshape(-1, len(vander)),
        coefficients.reshape(-1, degree + 1),
        anchor.reshape(-1, 1),
    )
    for start in range(0, len(flat), 4096):
        block = slice(start, start + 4096)
        flat[block] = flat_anchor[block] + flat_coefficients[block] @ vander.T
    background[~enough] = np.nan
    return np.moveaxis(background, -1, wavelength_axis)


@u.quantity_input
def calculate_uncertainty(data: np.ndarray, readout_noise: u.photon, unit: u.UnitBase) -> np.ndarray:
    """
    Calculate the uncertainty of a given data array.

    Parameters
    ----------
    data : numpy.ndarray
        The data array.
    readout_noise : astropy.units.Quantity
        The readout noise, in a unit that is convertible to photon.
    unit : astropy.units.Unit
        The unit of ``data``, and of the result.

    Returns
    -------
    numpy.ndarray
        The standard deviation of each value from photon and readout noise, as plain
        numbers in ``unit``.
    """
    # Negative DN (dark-subtracted noise) have no photon noise, only readout noise
    photons = np.clip(data * unit.to(u.photon), 0, None)
    # A Python float keeps the data's dtype; a numpy scalar would promote float32 data to float64
    readout_photons = float(readout_noise.to_value(u.photon))
    return np.sqrt(photons + readout_photons**2) * u.photon.to(unit)
