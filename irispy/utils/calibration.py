"""
Mask, calibrate and subtract the background of IRIS cubes.
"""

import numpy as np

import astropy.units as u
from astropy import constants
from astropy.nddata import StdDevUncertainty
from astropy.time import Time

from irispy._wcs import _celestial_frame_from_cube, _raster_epoch
from irispy.sji import SJICube
from irispy.spectrograph import SpectrogramCube
from irispy.utils._spectral import _fit_background, check_positive_scalar, in_ranges, make_map_cube, standard_deviation
from irispy.utils.constants import DN_UNIT, RADIANCE_UNIT, RADIANCE_UNIT_PER_HZ
from irispy.utils.response import _interpolated_effective_area, get_latest_response
from irispy.utils.utils import _in_memory, _saturated_pixels

__all__ = [
    "calculate_dn_to_radiance_factor",
    "mask_raster_region",
    "radiation_temperature",
    "radiometric_calibration",
    "subtract_background",
]


def mask_raster_region(cube, bottom_left, top_right, *, time_range=None):
    """
    Mask the spectra of a raster that are outside a region of the sky.

    ``cube.crop`` returns a rectangular cutout that can include spectra outside the region.
    This function masks them and keeps the shape of the cube.

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube`
        One spectral window of a raster, not binned along the slit.
    bottom_left, top_right : `astropy.coordinates.SkyCoord`
        Two scalar coordinates at opposite corners of the sky region. Pixels that touch the boundary are included.
    time_range : pair of `astropy.time.Time`, optional
        Also mask exposures that do not overlap this interval. Anything `astropy.time.Time` reads
        as two times works, such as two ISO strings.

    Returns
    -------
    `irispy.spectrograph.SpectrogramCube`
        A new cube that shares the data of ``cube``. Pixels outside the region or time interval are
        masked in addition to the pixels that were already masked.

    Raises
    ------
    TypeError
        If the input is not one spectral window of a raster.
    ValueError
        If a corner or time is masked, a corner is not finite, the slit rows are binned, or no exposure
        covers the region.
    """
    # Reject a raster collection, a mosaic or a slit-jaw cube
    if not getattr(cube, "_raster_binning", None):
        msg = "Select a spectral window of a raster first, for example raster['Si IV 1403']."
        raise TypeError(msg)
    time_range = None if time_range is None else Time(time_range)
    # Astropy ignores the mask and would use the value under it
    if any(limit is not None and np.any(limit.mask) for limit in (bottom_left, top_right, time_range)):
        msg = "The corners and times of the region cannot be masked."
        raise ValueError(msg)
    frame = _celestial_frame_from_cube(cube)
    corners = [point.transform_to(frame) for point in (bottom_left, top_right)]
    start, stop = (None, None) if time_range is None else (time_range - _raster_epoch(cube)).sec
    selected = cube._exposure_overlap(start, stop, sky=True)
    covered = cube._slit_coverage(*[(p.Tx.arcsec, p.Ty.arcsec) for p in corners], selected)
    inside = np.zeros((*selected.shape, covered.shape[1]), dtype=bool)
    inside[selected] = covered
    names = cube.wcs.low_level_wcs.pixel_axis_names
    if "slit row" not in names:
        inside = inside[..., 0]
    if "wavelength" in names:
        inside = inside[..., None]
    result = cube[...]
    result.mask = np.broadcast_to(~inside, cube.shape).copy() if result.mask is None else result.mask | ~inside
    # The burst finders use saturated pixels although they are masked, so remove the marks outside the region.
    if np.shape(cube.meta.get("saturated")) == cube.shape:
        result.meta["saturated"] = cube.meta["saturated"] & inside
    return result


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
    index = np.flatnonzero(in_ranges(wavelengths, wavelength_ranges))
    cube = _in_memory(cube)
    background = _fit_background(cube, wavelengths, index, degree)
    # Saturated pixels keep their value where there is no fit
    background[np.isnan(background) & _saturated_pixels(cube)] = 0
    values = np.subtract(cube.data, background, out=background)
    return make_map_cube(cube, values, cube.unit, uncertainty=cube.uncertainty)
