"""
This module provides general utility functions called by code in spectrograph.
"""

import numpy as np

import astropy.units as u
from astropy import constants
from astropy.coordinates import SkyCoord
from astropy.nddata import StdDevUncertainty
from astropy.time import Time

from irispy._wcs import _celestial_frame_from_cube, _raster_epoch
from irispy.sji import SJICube
from irispy.spectrograph import SpectrogramCube, SpectrogramCubeSequence
from irispy.utils._spectral import _fit_background, check_scaled, make_map_cube, standard_deviation
from irispy.utils.constants import RADIANCE_UNIT, RADIANCE_UNIT_PER_HZ
from irispy.utils.response import get_interpolated_effective_area, get_latest_response
from irispy.utils.utils import _saturated_pixels

__all__ = [
    "calculate_dn_to_radiance_factor",
    "mask_raster_region",
    "radiation_temperature",
    "radiometric_calibration",
    "subtract_background",
]


def mask_raster_region(cube, bottom_left, top_right, *, time_range=None):
    """
    Mask spectra outside the observed part of a sky region.

    ``cube.crop`` returns a rectangular cutout that can include spectra outside the region.
    Apply the mask to exclude them without changing the shape of the cutout.

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube`
        Raster data before binning slit rows or steps.
    bottom_left, top_right : `astropy.coordinates.SkyCoord`
        Two scalar coordinates at opposite corners of the sky region. Pixels that touch the boundary are included.
    time_range : pair of `astropy.time.Time`, optional
        Two scalar times or a two-element time array. Keep exposures that overlap this interval, including its endpoints.

    Returns
    -------
    `irispy.spectrograph.SpectrogramCube`
        A new cube that shares the data and preserves the existing mask.
        It also masks pixels outside the region or time interval.

    Raises
    ------
    TypeError
        If the input is not a spectral cube, a corner is not a scalar SkyCoord or the interval lacks two Time values.
    ValueError
        If a coordinate is masked, a corner has no pointing or no exposure covers the region.
    """
    if not isinstance(cube, SpectrogramCube):
        msg = "Select a spectral window first, for example raster['Si IV 1403']."
        raise TypeError(msg)
    if not cube._raster_binning:
        msg = "Masking a sky region requires a raster with measured slit positions."
        raise ValueError(msg)
    if not all(isinstance(point, SkyCoord) and point.isscalar for point in (bottom_left, top_right)):
        msg = "Give each corner as a scalar SkyCoord."
        raise TypeError(msg)
    if bottom_left.mask or top_right.mask:
        msg = "Sky corners cannot be masked."
        raise ValueError(msg)
    frame = _celestial_frame_from_cube(cube)
    corners = [point.transform_to(frame) for point in (bottom_left, top_right)]
    interval = (None, None)
    if time_range is not None:
        if (
            isinstance(time_range, (tuple, list))
            and len(time_range) == 2
            and all(isinstance(t, Time) and t.isscalar for t in time_range)
        ):
            time_range = Time(time_range)
        if not isinstance(time_range, Time) or time_range.shape != (2,):
            msg = "Give time_range as two scalar Time values or a two-element Time array."
            raise TypeError(msg)
        if time_range.mask.any():
            msg = "Exposure interval endpoints cannot be masked."
            raise ValueError(msg)
        interval = (time_range - _raster_epoch(cube)).sec
    selected = cube._exposure_overlap(*interval, sky=True)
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
    # Burst searches explicitly include saturated samples despite their mask.
    if np.shape(cube.meta.get("saturated")) == cube.shape:
        result.meta["saturated"] = cube.meta["saturated"] & inside
    return result


@u.quantity_input
def radiometric_calibration(
    cube: SpectrogramCube | SpectrogramCubeSequence | SJICube,
    *,
    line: u.AA = None,
) -> SpectrogramCube | SpectrogramCubeSequence | SJICube:
    """
    Convert a cube or cube sequence from DN to radiance.

    The data are divided by their exposure times and converted with the effective areas at the
    observation time (`~irispy.utils.response.get_latest_response`).
    Calibrate spectra before binning along the wavelength axis or combining exposures.
    You can bin slit rows first with `numpy.mean` or `numpy.sum`. In both cases,
    the result is the mean spectral radiance over the contributing rows.

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube` | `irispy.spectrograph.SpectrogramCubeSequence` | `irispy.sji.SJICube`
        The input cube to be calibrated, in DN.
    line : `astropy.units.Quantity`, optional
        Slit-jaw cubes only: the wavelength of the one line all the counts come from, which gives the
        line intensity in :math:`erg s^{-1} sr^{-1} cm^{-2}`. Defaults to `None`, a continuum flat across
        the passband, which gives :math:`erg s^{-1} sr^{-1} cm^{-2} Å^{-1}`.
        :ref:`irispy-tutorial-calibration` says when each holds.

    Returns
    -------
    `irispy.spectrograph.SpectrogramCube`, `irispy.spectrograph.SpectrogramCubeSequence` or `irispy.sji.SJICube`
        New cube with the data type and mask of ``cube``, in :math:`erg s^{-1} sr^{-1} cm^{-2} Å^{-1}`,
        or :math:`erg s^{-1} sr^{-1} cm^{-2}` for a slit-jaw cube with ``line``.
        Pixels with zero exposure time have NaN radiance and uncertainty.
        Spectra are NaN, but not masked, where the response has no effective area: outside
        1331-1359 Å and 1388-1408 Å in the FUV and 2782-2835 Å in the NUV, as at the blue end of a
        full-CCD Si IV 1394 window.

    Raises
    ------
    ValueError
        If ``line`` is given for a spectrograph cube, is not one wavelength or lies where the slit-jaw
        passband has no effective area, if the cube is already corrected for exposure time or
        calibrated, if the binning is unsupported, or if it is not from an IRIS slit-jaw
        passband, such as an AIA cube.

    Notes
    -----
    For spectra this does what SolarSoft's `iris_calib_spectrum.pro <https://hesperia.gsfc.nasa.gov/ssw/iris/idl/lmsal/iris2/iris_calib_spectrum.pro>`__
    does, in the same units, but takes the dispersion, plate scale and exposure times from the cube,
    where it takes fixed values and keywords, and gives NaN where it gives infinities.
    The NRL routine `iris_calib.pro <https://hesperia.gsfc.nasa.gov/ssw/iris/idl/nrl/iris_calib.pro>`__
    gives the intensity of a whole line, in :math:`erg s^{-1} sr^{-1} cm^{-2}`: to compare with it, sum the
    calibrated spectra over the line and multiply by ``abs(cube.spectral_dispersion)``.
    """
    if isinstance(cube, SpectrogramCubeSequence):
        return SpectrogramCubeSequence([radiometric_calibration(c, line=line) for c in cube])
    check_scaled(cube)
    # As sunraster's apply_exposure_time_correction tells corrected data apart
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
    solid_angle = cube.meta.get("calibration solid angle", cube.solid_angle)
    if solid_angle is None:
        msg = (
            "Calibrate spectra before binning along the wavelength axis or combining exposures. "
            "Only slit rows can be binned first, with np.mean or np.sum."
        )
        raise ValueError(msg)
    wavelength = cube.axis_world_coords(cube.wavelength_axis)[0]

    def conversion(date, area):
        return calculate_dn_to_radiance_factor(
            iris_response=get_latest_response(date),
            wavelength=wavelength,
            detector_type=cube.meta.detector_band,
            spectral_dispersion_per_pixel=cube.spectral_dispersion,
            solid_angle=area,
        )

    dates = cube.meta.date_reference
    if dates is None or dates.isscalar:
        factor = conversion(dates, solid_angle)
    else:
        # Each raster has its own response even when only one step per raster remains.
        factor = np.stack(
            [conversion(date, solid_angle if solid_angle.isscalar else solid_angle[i]) for i, date in enumerate(dates)]
        )
        if solid_angle.isscalar:
            factor = factor.reshape(len(dates), *([1] * (cube.data.ndim - 2)), -1)
    return _calibrate(cube, factor, RADIANCE_UNIT)


def _calibrate(cube, factor, unit):
    # Multiplies cube by factor (photons per second to unit) over each exposure time, in the cube's
    # data type. Exposure axes precede the slit and wavelength axes.
    exposure_time = cube.exposure_time.to_value(u.s)
    exposure_time = exposure_time.reshape(exposure_time.shape + (1,) * (cube.data.ndim - exposure_time.ndim))
    exposure_time = np.where(exposure_time == 0, np.nan, exposure_time)
    factor = ((cube.unit / u.s * factor).to_value(unit) / exposure_time).astype(cube.data.dtype)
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
    # The intensity times t Ω, per photon counted
    if line is None:
        # DN2PHOT DN = t Ω ∫ A(λ) I_λ λ / (hc) dλ, solved for a constant I_λ
        per_photon = constants.h * constants.c / np.trapezoid(area * wavelength, wavelength)
        unit = RADIANCE_UNIT
    else:
        # The response table is zero or absent where the passband does not reach
        line_area = np.interp(line, wavelength, area, left=0, right=0)
        if not line_area > 0:
            msg = f"The {cube.meta.spectral_window} slit-jaw passband has no effective area at line={line}"
            raise ValueError(msg)
        per_photon = constants.h * constants.c / line / line_area
        unit = RADIANCE_UNIT * u.AA
    solid_angle = cube.meta["CDELT1"] * cube.meta["CDELT2"] * u.arcsec**2
    # The cube's unit, DN_IRIS_SJI_<passband>, holds the passband's photons per DN, those of DN2PHOT_SJI
    return _calibrate(cube, per_photon / u.photon / solid_angle, unit)


def radiation_temperature(
    cube: SpectrogramCube | SpectrogramCubeSequence,
) -> SpectrogramCube | SpectrogramCubeSequence:
    r"""
    Convert a radiometrically calibrated cube or cube sequence to radiation temperature.

    The radiation (or brightness) temperature is the temperature of the blackbody whose
    Planck function equals the observed specific intensity, :math:`I_\nu = B_\nu(T_\mathrm{rad})`
    (:cite:t:`rybicki1985`, Section 1.5). Inverting the Planck function at each wavelength gives

    .. math::

       T_\mathrm{rad} = \frac{h \nu / k}{\ln \left( 1 + 2 h \nu^3 / (c^2 I_\nu) \right)}.

    :cite:t:`leenaarts2013` and :cite:t:`pereira2013` express Mg II h & k and NUV
    intensities this way.

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube` | `irispy.spectrograph.SpectrogramCubeSequence`
        Cube in radiance per unit wavelength or frequency, such as the output of
        `~irispy.utils.spectrograph.radiometric_calibration`.

    Returns
    -------
    `irispy.spectrograph.SpectrogramCube` or `irispy.spectrograph.SpectrogramCubeSequence`
        New cube in K, with a `~astropy.nddata.StdDevUncertainty` if ``cube`` has an uncertainty.

    Notes
    -----
    * Do not use the `astropy.units.brightness_temperature` equivalency for this: it is the
      Rayleigh-Jeans limit, which is wrong by orders of magnitude in the UV.
    * The radiation temperature is not the gas temperature. They are equal only for optically thick
      radiation whose source function is the Planck function (:cite:t:`rybicki1985`, Sections 1.4
      and 1.5), which holds only approximately for Mg II h & k :cite:p:`leenaarts2013` and not at
      all for optically thin lines.
    * Pixels with zero, negative or NaN radiance are NaN and masked, and +Inf pixels are +Inf and
      masked; the input mask is kept.
      Noise just above zero still gives several thousand kelvin.
    * The uncertainty is propagated to first order, so it is unreliable where it is comparable to the radiance.
    """
    if isinstance(cube, SpectrogramCubeSequence):
        return SpectrogramCubeSequence([radiation_temperature(c) for c in cube])
    check_scaled(cube)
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


def calculate_dn_to_radiance_factor(
    *,
    iris_response,
    wavelength,
    detector_type,
    spectral_dispersion_per_pixel,
    solid_angle,
):
    """
    Calculate the factor that multiplies photons/s to give radiance at the given
    wavelengths.

    ``cube.unit.to(u.photon)`` gives the photons per DN of a Level 2 spectrograph cube.

    Parameters
    ----------
    iris_response: dict
        The IRIS response data loaded from `irispy.utils.response.get_latest_response`.
    wavelength: `astropy.units.Quantity`
        Wavelengths for which the factor is to be calculated.
    detector_type: `str`
        Detector type: ``"FUV"`` or ``"NUV"``.
    spectral_dispersion_per_pixel: scalar `astropy.units.Quantity`
        Spectral dispersion (wavelength width) of a pixel.
    solid_angle: scalar `astropy.units.Quantity`
        Solid angle corresponding to a pixel.

    Returns
    -------
    `astropy.units.Quantity`
        Factor from photons/s to radiance at each wavelength, NaN outside the
        spectral ranges of the response.
    """
    # Get effective area and interpolate to observed wavelength grid.
    eff_area_interp = get_interpolated_effective_area(
        iris_response,
        detector_type,
        wavelength,
    )
    # Return radiometric converted data assuming input data is in units of photons/s.
    return (
        constants.h
        * constants.c
        / wavelength
        / u.photon
        / spectral_dispersion_per_pixel
        / eff_area_interp
        / solid_angle
    )


def subtract_background(cube, windows, *, degree=1):
    r"""
    Fit a polynomial to line-free wavelength windows of each spectrum and subtract it.

    Only unmasked, finite pixels within ``windows`` determine the polynomial.
    The fitted background is then evaluated and subtracted at every wavelength in the spectrum.

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube`
        Input cube with a wavelength axis.
    windows : `astropy.units.Quantity`
        A ``(lower, upper)`` wavelength window, or an ``(n, 2)`` array of them, holding no line.
    degree : `int`, optional
        Degree of the polynomial in wavelength, fitted by unweighted least squares.
        Defaults to 1, a straight line.

    Returns
    -------
    `irispy.spectrograph.SpectrogramCube`
        ``cube`` minus the fitted background, with the same mask, uncertainty and coordinates, in
        the floating-point type of the data: float32 for Level 2 data.
        Spectra with no more than ``degree`` pixels to fit are NaN, except their saturated pixels.

    Notes
    -----
    The uncertainty of the fitted background is shared by all the pixels of a spectrum, so it adds
    up coherently in a sum over wavelength, which a
    `~astropy.nddata.StdDevUncertainty` of independent pixels cannot hold. For a constant
    (``degree=0``) fitted to :math:`n` pixels of uncertainty :math:`\sigma`, it is :math:`\sigma / \sqrt{n}`.

    Saturated pixels (see :ref:`irispy-tutorial-saturated-data`) are left out of the fit and stay marked.
    """
    check_scaled(cube)
    background = _fit_background(cube, windows, degree)
    # Their value minus NaN would be NaN
    background[np.isnan(background) & _saturated_pixels(cube)] = 0
    values = np.subtract(cube.data, background, out=background)
    return make_map_cube(cube, values, cube.unit, uncertainty=cube.uncertainty)
