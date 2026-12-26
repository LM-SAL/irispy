"""
Spectral moment and window maps for IRIS spectrogram cubes.
"""

import numpy as np

import astropy.units as u
from astropy import constants
from astropy.nddata import NDDataArray, StdDevUncertainty

from irispy.spectrograph import RasterCollection, _wavelength_indices
from irispy.utils._spectral import (
    _to_unit,
    check_scaled,
    check_velocity_range,
    default_rest_wavelength,
    make_map_cube,
    make_spatial_template,
    standard_deviation,
)
from irispy.utils.utils import _boolean_mask, _saturated_pixels

__all__ = ["average_window", "calculate_moments"]


@u.quantity_input
def calculate_moments(
    cube, *, rest_wavelength: u.AA = None, velocity_range: u.Quantity[u.km / u.s] | None, min_intensity=None
):
    r"""
    Calculate the 0th, 1st and 2nd spectral moments of a spectrogram cube.

    For each spatial pixel, along the wavelength axis:

    * 0th moment (intensity): :math:`I_0 = \sum I(\lambda_i)`
    * 1st moment (centroid): :math:`\lambda_0 = \sum \lambda_i I(\lambda_i) / I_0`
    * 2nd moment (width, a standard deviation): :math:`\sqrt{\sum (\lambda_i - \lambda_0)^2 I(\lambda_i) / I_0}`

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube`
        Input cube with a wavelength axis.
    rest_wavelength : `astropy.units.Quantity`, optional
        Defaults to ``cube.meta.rest_wavelength`` with a :ref:`catalog fallback <irispy-default-rest-wavelength>`.
        Required if no default is available and ``velocity_range`` is given.
    velocity_range : `astropy.units.Quantity` or `None`
        ``(lower, upper)`` Doppler velocities from ``rest_wavelength`` within which to use the pixels,
        such as ``(-100, 100) * u.km / u.s``, or `None` to use the whole window.
    min_intensity : `astropy.units.Quantity`, optional
        Spectra whose 0th moment is below this get NaN in every map. ``u.DN`` stands for the data's DN.

    Returns
    -------
    `irispy.spectrograph.RasterCollection`
        `~irispy.spectrograph.SpectrogramCube` maps with the spatial WCS of ``cube``:

        * ``"intensity"`` — 0th moment, in ``cube.unit``
        * ``"centroid"`` — 1st moment, in nm
        * ``"width"`` — 2nd moment, in nm
        * ``"velocity"`` — Doppler velocity of the centroid in km/s, if ``rest_wavelength`` is known
        * ``"velocity_width"`` — width in km/s, if ``rest_wavelength`` is known
        * ``"saturated"`` — `True` where a pixel used is saturated

        Each moment map has a `~astropy.nddata.StdDevUncertainty` if ``cube`` has an uncertainty
        (for example, read with ``uncertainty=True``). With velocity maps, ``meta["moments_rest_wavelength"]``
        of each map is the rest wavelength they are measured from.

    Notes
    -----
    * For :math:`\int I(\lambda) \, d\lambda`, multiply the 0th moment by the wavelength step:
      ``(moments["intensity"] * abs(cube.spectral_dispersion)).to(cube.unit * u.AA)``.
    * Negative, non-finite and masked pixels are set to zero and add no uncertainty.
    * Spectra with a saturated pixel (see :ref:`irispy-tutorial-saturated-data`) within
      ``velocity_range`` are NaN in every moment map and `True` in ``"saturated"``.
    * Every map is masked where no pixel within ``velocity_range`` is unmasked and not NaN, or
      saturated.
    * Uncertainties are propagated to first order, treating an `~astropy.nddata.UnknownUncertainty`
      as a standard deviation. They are NaN where undefined: for the intensity where no pixel is left,
      for the centroid and velocity where fewer than two are left, and for the width and velocity width
      where the width is 0.
    * The uncertainties are statistical only and unreliable below a signal-to-noise ratio of about 5.
      They leave out the wavelength calibration and orbital drift (several km/s, see
      `#198 <https://github.com/LM-SAL/irispy/pull/198>`__) and the bias from zeroing negative pixels,
      which can widen faint lines several times (see ``min_intensity``). Where the background is near
      zero they are conservative, up to about 25% too large.
    * Pixels are taken as independent, but the Level 2 resampling correlates neighbors, which
      changes the intensity uncertainty of a line 15 pixels wide by 2 to 15%.

    References
    ----------
    * `Spectral-Cube moment maps <https://spectral-cube.readthedocs.io/en/latest/moments.html#moment-map-equations>`__
    * :cite:t:`yu2020`, Section 3.1
    * :cite:t:`cheung2022`, Appendix C
    """
    check_scaled(cube)
    if min_intensity is not None:
        min_intensity = _to_unit(min_intensity, cube.unit, "min_intensity")
    if rest_wavelength is None:
        rest_wavelength = default_rest_wavelength(cube)
    wavelength_axis = cube.wavelength_axis
    wavelengths = cube.axis_world_coords(wavelength_axis)[0].to(u.nm)
    data = np.asarray(cube.data)
    mask = _boolean_mask(cube)
    clipped = _saturated_pixels(cube)
    sigma = standard_deviation(cube)
    if velocity_range is not None:
        if rest_wavelength is None:
            msg = "rest_wavelength must be provided (or detectable from cube metadata) when velocity_range is given"
            raise ValueError(msg)
        check_velocity_range(velocity_range)
        limits = rest_wavelength * (1 + (velocity_range / constants.c).to_value(u.one))
        crop_indices = _wavelength_indices(wavelengths, limits)
        slicer = [slice(None)] * data.ndim
        slicer[wavelength_axis] = crop_indices
        data = data[tuple(slicer)]
        clipped = clipped[tuple(slicer)]
        mask = mask[tuple(slicer)]
        if sigma is not None:
            sigma = sigma[tuple(slicer)]
        wavelengths = wavelengths[crop_indices]
    data = np.array(data, dtype=float, copy=True)
    saturated = np.any(clipped, axis=wavelength_axis)
    # The template is masked where all of cube is, the maps also where no pixel is used or saturated
    used_mask = ~np.any((~np.isnan(data) & ~mask) | clipped, axis=wavelength_axis)
    dropped = (data < 0) | ~np.isfinite(data) | mask
    data[dropped] = 0

    weights = np.moveaxis(data, wavelength_axis, -1)
    wvls = wavelengths.value
    intensity_value = np.nansum(weights, axis=-1)
    intensity_nonzero = intensity_value != 0
    centroid_numerator = np.nansum(weights * wvls, axis=-1)
    with np.errstate(invalid="ignore"):
        centroid_value = np.where(intensity_nonzero, centroid_numerator / intensity_value, np.nan)
    offset_squared = (wvls - centroid_value[..., np.newaxis]) ** 2
    variance_numerator = np.nansum(offset_squared * weights, axis=-1)
    with np.errstate(invalid="ignore"):
        variance_value = np.where(intensity_nonzero, variance_numerator / intensity_value, np.nan)
    variance_value = np.where(variance_value < 0, np.nan, variance_value)
    stddev_value = np.sqrt(variance_value)

    if min_intensity is not None:
        low_intensity = intensity_value < min_intensity.value
        intensity_value = np.where(low_intensity, np.nan, intensity_value)
        centroid_value = np.where(low_intensity, np.nan, centroid_value)
        stddev_value = np.where(low_intensity, np.nan, stddev_value)

    intensity_value = np.where(saturated, np.nan, intensity_value)
    centroid_value = np.where(saturated, np.nan, centroid_value)
    stddev_value = np.where(saturated, np.nan, stddev_value)

    errors = {}
    if sigma is not None:
        # First-order propagation of independent pixel uncertainties.
        weight_sigma = np.moveaxis(np.where(dropped, 0, sigma), wavelength_axis, -1)
        weight_variance = weight_sigma**2
        kept = (~dropped).sum(axis=wavelength_axis)
        with np.errstate(invalid="ignore", divide="ignore"):
            errors["intensity"] = np.where(kept > 0, np.sqrt(weight_variance.sum(axis=-1)), np.nan)
            centroid_error = np.sqrt((offset_squared * weight_variance).sum(axis=-1)) / intensity_value
            errors["centroid"] = np.where(kept > 1, centroid_error, np.nan)
            width_terms = (offset_squared - variance_value[..., np.newaxis]) ** 2 * weight_variance
            width_error = np.sqrt(width_terms.sum(axis=-1)) / intensity_value / (2 * stddev_value)
            # Count the pixels, as roundoff can leave a width of 0 at about 1e-14
            errors["width"] = np.where(np.count_nonzero(weights, axis=-1) > 1, width_error, np.nan)

    maps = [
        ("intensity", intensity_value, cube.unit),
        ("centroid", centroid_value, wavelengths.unit),
        ("width", stddev_value, wavelengths.unit),
    ]
    if rest_wavelength is not None:

        def to_velocity(delta_wavelength):
            with np.errstate(invalid="ignore"):
                return (delta_wavelength * wavelengths.unit / rest_wavelength * constants.c).to_value(u.km / u.s)

        if sigma is not None:
            errors["velocity"], errors["velocity_width"] = to_velocity(errors["centroid"]), to_velocity(errors["width"])
        velocity = to_velocity(centroid_value - rest_wavelength.to_value(wavelengths.unit))
        maps += [("velocity", velocity, u.km / u.s), ("velocity_width", to_velocity(stddev_value), u.km / u.s)]

    template = make_spatial_template(cube, wavelength_axis)
    if rest_wavelength is not None:
        # Each map copies the template's meta
        template.meta["moments_rest_wavelength"] = rest_wavelength.to(u.nm)

    def _make_cube(name, values, unit):
        uncertainty = None if sigma is None else StdDevUncertainty(np.where(np.isnan(values), np.nan, errors[name]))
        return make_map_cube(template, values, unit, mask=used_mask, mask_invalid=True, uncertainty=uncertainty)

    cubes = [(name, _make_cube(name, values, unit)) for name, values, unit in maps]
    cubes.append(("saturated", make_map_cube(template, saturated, u.dimensionless_unscaled, mask=used_mask)))
    return RasterCollection(cubes, aligned_axes=tuple(range(len(template.shape))))


@u.quantity_input
def average_window(cube, wavelength_range: u.AA, *, method="mean"):
    r"""
    Average or sum a spectrogram cube over a wavelength window, giving an intensity map.

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube`
        Input cube with a wavelength axis.
    wavelength_range : `astropy.units.Quantity`
        The two wavelengths, in either order, at the ends of the window, which are included.
    method : `str`, optional
        ``"mean"`` or ``"sum"`` of the pixels in the window. Defaults to ``"mean"``.

    Returns
    -------
    `irispy.spectrograph.SpectrogramCube`
        Map in ``cube.unit`` with the spatial WCS of ``cube``. It has a `~astropy.nddata.StdDevUncertainty`
        if ``cube`` has an uncertainty (for example, read with ``uncertainty=True``).

    Notes
    -----
    * Masked and NaN pixels are left out, so a sum over a partly masked window is low. Spectra with
      no pixel left are NaN and masked, as are spectra with a saturated pixel (see
      :ref:`irispy-tutorial-saturated-data`).
    * Uncertainties are propagated taking the pixels as independent, treating an
      `~astropy.nddata.UnknownUncertainty` as a standard deviation, as in `calculate_moments`.
    * For :math:`\int I(\lambda) \, d\lambda`, multiply a sum by the wavelength step:
      ``(average_window(cube, wavelength_range, method="sum") * abs(cube.spectral_dispersion)).to(cube.unit * u.AA)``.
    """
    check_scaled(cube)
    if method not in {"mean", "sum"}:
        msg = f'method must be "mean" or "sum", not {method!r}'
        raise ValueError(msg)
    wavelength_axis = cube.wavelength_axis
    window = _wavelength_indices(cube.axis_world_coords(wavelength_axis)[0], wavelength_range)
    data = np.take(cube.data, window, axis=wavelength_axis).astype(float)
    dropped = np.isnan(data)
    saturated = np.any(np.take(_saturated_pixels(cube), window, axis=wavelength_axis), axis=wavelength_axis)
    dropped |= np.take(_boolean_mask(cube), window, axis=wavelength_axis)
    sigma = standard_deviation(cube)
    uncertainty = None if sigma is None else StdDevUncertainty(np.take(sigma, window, axis=wavelength_axis))
    reduction = getattr(NDDataArray(data, uncertainty=uncertainty, mask=dropped), method)
    result = reduction(axis=wavelength_axis, operation_ignores_mask=True)
    blank = result.mask | saturated
    values = np.where(blank, np.nan, result.data)
    uncertainty = None if sigma is None else StdDevUncertainty(np.where(blank, np.nan, result.uncertainty.array))
    template = make_spatial_template(cube, wavelength_axis)
    return make_map_cube(template, values, cube.unit, mask_invalid=True, uncertainty=uncertainty)
