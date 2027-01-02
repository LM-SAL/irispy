"""
Moment and intensity maps of IRIS spectra.
"""

import numpy as np

import astropy.units as u
from astropy import constants
from astropy.nddata import NDDataArray, StdDevUncertainty

from ndcube import NDCollection

from irispy._pixels import _boolean_mask, _in_memory, _saturated_pixels
from irispy._spectral import (
    _to_unit,
    check_velocity_range,
    make_map_cube,
    make_spatial_template,
    resolve_rest_wavelength,
    standard_deviation,
)
from irispy._wcs import _wavelength_indices

__all__ = ["calculate_intensity", "calculate_moments"]

# The number of spectra used at a time, to limit the memory for the several copies made of them
_CHUNK_ROWS = 10000


@u.quantity_input
def calculate_moments(cube, *, rest_wavelength: u.AA = None, velocity_range: u.km / u.s, min_intensity=None):
    r"""
    Calculate the 0th, 1st and 2nd spectral moments of a spectrogram cube.

    For each spatial pixel, along the wavelength axis:

    * 0th moment (intensity): :math:`I_0 = \sum I(\lambda_i)`
    * 1st moment (centroid): :math:`\lambda_0 = \sum \lambda_i I(\lambda_i) / I_0`
    * 2nd moment (width, a standard deviation): :math:`\sqrt{\sum (\lambda_i - \lambda_0)^2 I(\lambda_i) / I_0}`

    Parameters
    ----------
    cube : `irispy.spectrograph.SGCube`
        Input cube with a wavelength axis and at least one other axis.
        For one spectrum from a single scan, use ``scan[3, 24:25]``.
    rest_wavelength : `astropy.units.Quantity`, optional
        Rest wavelength of the line. Pass it if the :ref:`default rest wavelength <irispy-default-rest-wavelength>`
        is ambiguous.
    velocity_range : `astropy.units.Quantity`
        ``(lower, upper)`` Doppler velocities relative to ``rest_wavelength``, such as
        ``(-100, 100) * u.km / u.s``. Only the pixels between them are used.
    min_intensity : `astropy.units.Quantity`, optional
        Spectra whose 0th moment is below this get NaN in every moment map. ``u.DN`` means the DN of the data.

    Returns
    -------
    `ndcube.NDCollection`
        `~irispy.spectrograph.SGCube` maps with the spatial WCS of ``cube``:

        * ``"intensity"``: 0th moment, in ``cube.unit``
        * ``"centroid"``: 1st moment, in Å
        * ``"stddev"``: 2nd moment, the width of the line as a standard deviation, in Å
        * ``"velocity"``: Doppler velocity of the centroid in km/s
        * ``"stddev_velocity"``: ``"stddev"`` in km/s
        * ``"saturated"``: `True` where a pixel within ``velocity_range`` is saturated

        Each moment map has a `~astropy.nddata.StdDevUncertainty` if ``cube`` has an uncertainty
        (for example, read with ``uncertainty=True``). ``meta["rest wavelength"]`` of each map is the
        rest wavelength that was used.

    Notes
    -----
    * For :math:`\int I(\lambda) \, d\lambda`, multiply the 0th moment by the wavelength step:
      ``(moments["intensity"] * abs(cube.spectral_dispersion)).to(cube.unit * u.AA)``.
    * Non-finite and masked pixels are left out. Negative pixels are kept, because noise around zero has both
      signs. The IDL class ``iris_moment`` in SolarSoft subtracts a background and then sets negative pixels to
      zero, which makes faint lines too bright and too wide.
    * The centroid and width are NaN if the intensity is not positive or the centroid is outside the wavelengths
      used. The width is also NaN if noise gives a negative variance. Both are common for faint lines, where a
      Gaussian fit often works better (see :ref:`irispy-tutorial-fitting`).
    * Spectra with a saturated pixel (see :ref:`irispy-tutorial-saturated-data`) within
      ``velocity_range`` are NaN in every moment map and `True` in ``"saturated"``.
    * Every map is masked where all pixels within ``velocity_range`` are masked or NaN and none of them
      is saturated. The moments are NaN there. ``iris_moment`` gives an intensity of about 0 instead, which
      makes averages too low.
    * Uncertainties are propagated to first order. They are NaN for an intensity without usable pixels,
      for a centroid or velocity from fewer than two pixels, and for a width of 0.
    * The uncertainty of the width is too large for faint lines, where noise leaves some spectra without a width.
    * The uncertainties are statistical only. They leave out the errors of the wavelength calibration and
      the orbital drift (several km/s, see `#198 <https://github.com/LM-SAL/irispy/pull/198>`__).
    * The uncertainties assume that pixels are independent. The Level 2 resampling correlates neighboring
      pixels, which changes the intensity uncertainty of a line 15 pixels wide by 2 to 15%.

    References
    ----------
    * `Spectral-Cube moment maps <https://spectral-cube.readthedocs.io/en/latest/moments.html#moment-map-equations>`__
    * :cite:t:`yu2020`, Section 3.1
    * :cite:t:`cheung2022`, Appendix C
    """
    if min_intensity is not None:
        min_intensity = _to_unit(min_intensity, cube.unit, "min_intensity")
    rest_wavelength = resolve_rest_wavelength(cube, rest_wavelength)
    wavelength_axis = cube._wavelength_axis
    wavelengths = cube.spectral_axis
    check_velocity_range(velocity_range)
    limits = rest_wavelength * (1 + (velocity_range / constants.c).to_value(u.one))
    used = _wavelength_indices(wavelengths, limits)
    used = slice(used[0], used[-1] + 1)
    wavelengths = wavelengths[used]
    cube = _in_memory(cube)
    sigma = standard_deviation(cube, dtype=None)
    arrays = [cube.data, _boolean_mask(cube), _saturated_pixels(cube), *([] if sigma is None else [sigma])]
    arrays = [np.moveaxis(values, wavelength_axis, -1)[..., used] for values in arrays]
    shape = arrays[0].shape[:-1]
    arrays = [values.reshape(-1, len(wavelengths)) for values in arrays]
    chunks = [
        _moments(wavelengths.value, *(values[start : start + _CHUNK_ROWS] for values in arrays))
        for start in range(0, len(arrays[0]), _CHUNK_ROWS)
    ]
    saturated, used_mask, intensity_value, centroid_value, stddev_value, *pixel_errors = (
        np.concatenate(values).reshape(shape) for values in zip(*chunks, strict=True)
    )

    if min_intensity is not None:
        low_intensity = intensity_value < min_intensity.value
        intensity_value = np.where(low_intensity, np.nan, intensity_value)
        centroid_value = np.where(low_intensity, np.nan, centroid_value)
        stddev_value = np.where(low_intensity, np.nan, stddev_value)

    intensity_value = np.where(saturated | used_mask, np.nan, intensity_value)
    centroid_value = np.where(saturated, np.nan, centroid_value)
    stddev_value = np.where(saturated, np.nan, stddev_value)

    errors = dict(zip(("intensity", "centroid", "stddev"), pixel_errors, strict=False))

    def to_velocity(delta_wavelength):
        with np.errstate(invalid="ignore"):
            return (delta_wavelength * wavelengths.unit / rest_wavelength * constants.c).to_value(u.km / u.s)

    if sigma is not None:
        errors["velocity"], errors["stddev_velocity"] = to_velocity(errors["centroid"]), to_velocity(errors["stddev"])
    maps = [
        ("intensity", intensity_value, cube.unit),
        ("centroid", centroid_value, wavelengths.unit),
        ("stddev", stddev_value, wavelengths.unit),
        ("velocity", to_velocity(centroid_value - rest_wavelength.to_value(wavelengths.unit)), u.km / u.s),
        ("stddev_velocity", to_velocity(stddev_value), u.km / u.s),
    ]

    template = make_spatial_template(cube, wavelength_axis)
    template.mask = None  # it also masks spectra whose pixels are all saturated
    # Each map copies the template's meta
    template.meta["rest wavelength"] = rest_wavelength.to(u.AA)

    def _make_cube(name, values, unit):
        uncertainty = None if sigma is None else StdDevUncertainty(np.where(np.isnan(values), np.nan, errors[name]))
        return make_map_cube(template, values, unit, mask=used_mask, mask_invalid=True, uncertainty=uncertainty)

    cubes = [(name, _make_cube(name, values, unit)) for name, values, unit in maps]
    cubes.append(("saturated", make_map_cube(template, saturated, u.dimensionless_unscaled, mask=used_mask)))
    return NDCollection(cubes, aligned_axes=tuple(range(len(template.shape))))


def _moments(wvls, data, mask, clipped, sigma=None):
    """
    Return where spectra are saturated, where they have no valid and no saturated pixel,
    their intensity, centroid and width, and the uncertainties of these three if
    ``sigma`` is given.

    The last axis is the wavelength.
    """
    weights = data.astype(float)
    saturated = np.any(clipped, axis=-1)
    dropped = ~np.isfinite(weights) | mask
    # Mask the maps where the range used has no valid and no saturated pixel
    used_mask = np.all(dropped, axis=-1) & ~saturated
    weights[dropped] = 0

    intensity = np.sum(weights, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        centroid = np.sum(weights * wvls, axis=-1) / intensity
        # Noise can give a faint line a negative intensity, or a centroid outside the wavelengths used. Compare the
        # sums, because rounding can move the centroid of a single pixel at the edge out of the range.
        above, below = (np.sum(weights * offset, axis=-1) >= 0 for offset in (wvls - wvls.min(), wvls.max() - wvls))
        centroid = np.where((intensity > 0) & above & below, centroid, np.nan)
        offset_squared = (wvls - centroid[..., np.newaxis]) ** 2
        variance = np.sum(offset_squared * weights, axis=-1) / intensity
        stddev = np.sqrt(variance)
        if sigma is None:
            return saturated, used_mask, intensity, centroid, stddev

        # First-order propagation of independent pixel uncertainties.
        weight_variance = np.where(dropped, 0, sigma.astype(float)) ** 2
        kept = (~dropped).sum(axis=-1)
        intensity_error = np.where(kept > 0, np.sqrt(weight_variance.sum(axis=-1)), np.nan)
        centroid_error = np.sqrt((offset_squared * weight_variance).sum(axis=-1)) / intensity
        centroid_error = np.where(kept > 1, centroid_error, np.nan)
        width_terms = (offset_squared - variance[..., np.newaxis]) ** 2 * weight_variance
        width_error = np.sqrt(width_terms.sum(axis=-1)) / intensity / (2 * stddev)
        # Count the pixels, because rounding can turn a width of 0 into about 1e-14
        wide = (np.count_nonzero(weights, axis=-1) > 1) & (stddev > 0)
        width_error = np.where(wide, width_error, np.nan)
    return saturated, used_mask, intensity, centroid, stddev, intensity_error, centroid_error, width_error


@u.quantity_input
def calculate_intensity(cube, wavelength_range: u.AA, *, method="mean"):
    r"""
    Average or sum a cube over a range of wavelengths to make an intensity map.

    Parameters
    ----------
    cube : `irispy.spectrograph.SGCube`
        Input cube with a wavelength axis and at least one other axis.
        For one spectrum from a single scan, use ``scan[3, 24:25]``.
    wavelength_range : `astropy.units.Quantity`
        The two ends of the range, in either order. Both are included.
    method : `str`, optional
        ``"mean"`` or ``"sum"`` of the pixels in the range. Defaults to ``"mean"``.

    Returns
    -------
    `irispy.spectrograph.SGCube`
        Map in ``cube.unit`` with the spatial WCS of ``cube``. It has a `~astropy.nddata.StdDevUncertainty`
        if ``cube`` has an uncertainty (for example, read with ``uncertainty=True``).

    Notes
    -----
    * Masked and NaN pixels are left out, so a sum over a partly masked range is low. Spectra with
      no pixel left are NaN and masked, as are spectra with a saturated pixel in the range (see
      :ref:`irispy-tutorial-saturated-data`).
    * The uncertainties assume that pixels are independent, as in `calculate_moments`.
    * For :math:`\int I(\lambda) \, d\lambda`, multiply a sum by the wavelength step:
      ``(calculate_intensity(cube, wavelength_range, method="sum") *
      abs(cube.spectral_dispersion)).to(cube.unit * u.AA)``.
    """
    if method not in {"mean", "sum"}:
        msg = f'method must be "mean" or "sum", not {method!r}'
        raise ValueError(msg)
    wavelength_axis = cube._wavelength_axis
    window = _wavelength_indices(cube.axis_world_coords(wavelength_axis)[0], wavelength_range)
    cube = _in_memory(cube)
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
