"""
Helpers for the functions that make maps from spectra.
"""

from copy import copy, deepcopy
from enum import IntEnum
from numbers import Integral

import numpy as np

import astropy.units as u
from astropy.nddata import StdDevUncertainty

from ndcube import ExtraCoords

from irispy.spectrograph import SpectrogramCube, _RasterSlice, _wavelength_indices
from irispy.utils.lines import _BLEND_WIDTH, get_lines
from irispy.utils.utils import _boolean_mask


class _QualityFlag(IntEnum):
    """
    An `~enum.IntEnum` whose members are ``(value, description)`` pairs.
    """

    def __new__(cls, value, description):
        obj = int.__new__(cls, value)
        obj._value_ = value
        obj.description = description
        return obj


def _to_unit(value, unit, name):
    """
    Convert the `~astropy.units.Quantity` ``value`` to ``unit``.

    Read ``u.DN`` as the DN of ``unit``, such as ``DN_IRIS_FUV``. ``name`` is the name
    of the argument in the error messages. Raise a `TypeError` if ``value`` is not a
    Quantity, and a `~astropy.units.UnitConversionError` if it cannot be converted.
    """
    target = unit.to_string() or "dimensionless"
    if not isinstance(value, u.Quantity):
        msg = f"{name} must be an astropy Quantity convertible to {target}, not {value!r}"
        raise TypeError(msg)
    # Read u.DN as the DN_IRIS_* unit in unit, also inside DN/s or DN Å
    dn = next((base for base in unit.bases if base.name.startswith("DN_IRIS")), None)
    equivalencies = [] if dn is None else [(u.DN * unit / dn, unit)]
    try:
        return value.to(unit, equivalencies=equivalencies)
    except u.UnitConversionError:
        msg = f"{name} must be in units convertible to {target}, not {value.unit.to_string() or 'dimensionless'}"
        raise u.UnitConversionError(msg) from None


def check_velocity_range(velocity_range):
    """
    Raise a `ValueError` unless ``velocity_range`` is two increasing velocities.
    """
    if velocity_range.shape != (2,) or not velocity_range[0] < velocity_range[1]:
        msg = f"velocity_range must be two increasing velocities, (lower, upper), not {velocity_range}"
        raise ValueError(msg)


def in_ranges(wavelengths, wavelength_ranges):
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


def check_positive_scalar(quantity, name):
    if not quantity.isscalar or not np.isrealobj(quantity) or not 0 < quantity.value < np.inf:
        msg = f"{name} must be a positive finite scalar"
        raise ValueError(msg)


def resolve_rest_wavelength(cube, rest_wavelength=None, *, required=True):
    """
    Return ``rest_wavelength``, or the default of ``cube`` if it is `None`.

    If there is no default, raise a `ValueError`, or return `None` if it is not
    ``required``.
    """
    if rest_wavelength is None:
        rest_wavelength = _default_rest_wavelength(cube)
    if rest_wavelength is not None:
        check_positive_scalar(rest_wavelength, "rest_wavelength")
    elif required:
        msg = "The spectrum has no unambiguous Doppler reference. Pass rest_wavelength explicitly."
        raise ValueError(msg)
    return rest_wavelength


def _default_rest_wavelength(cube):
    """
    Return the rest wavelength of the window or, if a crop leaves it out, of the catalog
    line in the crop.

    Return `None` if the crop contains several separate lines.
    """
    # Use the outer edges of the pixels, as the line can lie between the center and the edge of the last pixel
    wavelengths = cube.axis_world_coords(cube.wavelength_axis)[0]
    half = abs(cube.spectral_dispersion) / 2
    low, high = wavelengths.min() - half, wavelengths.max() + half
    rest = getattr(cube.meta, "rest_wavelength", None)
    if rest is not None and low <= rest <= high:
        return rest
    lines = get_lines([low, high], main_only=True)
    if not len(lines):
        return rest  # A crop to the wing of a line keeps the rest wavelength of the window
    if np.ptp(lines["wavelength"]) > _BLEND_WIDTH:
        return None
    # All reference models of the catalog rank the lines of a blend in the same order, so any of them will do
    return lines["wavelength"][np.argmax(lines["intensity_quiet_sun_coronal"])]


def standard_deviation(cube, *, dtype=float):
    """
    Return the standard deviation of each pixel in the unit of ``cube``, or `None`.
    """
    uncertainty = cube.uncertainty
    if uncertainty is None:
        return None
    if not isinstance(uncertainty, StdDevUncertainty):
        uncertainty = uncertainty.represent_as(StdDevUncertainty)
    sigma = np.asarray(uncertainty.array, dtype=dtype)
    if uncertainty.unit is not None and cube.unit is not None and uncertainty.unit != cube.unit:
        sigma = sigma * uncertainty.unit.to(cube.unit)
    return np.broadcast_to(sigma, cube.data.shape)


def make_map_cube(template, values, unit, *, mask=None, mask_invalid=False, uncertainty=None):
    combined_mask = None
    for next_mask in (template.mask, mask, ~np.isfinite(values) if mask_invalid else None):
        if next_mask is None:
            continue
        mask_array = np.asarray(next_mask, dtype=bool)
        combined_mask = mask_array.copy() if combined_mask is None else np.logical_or(combined_mask, mask_array)
    return type(template)(
        values,
        wcs=template.wcs,
        uncertainty=uncertainty,
        unit=unit,
        meta=deepcopy(template.meta),
        mask=combined_mask,
        extra_coords=deepcopy(template.extra_coords),
        global_coords=deepcopy(template.global_coords),
    )


def spectral_extra_coords(extra_coords, axis):
    if not extra_coords or extra_coords.is_empty:
        return None
    new_extra_coords = ExtraCoords()
    for array_dimension, coord in extra_coords._lookup_tables:
        dimensions = (array_dimension,) if isinstance(array_dimension, Integral) else tuple(array_dimension)
        if axis in dimensions:
            continue
        dimensions = tuple(dimension - 1 if dimension > axis else dimension for dimension in dimensions)
        new_array_dimension = dimensions[0] if len(dimensions) == 1 else dimensions
        new_extra_coords._lookup_tables.append((new_array_dimension, deepcopy(coord)))
    return new_extra_coords


def make_spatial_template(cube, wavelength_axis):
    if cube.mask is not None:
        # Broadcast before slicing without changing the input cube's mask.
        cube = copy(cube)
        cube.mask = _boolean_mask(cube)
    template_slicer = [slice(None)] * cube.data.ndim
    template_slicer[wavelength_axis] = 0
    sliced_template = cube[tuple(template_slicer)]
    template_mask = None
    if cube.mask is not None:
        spatial_mask = np.all(cube.mask, axis=wavelength_axis)
        template_mask = spatial_mask if np.any(spatial_mask) else None
    if hasattr(cube.wcs, "dropaxis"):
        template_wcs = cube.wcs.dropaxis(cube.data.ndim - 1 - wavelength_axis)
    else:
        template_wcs = sliced_template.wcs
        if isinstance(template_wcs.low_level_wcs, _RasterSlice):
            template_wcs.low_level_wcs._spectral_reduction = True
    # Drop the saturation marks of the first wavelength, which can lie outside the range that the maps use
    meta = sliced_template.meta
    if meta is cube.meta:
        meta = meta.copy()  # ndcube shares plain dictionaries when slicing.
    if "saturated" in meta:
        del meta["saturated"]
    return SpectrogramCube(
        sliced_template.data,
        template_wcs,
        uncertainty=sliced_template.uncertainty,
        unit=sliced_template.unit,
        meta=meta,
        mask=template_mask,
        extra_coords=spectral_extra_coords(cube.extra_coords, wavelength_axis),
    )
