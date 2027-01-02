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

from irispy._pixels import _boolean_mask
from irispy.lines import _BLEND_WIDTH, get_lines
from irispy.spectrograph import SGCube, _RasterSlice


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


def check_velocity_range(velocity_range, name="velocity_range"):
    """
    Raise a `ValueError` unless ``velocity_range`` is two increasing velocities.
    """
    if velocity_range.shape != (2,) or not velocity_range[0] < velocity_range[1]:
        msg = f"{name} must be two increasing velocities, (lower, upper), not {velocity_range}"
        raise ValueError(msg)


def check_positive_scalar(quantity, name):
    if not quantity.isscalar or not np.isrealobj(quantity) or not 0 < quantity.value < np.inf:
        msg = f"{name} must be a positive finite scalar"
        raise ValueError(msg)


def resolve_rest_wavelength(cube, rest_wavelength=None):
    """
    Return ``rest_wavelength``, or the default of ``cube`` if it is `None`.

    Raise a `ValueError` if neither is available.
    """
    if rest_wavelength is None:
        rest_wavelength = _default_rest_wavelength(cube)
    if rest_wavelength is None:
        msg = "Pass rest_wavelength: the cube covers several published lines or none, so it has no default."
        raise ValueError(msg)
    check_positive_scalar(rest_wavelength, "rest_wavelength")
    return rest_wavelength


def _default_rest_wavelength(cube):
    """
    Return the rest wavelength of the window or, if a crop leaves it out, of the catalog
    line in the crop.

    Return `None` if the crop contains several separate lines.
    """
    # Use the outer edges of the pixels, as the line can lie between the center and the edge of the last pixel
    wavelengths = cube.axis_world_coords(cube._wavelength_axis)[0]
    half = abs(cube.spectral_dispersion) / 2
    low, high = wavelengths.min() - half, wavelengths.max() + half
    rest = getattr(cube.meta, "rest_wavelength", None)
    if rest is not None and low <= rest <= high:
        return rest
    lines = get_lines([low, high], published_only=True)
    if not len(lines):
        return rest  # A crop to the wing of a line keeps the rest wavelength of the window
    if np.ptp(lines["wavelength"]) > _BLEND_WIDTH:
        return None
    # All reference models of the catalog rank the lines of a blend in the same order, so any of them will do
    return lines["wavelength"][np.argmax(lines["strength_quiet_sun_coronal"])]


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
    # Maps share the FITS headers, as slices do, because a copy takes about 0.2 MB for each scan
    is_map = "em.wl" not in template.wcs.world_axis_physical_types
    headers = template.meta.get("scan headers") if is_map else None
    return type(template)(
        values,
        wcs=template.wcs,
        uncertainty=uncertainty,
        unit=unit,
        meta=deepcopy(template.meta, {id(headers): headers}),
        mask=combined_mask,
        extra_coords=deepcopy(template.extra_coords),
        global_coords=deepcopy(template.global_coords),
    )


def spectral_extra_coords(extra_coords, axis):
    new_extra_coords = ExtraCoords()
    new_extra_coords._dropped_tables = deepcopy(extra_coords._dropped_tables)
    for array_dimension, coord in extra_coords._lookup_tables:
        dimensions = (array_dimension,) if isinstance(array_dimension, Integral) else tuple(array_dimension)
        if axis in dimensions:
            continue
        dimensions = tuple(dimension - 1 if dimension > axis else dimension for dimension in dimensions)
        new_array_dimension = dimensions[0] if len(dimensions) == 1 else dimensions
        new_extra_coords._lookup_tables.append((new_array_dimension, deepcopy(coord)))
    return new_extra_coords


def make_spatial_template(cube, wavelength_axis):
    if cube.data.ndim == 1:
        msg = "The cube is a single spectrum. Slice with a range to keep a spatial axis, as in scan[3, 24:25]."
        raise ValueError(msg)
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
    return SGCube(
        sliced_template.data,
        template_wcs,
        uncertainty=sliced_template.uncertainty,
        unit=sliced_template.unit,
        meta=meta,
        mask=template_mask,
        extra_coords=spectral_extra_coords(cube.extra_coords, wavelength_axis),
        global_coords=deepcopy(cube.global_coords),
    )
