"""
What the cubes need of their WCS, whatever its kind: the WCS that a slice came from, the
FITS WCS, the celestial frame.

``irispy._gwcs`` builds the gWCS of each cube.
"""

from copy import copy, deepcopy

import numpy as np

import astropy.units as u
import gwcs
import gwcs.coordinate_frames as cf
from astropy.nddata import StdDevUncertainty
from astropy.wcs import WCS
from astropy.wcs.utils import wcs_to_celestial_frame
from astropy.wcs.wcsapi import SlicedLowLevelWCS

from ndcube import ExtraCoords, GlobalCoords
from ndcube.utils.wcs import pixel_axis_to_physical_types
from ndcube.wcs.wrappers import ResampledLowLevelWCS
from sunraster import SpectrogramCube


def _rebin(cube, bin_shape, propagate_uncertainties):
    if not isinstance(propagate_uncertainties, bool):
        msg = "propagate_uncertainties must be True or False."
        raise TypeError(msg)
    bins = bin_shape.to_value(u.pix) if isinstance(bin_shape, u.Quantity) else np.asarray(bin_shape)
    if np.shape(bins) != (cube.data.ndim,) or not np.array_equal(bins, np.rint(bins)):
        msg = "Give one integer bin size per array axis."
        raise ValueError(msg)
    bins = np.where(bins == -1, cube.shape, bins)
    if np.any(bins < 1) or np.any(np.mod(cube.shape, bins)):
        msg = "Each bin size must divide its axis length. Use -1 for the full axis."
        raise ValueError(msg)
    if np.all(bins == 1):
        return cube

    # ndcube divides the propagated array by the bin size, which is incorrect for variances.
    if propagate_uncertainties and not isinstance(cube.uncertainty, StdDevUncertainty | None):
        msg = (
            "Propagation requires standard deviations. "
            "For variances, use cube.uncertainty = cube.uncertainty.represent_as(StdDevUncertainty)."
        )
        raise TypeError(msg)

    # Mosaics and velocity profiles store observation times in metadata.
    time_axes = getattr(cube.meta, "axes", {}).get("time", ())
    for axis, name in enumerate(reversed(cube.wcs.low_level_wcs.pixel_axis_names)):
        if bins[axis] > 1 and (axis in time_axes or name in ("frame", "raster", "step")):
            label = f"the {name} axis" if name else f"axis {axis}"
            msg = f"Cannot combine exposures. Use a bin size of 1 on {label}."
            raise ValueError(msg)

    source = copy(cube)
    # ndcube reshapes the mask with the data. Dask needs a Dask mask for boolean assignment.
    if cube.mask is not None:
        mask = np.asarray(cube.mask, dtype=bool, like=cube.data)
        source.mask = np.broadcast_to(mask, cube.shape)
    # ndcube links the output's global coordinates to the input and loses axes fixed by slicing.
    source._global_coords = GlobalCoords()
    # Interpolating unchanged per-frame coordinates can fail on equal-length axes in ndcube.
    mapping = cube.extra_coords.mapping
    keep_coords = mapping and all(bins[::-1][axis] == 1 for axis in mapping)
    if keep_coords:
        source._extra_coords = ExtraCoords()
    # Compute ordinary means and discard incomplete bins. This also handles a fully masked frame.
    binned = SpectrogramCube.rebin(
        source, bins, operation_ignores_mask=True, handle_mask=np.any, propagate_uncertainties=propagate_uncertainties
    )
    if keep_coords:
        binned._extra_coords = deepcopy(cube.extra_coords, {id(cube): binned})
    binned.global_coords._internal_coords.update(deepcopy(cube.global_coords._all_coords))

    # A partial mean or zero uncertainty could look like a measurement in the bare arrays.
    if binned.mask is not None:
        binned.data[binned.mask] = np.nan
        if binned.uncertainty is not None:
            binned.uncertainty.array[binned.mask] = np.nan
    return binned


def _has_raster_axis(cube):
    # Raster cubes name the pixel axes. FITS velocity profiles name the world axes.
    wcs = cube.wcs.low_level_wcs
    return "raster" in wcs.pixel_axis_names or "raster" in wcs.world_axis_names


def _root_wcs(cube):
    """
    The WCS of ``cube`` before any slicing or rebinning.
    """
    wcs = cube.wcs.low_level_wcs
    while isinstance(wcs, (SlicedLowLevelWCS, ResampledLowLevelWCS)):
        wcs = wcs._wcs
    return wcs


def _raster_epoch(cube):
    """
    The time from which the gWCS of a raster counts its seconds.
    """
    return _root_wcs(cube).output_frame.frames[-1].reference_frame


def _root_and_item(cube):
    """
    The WCS of ``cube`` before its slicing, and the slice, in array order, that leads
    from it to the cube's WCS: a full slice for a cube that is not sliced.
    """
    wcs = cube.wcs.low_level_wcs
    if isinstance(wcs, SlicedLowLevelWCS):
        return wcs._wcs, list(wcs._slices_array)
    return wcs, [slice(None)] * wcs.pixel_n_dim


def _sliced(wcs, item):
    return wcs if all(index == slice(None) for index in item) else wcs.slice(tuple(item), numpy_order=True)


def _fits_wcs_from_cube(cube):
    """
    The FITS WCS of the cube, sliced as the cube is.

    For a slit-jaw cube, a list with one per frame, with the pointing and time of that
    frame, and for one frame, ``cube[k]``, its FITS WCS. For a cube built on a FITS WCS,
    that WCS. `None` when the cube has none, such as after rebinning, or when it is one
    pixel of each frame.
    """
    root, item = _root_and_item(cube)
    if isinstance(root, WCS):
        return _sliced(root, item)
    # A rebinned cube has no FITS WCS; a gWCS cube has one for each raster or frame
    roots = cube._fits_wcs_roots(item[0]) if isinstance(root, gwcs.WCS) else None
    if all(isinstance(index, (int, np.integer)) for index in item[1:]):
        # One pixel of each raster or frame, such as a light curve, leaves that WCS no pixel axis
        return None
    if isinstance(roots, list):
        return [_sliced(wcs, item[1:]) for wcs in roots]
    return None if roots is None else _sliced(roots, item[1:])


def _wcs_array_axis_physical_types(cube):
    """
    `~ndcube.NDCube.array_axis_physical_types` from the main WCS alone, without the
    types of the extra coordinates, for the printed summary of a cube.
    """
    wcs = cube.wcs.low_level_wcs
    return [tuple(pixel_axis_to_physical_types(axis, wcs).tolist()) for axis in reversed(range(wcs.pixel_n_dim))]


def _celestial_frame_from_cube(cube):
    """
    The `~sunpy.coordinates.frames.Helioprojective` frame of the sky positions that the
    WCS of the cube gives and takes.

    This does not depend on slicing: it works on combined multi-file cubes and on
    cubes sliced along the raster, step, slit, time, or wavelength axes.
    """
    root = _root_wcs(cube)
    if isinstance(root, gwcs.WCS):
        for frame in getattr(root.output_frame, "frames", [root.output_frame]):
            if isinstance(frame, cf.CelestialFrame):
                return frame.reference_frame
    elif hasattr(root, "celestial"):
        return wcs_to_celestial_frame(root.celestial)
    msg = "This cube does not carry the WCS metadata needed to derive a celestial frame."
    raise ValueError(msg)
