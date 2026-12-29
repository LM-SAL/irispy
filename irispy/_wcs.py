"""
What the cubes need of their WCS, whatever its kind: the WCS that a slice came from, the
FITS WCS, the celestial frame.

``irispy._gwcs`` builds the gWCS of each cube.
"""

from copy import deepcopy

import numpy as np

import astropy.units as u
import gwcs
import gwcs.coordinate_frames as cf
from astropy.wcs import WCS
from astropy.wcs.utils import wcs_to_celestial_frame
from astropy.wcs.wcsapi import SlicedLowLevelWCS

from ndcube import GlobalCoords
from ndcube.utils.wcs import pixel_axis_to_physical_types
from ndcube.wcs.wrappers import ResampledLowLevelWCS


def _bins_first_axis(cube, bin_shape):
    # Match ndcube's rounding and its -1 shorthand for the full axis.
    bins = bin_shape.to_value(u.pix) if isinstance(bin_shape, u.Quantity) else bin_shape
    if cube.shape[0] == 1 or np.shape(bins) != (cube.data.ndim,):
        return False
    first = np.rint(bins[0])
    return first == -1 or first > 1


def _restore_global_coords(cube, binned):
    if binned is cube:
        return
    # ndcube 2.4.3 links the original coordinates to the output. Restore their owner first.
    coords = cube.global_coords
    if binned.global_coords is coords:
        cube._global_coords = coords
        binned._global_coords = GlobalCoords()
    # Rebinning loses the axes fixed by slicing. GlobalCoords.add cannot store a two-axis sky position.
    binned.global_coords._internal_coords.update(deepcopy(coords._all_coords))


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
