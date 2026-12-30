"""
What the cubes need of their WCS, whatever its kind: the WCS that a slice came from and
the celestial frame.

``irispy._gwcs`` builds the gWCS of each cube.
"""

from astropy.coordinates import SkyCoord
from astropy.wcs.wcsapi import SlicedLowLevelWCS

from ndcube.utils.wcs import pixel_axis_to_physical_types
from ndcube.wcs.wrappers import ResampledLowLevelWCS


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
    for cls, _, kwargs, *_ in _root_wcs(cube).world_axis_object_classes.values():
        if cls is SkyCoord:
            return kwargs["frame"]
    msg = "This cube does not carry the WCS metadata needed to derive a celestial frame."
    raise ValueError(msg)
