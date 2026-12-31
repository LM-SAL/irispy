"""
Helpers that read the WCS of a cube.

``irispy._gwcs`` builds the gWCS of each cube.
"""

from astropy.coordinates import SkyCoord
from astropy.wcs.wcsapi import SlicedLowLevelWCS

from ndcube.utils.wcs import pixel_axis_to_physical_types
from ndcube.wcs.wrappers import ResampledLowLevelWCS


def _root_wcs(cube):
    """
    Return the WCS of ``cube`` before any slicing or rebinning.
    """
    wcs = cube.wcs.low_level_wcs
    while isinstance(wcs, (SlicedLowLevelWCS, ResampledLowLevelWCS)):
        wcs = wcs._wcs
    return wcs


def _raster_epoch(cube):
    """
    Return the reference time of a raster's gWCS, which gives times in seconds after it.
    """
    return _root_wcs(cube).output_frame.frames[-1].reference_frame


def _root_and_item(cube):
    """
    Return the WCS of ``cube`` before slicing, and the slice that was applied to it.

    The slice is in array order. A cube that was not sliced gives a full slice for each
    axis.
    """
    wcs = cube.wcs.low_level_wcs
    if isinstance(wcs, SlicedLowLevelWCS):
        return wcs._wcs, list(wcs._slices_array)
    return wcs, [slice(None)] * wcs.pixel_n_dim


def _wcs_array_axis_physical_types(cube):
    """
    Return the physical types of each array axis, without those of the extra
    coordinates.

    `~ndcube.NDCube.array_axis_physical_types` includes the extra coordinates.
    """
    wcs = cube.wcs.low_level_wcs
    return [tuple(pixel_axis_to_physical_types(axis, wcs).tolist()) for axis in reversed(range(wcs.pixel_n_dim))]


def _celestial_frame_from_cube(cube):
    """
    The `~sunpy.coordinates.frames.Helioprojective` frame of the cube's sky coordinates.

    Every slice of the cube has the same frame.
    """
    for cls, _, kwargs, *_ in _root_wcs(cube).world_axis_object_classes.values():
        if cls is SkyCoord:
            return kwargs["frame"]
    msg = "This cube does not carry the WCS metadata needed to derive a celestial frame."
    raise ValueError(msg)
