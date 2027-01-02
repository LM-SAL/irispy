"""
Utilities for repairing dust-darkened pixels in IRIS image cubes.
"""

import warnings
import functools
from copy import deepcopy

import numpy as np
from scipy import ndimage

import astropy.units as u
import gwcs
from astropy.io import fits

from irispy._pixels import _boolean_mask, _in_memory
from irispy._wcs import _root_and_item
from irispy.data import ROOTDIR

__all__ = ["calculate_dust_mask", "remove_dust"]


# 1-based FITS pixel of the slit center in every Level 1.5 image: cpx1_1p5 and cpx2_1p5 of iris_mk_pointdb (SolarSoft)
_TARGET_SLIT = (521, 509)
# POFFFSJI bits from iris_prep.pro
_FIDUCIAL_TREND = 32
_X_FAILED = 4
_Y_FAILED = 64


@functools.cache
def _badpix_table():
    """
    Read the newest bad-pixel table of the IRIS pipeline from ``irispy/data``.

    Return the bad detector pixels and the pointing constants of each passband, and the
    Level 2 plate scale.
    """
    path = max(ROOTDIR.glob("iris_sji_badpix_*.fits"))
    with fits.open(path) as hdul:
        pointing = {
            str(row["CHANNEL"]).strip(): (row["CPX1"], row["CPX2"], row["CDELT"], row["ROLL"])
            for row in hdul["POINTING"].data
        }
        pixels = {
            channel: (hdul[channel].data["X"].astype(int), hdul[channel].data["Y"].astype(int)) for channel in pointing
        }
        return pixels, pointing, hdul[0].header["L2CDELT"]


def calculate_dust_mask(cube):
    """
    Find the pixels of a slit-jaw cube that the IRIS pipeline lists as dust or dead.

    Parameters
    ----------
    cube : `~irispy.sji.SJICube`
        A slit-jaw cube read from a Level 2 file, or a slice of one in time or space.

    Returns
    -------
    `numpy.ndarray` of `bool`
        `True` at the bad pixels and their neighbors, with the shape of the cube's
        data. Non-finite pixels are always `False`.
    """
    channel = cube.meta.get("TDESC1")
    pixels, pointing, level2_cdelt = _badpix_table()
    if channel not in pixels:
        msg = f"No bad-pixel table for {channel!r}; the tables cover {sorted(pixels)}."
        raise ValueError(msg)
    root, item = _root_and_item(cube)
    if cube.meta.get("frame headers") is None or not isinstance(root, gwcs.WCS):
        msg = "The dust mask needs a cube that was read from a Level 2 slit-jaw file and not rebinned or reprojected."
        raise ValueError(msg)
    spatial = item[1:]  # the y and x slices of the cube
    if not all(isinstance(axis, slice) for axis in spatial):
        msg = "The dust mask needs both spatial axes. Use cube[:, 5:6] in place of cube[:, 5] to keep the axis."
        raise ValueError(msg)
    detector_x, detector_y = pixels[channel]
    cpx1, cpx2, cdelt, roll = pointing[channel]
    sum_x, sum_y = cube.meta.x_summing_factor, cube.meta.y_summing_factor

    def per_frame(name):
        return np.atleast_1d(cube.meta[name].to_value(u.pix))

    def to_level2(dx, dy):
        # Convert offsets in detector pixels to pixels of the cube: rotate by the roll of the detector relative to
        # the slit, rescale to the Level 2 plate scale and divide by the summing
        distance = np.hypot(dx, dy) * cdelt / level2_cdelt
        angle = np.arctan2(dx, dy) - np.deg2rad(roll)
        return distance * np.sin(angle) / sum_x, distance * np.cos(angle) / sum_y

    # The offset of each bad pixel from the slit center, a 1-based FITS pixel. As in iris_prep_align_image (SolarSoft),
    # the position of a bad pixel is the center of its summed pixel.
    offset_x, offset_y = to_level2(
        detector_x // sum_x * sum_x + (sum_x - 1) / 2 - (cpx1 - 1),
        detector_y // sum_y * sum_y + (sum_y - 1) / 2 - (cpx2 - 1),
    )
    # iris_prep.pro shifted each image, with its bad pixels, to bring the slit to its target. The shift is recorded in
    # summed pixels. If it came from the fiducial trend, it includes the nominal shift, from the slit center of the
    # passband to the target, along each axis where the trend did not fail.
    flag = np.atleast_1d(cube.meta["image shift flag"]).astype(int)
    trend = (flag & _FIDUCIAL_TREND) != 0
    shift_x, shift_y = to_level2(
        per_frame("image x shift") * sum_x - (trend & ((flag & _X_FAILED) == 0)) * (_TARGET_SLIT[0] - cpx1),
        per_frame("image y shift") * sum_y - (trend & ((flag & _Y_FAILED) == 0)) * (_TARGET_SLIT[1] - cpx2),
    )
    slit_x, slit_y = per_frame("slit x position"), per_frame("slit y position")
    ny, nx = cube.data.shape[-2:]
    # One pixel of margin, so a bad pixel just outside a crop still dilates into it
    mask = np.zeros((len(slit_x), ny + 2, nx + 2), dtype=bool)
    x = offset_x - (spatial[1].start or 0) + (slit_x + shift_x)[:, np.newaxis] + 1
    y = offset_y - (spatial[0].start or 0) + (slit_y + shift_y)[:, np.newaxis] + 1
    frame = np.broadcast_to(np.arange(len(slit_x))[:, np.newaxis], x.shape)
    # Floor and ceil in both axes, as the IDL routine does, so the mapped mask has no gaps
    for xi in (np.floor(x), np.ceil(x)):
        for yi in (np.floor(y), np.ceil(y)):
            inside = (xi >= 0) & (xi <= nx + 1) & (yi >= 0) & (yi <= ny + 1)
            mask[frame[inside], yi[inside].astype(int), xi[inside].astype(int)] = True
    # Dust in the images is one Level 2 pixel wider on each side than in the list. IRIS_DUSTBUSTER smooths the list
    # over 5 detector pixels instead.
    mask = ndimage.binary_dilation(mask, structure=np.ones((1, 3, 3), dtype=bool))[:, 1:-1, 1:-1]
    mask = mask.reshape(cube.data.shape)
    # Dead columns in the list also cross the edge of the frame, which has no data
    return mask & np.asarray(np.isfinite(cube.data))


def _local_median(frame, invalid, rows, cols, spatial_box):
    """
    Return the median around each pixel, from the smallest box with valid pixels.

    Four box sizes are tried, and the result is NaN if none has valid pixels.
    """
    masked_frame = np.where(invalid | ~np.isfinite(frame), np.nan, frame)
    medians = np.full(rows.size, np.nan)
    for factor in (1, 2, 4, 8):
        box = factor * (spatial_box - 1) + 1
        left = np.isnan(medians)
        if not left.any():
            break
        padded = np.pad(masked_frame, box // 2, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, (box, box))[rows[left], cols[left]]
        with warnings.catch_warnings():
            # A box entirely inside a dust spot has no valid pixels.
            warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
            medians[left] = np.nanmedian(windows, axis=(1, 2))
    return medians


def remove_dust(cube, *, max_frame_distance=2, spatial_box=3):
    """
    Replace dust-darkened pixels in an IRIS image cube.

    This routine is inspired by SolarSoft's ``IRIS_DUSTBUSTER``. Each bad pixel from
    `~irispy.dust.calculate_dust_mask` is replaced by the median of the same pixel in the
    neighboring frames. If the dust covers it in those frames too, it is replaced by the median of the
    pixels around it in its own frame. The dust moves with the slit, so the neighboring frames help
    only if the slit moves between them, as in a raster. Dust pixels that cannot be replaced keep their
    value and are masked.
    To mask the dust without replacing it, use ``cube.mask | calculate_dust_mask(cube)``.

    Parameters
    ----------
    cube : `~irispy.sji.SJICube`
        The image cube to clean. Two-dimensional image slices are also supported.
        Unless the data are already per second, the neighboring frames are scaled to the exposure
        time of the frame that is repaired.
    max_frame_distance : `int`, optional
        How far away a neighboring frame can be. Defaults to 2, as in the IDL routine, which uses the two
        frames before and the two after. 0 uses the local median only.
    spatial_box : `int`, optional
        Width in pixels of the box for the local median, an odd number. If the box has no valid pixels, it is
        enlarged up to three times, to 5, 9 and 17 pixels for the default of 3. In faint images, where a typical
        pixel has less than about 10 DN in the FUV passbands or 20 DN in the NUV ones, a box of 5 gives better
        values. Set ``spatial_box=1`` to use neighboring frames only.
        The IDL routine uses at least 16 pixels, which smooths out more of the solar structure.

    Returns
    -------
    `~irispy.sji.SJICube`
        A new cube with repaired dust pixels, in the floating-point type of the data:
        float32 for Level 2 data.

    Notes
    -----
    Masked and non-finite pixels keep their values and masks.

    A repaired pixel keeps its original uncertainty, which can be far too small. Leave out the pixels of
    `~irispy.dust.calculate_dust_mask` from calculations that use the uncertainties as weights.
    """
    cube = _in_memory(cube)
    excluded = _boolean_mask(cube)
    dust_mask = calculate_dust_mask(cube) & ~excluded
    clean_data = np.array(cube.data, dtype=np.promote_types(cube.data.dtype, np.float32))
    invalid_mask = excluded | dust_mask
    output_mask = invalid_mask.copy()
    # Views with a frame axis, which has length 1 for a single image
    frames, dust, invalid, unfilled = (
        array.reshape(-1, *cube.data.shape[-2:]) for array in (clean_data, dust_mask, invalid_mask, output_mask)
    )
    # Scale the neighbors by exposure time, unless the data are already per second
    exposure_times = np.ones(len(frames))
    if len(frames) > 1 and u.s not in cube.unit.decompose().bases:
        exposure_times = np.broadcast_to(cube.exposure_time.to_value(u.s), len(frames))
    for index, frame in enumerate(frames):
        rows, cols = np.nonzero(dust[index])
        window = np.arange(max(index - max_frame_distance, 0), min(index + max_frame_distance + 1, len(frames)))
        # Values of the neighboring frames at the dust pixels of this frame, one row per neighbor
        neighbors = window[window != index, np.newaxis]
        candidates = frames[neighbors, rows, cols]
        candidates[invalid[neighbors, rows, cols] | ~np.isfinite(candidates)] = np.nan
        with warnings.catch_warnings():
            # A pixel can be dust in every neighbor, and a single image has no neighbors
            warnings.filterwarnings("ignore", "All-NaN slice|Mean of empty slice", RuntimeWarning)
            fill = np.nanmedian(candidates / exposure_times[neighbors] * exposure_times[index], axis=0)
        left = np.isnan(fill)
        fill[left] = _local_median(frame, invalid[index], rows[left], cols[left], spatial_box)
        found = np.isfinite(fill)
        frame[rows[found], cols[found]] = fill[found]
        unfilled[index, rows[found], cols[found]] = False
    return cube.to_nddata(
        data=clean_data,
        mask=output_mask,
        meta=deepcopy(cube.meta),
        nddata_type=type(cube),
        extra_coords=deepcopy(cube.extra_coords),
        global_coords=deepcopy(cube.global_coords),
    )
