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

from irispy._wcs import _root_and_item
from irispy.data import ROOTDIR
from .utils import _boolean_mask, _in_memory

__all__ = ["calculate_dust_mask", "remove_dust"]


# The slit center of every Level 1.5 image, a 1-based FITS pixel: cpx1_1p5 and cpx2_1p5 of iris_mk_pointdb (SolarSoft)
_TARGET_SLIT = (521, 509)


@functools.cache
def _badpix_table():
    """
    The detector pixels and pointing constants per passband, and the Level 2 plate
    scale, from the newest pipeline bad-pixel table in ``irispy/data``.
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
    The IRIS pipeline's bad pixels (dust and dead pixels) in the frame of a slit-jaw
    cube.

    Parameters
    ----------
    cube : `~irispy.sji.SJICube`
        A slit-jaw cube read from a Level 2 file, or a slice of one in time or space.

    Returns
    -------
    `numpy.ndarray` of `bool`
        `True` at the bad pixels and their neighbors, with the shape of the cube's
        data. Pixels without a value (non-finite) stay `False`.
    """
    channel = cube.meta.get("TDESC1")
    pixels, pointing, level2_cdelt = _badpix_table()
    if channel not in pixels:
        msg = f"No bad-pixel table for {channel!r}; the tables cover {sorted(pixels)}."
        raise ValueError(msg)
    root, item = _root_and_item(cube)
    if cube.meta.get("frame_wcs_headers") is None or not isinstance(root, gwcs.WCS):
        msg = "The bad pixels can be placed only in a cube read from a Level 2 slit-jaw file and not rebinned."
        raise ValueError(msg)
    spatial = item[1:]  # the cube's slice after the time axis, in array order
    if not all(isinstance(axis, slice) for axis in spatial):
        msg = "The bad pixels can be placed only in an image, not in a 1-D cut of one."
        raise ValueError(msg)
    detector_x, detector_y = pixels[channel]
    cpx1, cpx2, cdelt, roll = pointing[channel]
    sum_x, sum_y = cube.meta.x_summing_factor, cube.meta.y_summing_factor

    def per_frame(name, unit=u.pix):
        if cube.data.ndim == 2:
            return np.atleast_1d(cube.global_coords[name].to_value(unit))
        return cube.axis_world_coords(wcs=cube.extra_coords[name])[0].to_value(unit)

    def to_level2(dx, dy):
        # From detector pixels to the cube's: rotated by the detector's roll against the slit, scaled from the
        # detector's plate scale to the Level 2 one, and summed
        distance = np.hypot(dx, dy) * cdelt / level2_cdelt
        angle = np.arctan2(dx, dy) - np.deg2rad(roll)
        return distance * np.sin(angle) / sum_x, distance * np.cos(angle) / sum_y

    # A bad pixel's summed pixel relative to the slit center (the pointing database's 1-based FITS pixel), in detector
    # pixels as iris_prep_align_image (SolarSoft) has it: the center of a summed pixel is (sum - 1) / 2 pixels in
    offset_x, offset_y = to_level2(
        detector_x // sum_x * sum_x + (sum_x - 1) / 2 - (cpx1 - 1),
        detector_y // sum_y * sum_y + (sum_y - 1) / 2 - (cpx2 - 1),
    )
    # iris_prep shifted each image to bring the slit to its target, and the bad pixels it had zeroed moved along.
    # The recorded shift, in summed pixels, also holds the nominal one, from the passband's slit center to the target,
    # when it came from the fiducial trend (bit 32) and that did not fail in x (bit 4) or in y (bit 64): iris_prep.pro
    flag = per_frame("pofffsji", u.one).astype(int)
    shift_x, shift_y = to_level2(
        per_frame("poffxsji") * sum_x - ((flag & 36) == 32) * (_TARGET_SLIT[0] - cpx1),
        per_frame("poffysji") * sum_y - ((flag & 96) == 32) * (_TARGET_SLIT[1] - cpx2),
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
    # The list is one Level 2 pixel tight on the images; IRIS_DUSTBUSTER smooths it over 5 detector pixels
    mask = ndimage.binary_dilation(mask, structure=np.ones((1, 3, 3), dtype=bool))[:, 1:-1, 1:-1]
    mask = mask.reshape(cube.data.shape)
    # The dead columns of a record run through the frame's edge, which holds no values
    return mask & np.asarray(np.isfinite(cube.data))


def _local_median(frame, invalid, rows, cols, spatial_box):
    """
    The median of the first box around each pixel that holds valid pixels, else NaN.

    Edge padding matches ``generic_filter`` with ``mode="nearest"``.
    """
    masked_frame = np.where(invalid | ~np.isfinite(frame), np.nan, frame)
    medians = np.full(rows.size, np.nan)
    for box in (spatial_box, 2 * spatial_box - 1, 4 * spatial_box - 3):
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


def remove_dust(cube, *, temporal_window=2, spatial_box=5):
    """
    Replace dust-darkened pixels in an IRIS image cube.

    This routine is inspired by SolarSoft's ``IRIS_DUSTBUSTER``. Each bad pixel of
    `~irispy.utils.dust.calculate_dust_mask` gets the median of the same pixel in the
    neighboring frames. Where the dust covers those too, it gets the local median of its own frame.
    The dust moves with the slit, so neighboring frames help only when the slit moves between them,
    as in a raster; in a sit-and-stare only the local median fills the dust.
    Dust pixels that neither can fill keep their value and stay masked.
    To mask the dust without replacing it, use ``cube.mask | calculate_dust_mask(cube)``.

    Parameters
    ----------
    cube : `~irispy.sji.SJICube`
        The image cube to clean. Two-dimensional image slices are also supported.
        In a cube of counts, the neighboring frames are scaled to the exposure time of the frame
        they repair; an exposure-corrected or calibrated cube is not scaled.
    temporal_window : `int`, optional
        Number of neighboring frames to use on either side. Defaults to 2, as in the IDL routine.
        0 uses the local median only.
    spatial_box : `int`, optional
        Width in pixels of the box for the local median, an odd number. If the dust fills it, boxes of
        ``2 * spatial_box - 1`` and ``4 * spatial_box - 3`` pixels follow. Defaults to 5.

    Returns
    -------
    `~irispy.sji.SJICube`
        A new cube with repaired dust pixels, in the floating-point type of the data:
        float32 for Level 2 data.

    Notes
    -----
    Pixels without a value (non-finite) are never repaired.

    A repaired pixel keeps the uncertainty it had as dust, which can be far too small. Leave out the pixels
    of `~irispy.utils.dust.calculate_dust_mask` where you weight by the uncertainties.
    """
    cube = _in_memory(cube)
    dust_mask = calculate_dust_mask(cube)
    clean_data = np.array(cube.data, dtype=np.promote_types(cube.data.dtype, np.float32))
    invalid_mask = _boolean_mask(cube) | dust_mask
    output_mask = invalid_mask.copy()
    # Views with one frame for an image
    frames, dust, invalid, unfilled = (
        array.reshape(-1, *cube.data.shape[-2:]) for array in (clean_data, dust_mask, invalid_mask, output_mask)
    )
    # Counts scale with the exposure time and a rate does not, the test sunraster's
    # exposure time correction makes
    exposure_times = np.ones(len(frames))
    if len(frames) > 1 and u.s not in cube.unit.decompose().bases:
        exposure_times = np.broadcast_to(cube.exposure_time.to_value(u.s), len(frames))
    for index, frame in enumerate(frames):
        rows, cols = np.nonzero(dust[index])
        window = np.arange(max(index - temporal_window, 0), min(index + temporal_window + 1, len(frames)))
        # The neighbors' values at this frame's dust pixels only, one row per neighbor
        neighbors = window[window != index, np.newaxis]
        candidates = frames[neighbors, rows, cols]
        candidates[invalid[neighbors, rows, cols] | ~np.isfinite(candidates)] = np.nan
        with warnings.catch_warnings():
            # Dust in every neighbor, and an image, which has no neighbor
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
