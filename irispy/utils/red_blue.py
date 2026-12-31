"""
Red-blue asymmetry utilities for IRIS spectrogram cubes.
"""

import numpy as np

import astropy.units as u
from astropy import constants

from irispy.spectrograph import RasterCollection, _wavelength_indices
from irispy.utils._spectral import (
    _QualityFlag,
    _to_unit,
    check_velocity_range,
    make_map_cube,
    make_spatial_template,
    resolve_rest_wavelength,
)
from irispy.utils.utils import _boolean_mask, _in_memory, _saturated_pixels

__all__ = ["RBAQualityFlag", "calculate_red_blue_asymmetry"]

# The number of profiles measured at a time, as that holds several copies of them
_CHUNK_ROWS = 10000


class RBAQualityFlag(_QualityFlag):
    """
    Quality flags for the red-blue asymmetry of each profile.
    """

    OK = (0, "ok")
    NO_FINITE_DATA = (1, "no finite pixel within velocity_range[1] of rest_wavelength")
    PEAK_AT_EDGE = (
        2,
        (
            "peak at the first or last pixel within velocity_range[1] of rest_wavelength, "
            "with the profile still rising beyond it"
        ),
    )
    NO_POSITIVE_PEAK = (5, "no pixel above zero within velocity_range[1] of rest_wavelength")
    INCOMPLETE_WINGS = (6, "incomplete red or blue wing coverage")
    LOW_SIGNAL = (7, "below min_intensity")
    SATURATED = (8, "saturated")


def _limited_slope(profiles):
    """
    The change of intensity across each pixel, from its two neighbors.

    A line can be so steep that the part of a pixel inside a wing is much fainter than
    the rest. The smaller step to a neighbor limits the slope, as a cosmic ray next to a
    wing would otherwise leak in.
    """
    rise = np.diff(profiles, axis=-1, prepend=np.nan, append=np.nan)
    before, after = rise[:, :-1], rise[:, 1:]
    limit = np.minimum(np.abs(before + after) / 2, 2 * np.minimum(np.abs(before), np.abs(after)))
    return np.where(before * after > 0, np.sign(before) * limit, 0)


@u.quantity_input
def calculate_red_blue_asymmetry(
    cube,
    *,
    rest_wavelength: u.AA = None,
    velocity_range: u.km / u.s = (50, 150) * u.km / u.s,
    min_intensity=None,
):
    """
    Calculate red-blue asymmetry maps from a spectrogram cube.

    The asymmetry is computed for each spatial pixel as
    :math:`(I_R - I_B) / I_p`, where ``I_R`` and ``I_B`` are mean intensities
    in matching red and blue velocity ranges and ``I_p`` is the peak intensity (see Notes).

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube`
        Keep at least one axis besides wavelength for the output maps.
        For one spectrum from a single scan, use ``scan[3, 24:25]``.
    rest_wavelength : `astropy.units.Quantity`, optional
        Doppler reference. Supply it when the :ref:`default rest wavelength <irispy-default-rest-wavelength>`
        is ambiguous or unavailable.
    velocity_range : `astropy.units.Quantity`, optional
        Two positive velocities. The red wing spans these velocities and the blue wing their
        negatives, both measured from the peak of each profile, which is looked for no farther
        than the upper velocity from ``rest_wavelength`` (see Notes).
    min_intensity : `astropy.units.Quantity`, optional
        Minimum intensity of the peak pixel (see Notes). We flag weaker profiles as
        `~irispy.utils.red_blue.RBAQualityFlag.LOW_SIGNAL`. By default there is no intensity cutoff.
        ``u.DN`` stands for the data's DN.

    Returns
    -------
    `irispy.spectrograph.RasterCollection`
        The ``"red_blue_asymmetry"`` and ``"quality"`` maps retain all axes except wavelength.
        The asymmetry is NaN and masked wherever ``"quality"`` is not
        `~irispy.utils.red_blue.RBAQualityFlag.OK`.
        ``meta["rest wavelength"]`` of each map is the rest wavelength that was used.

        The outputs have ``uncertainty=None``. See :ref:`irispy-red-blue-noise`
        for an example of how to test sensitivity to noise.

    Raises
    ------
    ValueError
        If no wavelength lies within ``velocity_range[1]`` of ``rest_wavelength``, as when the cube
        does not cover it.

    Notes
    -----
    Red-blue asymmetries were used to find the upflows of the transition region and corona by
    :cite:t:`depontieu2009` and :cite:t:`tian2011`. This function is not a port of either method.
    These choices are its own, and the papers should be consulted before comparing values with
    theirs: the wings are means of the measured pixels, and the default wing range of 50 to 150 km/s
    has no source.

    The peak pixel of a profile is its brightest pixel within ``velocity_range[1]`` of
    ``rest_wavelength``. A profile with no finite pixel there is flagged
    `~irispy.utils.red_blue.RBAQualityFlag.NO_FINITE_DATA`. A peak pixel that is the first or last
    there is measured when the next pixel beyond it is lower, and flagged
    `~irispy.utils.red_blue.RBAQualityFlag.PEAK_AT_EDGE` when that pixel is as bright or brighter,
    missing or past the end of the window, as the profile may still rise there. The peak is the
    vertex of the parabola through the peak pixel and the pixels on either side, or the peak
    pixel when one of those is missing, and ``I_p`` is its height, at most 1.125 times the peak
    pixel. A profile whose peak pixel is not above zero is flagged
    `~irispy.utils.red_blue.RBAQualityFlag.NO_POSITIVE_PEAK`. ``I_R`` and ``I_B`` are the means over
    ``velocity_range`` either side of the peak, each pixel weighted by how much of it lies in the
    range. Across a pixel that a wing cuts, the intensity follows the slope between its neighbors.
    Negative pixels are kept, as noise about zero averages to zero. A profile with a missing pixel
    in a wing is flagged `~irispy.utils.red_blue.RBAQualityFlag.INCOMPLETE_WINGS`.

    In a line with two peaks of similar brightness, such as Mg II k, noise or spectral binning can
    change which peak is the brightest, and with it the sign of the asymmetry.

    Profiles with a saturated pixel (see :ref:`irispy-tutorial-saturated-data`) within
    ``velocity_range[1]`` of ``rest_wavelength``, where the peak is looked for, or within
    ``velocity_range[1]`` of the peak, are flagged `~irispy.utils.red_blue.RBAQualityFlag.SATURATED`.
    Subtract a background first with `~irispy.utils.spectrograph.subtract_background` if the line
    sits on one.

    To compare several bands using the same peak for each profile, see
    :ref:`irispy-red-blue-velocity-bands`.
    """
    if min_intensity is not None:
        min_intensity = _to_unit(min_intensity, cube.unit, "min_intensity")
    rest_wavelength = resolve_rest_wavelength(cube, rest_wavelength).to(u.AA)
    check_velocity_range(velocity_range)
    if velocity_range[0] < 0:
        msg = f"velocity_range must be positive, not {velocity_range}"
        raise ValueError(msg)

    wavelength_axis = cube.wavelength_axis
    wavelengths = cube.spectral_axis
    velocity = ((wavelengths - rest_wavelength) / rest_wavelength * constants.c).to_value(u.km / u.s)
    velocity_range_kms = tuple(velocity_range.to_value(u.km / u.s))
    low, high = velocity_range_kms
    step = (cube.spectral_dispersion / rest_wavelength * constants.c).to_value(u.km / u.s)
    # The peak is within high of rest, a wing ends within high of the peak, and the pixel it ends in
    # needs its neighbor
    reach = np.abs(velocity) <= 2 * high + 2 * step
    velocity = velocity[reach]
    # The pixels the peak is looked for in, so that another line, the end of the window or a
    # spike brighter than the line is not taken for it
    limits = rest_wavelength * (1 + [-high, high] * u.km / u.s / constants.c)
    searched = _wavelength_indices(wavelengths[reach], limits, allow_empty=True)
    if not searched.size:
        covered = np.sort(wavelengths.to_value(u.AA)[[0, -1]])
        msg = (
            f"No wavelength of the cube ({covered[0]:.2f} to {covered[1]:.2f} Å) lies within "
            f"velocity_range[1]={high} km/s of rest_wavelength={rest_wavelength.to_value(u.AA):.3f} Å"
        )
        raise ValueError(msg)
    first, last = searched[0], searched[-1]
    in_range = slice(first, last + 1)

    cube = _in_memory(cube)
    # One row per spatial pixel, NaN where a pixel is missing
    data, mask, saturated = (
        np.moveaxis(values, wavelength_axis, -1)[..., reach]
        for values in (np.asarray(cube.data), _boolean_mask(cube), _saturated_pixels(cube))
    )
    output_shape = data.shape[:-1]
    data = np.where(mask | ~np.isfinite(data), np.nan, data.astype(float)).reshape(-1, velocity.size)
    saturated = saturated.reshape(data.shape)
    quality = np.empty(len(data), dtype=np.uint8)
    red_blue = np.full(len(data), np.nan)

    for start_row in range(0, len(data), _CHUNK_ROWS):
        rows = slice(start_row, start_row + _CHUNK_ROWS)
        profiles = data[rows]
        peak_index = first + np.argmax(np.nan_to_num(profiles[:, in_range], nan=-np.inf), axis=-1)
        # The peak pixel and its neighbors; at an end of the window, the peak pixel stands in for the
        # missing neighbor
        around = np.clip(peak_index[:, None] + [-1, 0, 1], 0, velocity.size - 1)
        below, top, above = np.take_along_axis(profiles, around, axis=-1).T
        rising = ((peak_index == first) & ~(below < top)) | ((peak_index == last) & ~(above < top))
        # Each profile is centered on the vertex of the parabola through its peak pixel and the two
        # neighbors, or on the peak pixel when a neighbor is missing. Centered on the peak pixel, a
        # symmetric line between two pixels had an asymmetry as large as real ones.
        # The vertex is within half a pixel, but for a rising profile, which is flagged
        with np.errstate(divide="ignore", invalid="ignore"):
            offset = np.nan_to_num(np.clip(0.5 * (below - above) / (below - 2 * top + above), -0.5, 0.5))
        # Its height is at most an eighth above a peak pixel with neighbors above zero. A dip beside a
        # cosmic ray would take it far higher
        height = np.minimum(top + np.nan_to_num(offset * (above - below) / 4), 1.125 * top)
        from_center = velocity - (velocity[peak_index] + offset * step)[:, None]

        slope = _limited_slope(profiles) / step
        means = []
        for start, stop in ((low, high), (-high, -low)):
            left = np.maximum(from_center - step / 2, start)
            right = np.minimum(from_center + step / 2, stop)
            # Each pixel counts by how much of it lies in the wing
            weight = np.clip(right - left, 0, None)
            intensity = profiles + slope * ((left + right) / 2 - from_center)
            # NaN if a pixel of the wing is missing or the window ends inside it, as the mean of the rest of
            # a sloping wing is not its mean
            total = np.where(weight > 0, weight * intensity, 0).sum(axis=-1)
            means.append(np.where(np.isclose(weight.sum(axis=-1), high - low), total, np.nan) / (high - low))
        difference = means[0] - means[1]

        # A saturated pixel counts where the peak is looked for, as a masked saturated peak leaves a fainter
        # one to be found, and in the wings, but not elsewhere, as C II 1334 is for C II 1336
        near = np.abs(from_center) <= high + step / 2
        near[:, in_range] = True
        # The first that applies
        flags = {
            RBAQualityFlag.SATURATED: (saturated[rows] & near).any(axis=-1),
            RBAQualityFlag.LOW_SIGNAL: top < (-np.inf if min_intensity is None else min_intensity.value),
            RBAQualityFlag.NO_FINITE_DATA: np.isnan(top),
            RBAQualityFlag.PEAK_AT_EDGE: rising,
            RBAQualityFlag.NO_POSITIVE_PEAK: top <= 0,
            RBAQualityFlag.INCOMPLETE_WINGS: np.isnan(difference),
        }
        quality[rows] = np.select(list(flags.values()), list(flags), RBAQualityFlag.OK)
        np.divide(difference, height, out=red_blue[rows], where=quality[rows] == RBAQualityFlag.OK)

    red_blue = red_blue.reshape(output_shape)
    quality = quality.reshape(output_shape)

    meta = {
        "rest wavelength": rest_wavelength,
        "rba_velocity_range": velocity_range_kms,
    }

    template = make_spatial_template(cube, wavelength_axis)
    result_cubes = [
        ("red_blue_asymmetry", make_map_cube(template, red_blue, u.dimensionless_unscaled, mask_invalid=True)),
        ("quality", make_map_cube(template, quality, u.dimensionless_unscaled)),
    ]
    for _, map_cube in result_cubes:
        map_cube.meta.update(meta)

    return RasterCollection(result_cubes, aligned_axes=(tuple(range(len(output_shape))),) * 2)
