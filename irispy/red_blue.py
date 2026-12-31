"""
Red-blue asymmetry utilities for IRIS spectrogram cubes.
"""

import numpy as np

import astropy.units as u
from astropy import constants

from ndcube import NDCollection

from irispy._pixels import _boolean_mask, _in_memory, _saturated_pixels
from irispy._spectral import (
    _QualityFlag,
    _to_unit,
    check_velocity_range,
    make_map_cube,
    make_spatial_template,
    resolve_rest_wavelength,
)
from irispy._wcs import _wavelength_indices

__all__ = ["RedBlueQualityFlag", "calculate_red_blue_asymmetry"]

# The number of spectra measured at a time, to limit the memory used by the several copies made of them
_CHUNK_ROWS = 10000


class RedBlueQualityFlag(_QualityFlag):
    """
    Quality flags for the red-blue asymmetry of each spectrum.
    """

    OK = (0, "ok")
    NO_FINITE_DATA = (1, "no finite pixel within wing_range[1] of rest_wavelength")
    PEAK_AT_EDGE = (
        2,
        (
            "peak at the first or last pixel within wing_range[1] of rest_wavelength, "
            "with the profile still rising beyond it"
        ),
    )
    # 3 and 4 belonged to flags that are gone. The others keep their numbers, so saved maps keep their meaning.
    NO_POSITIVE_PEAK = (5, "no pixel above zero within wing_range[1] of rest_wavelength")
    INCOMPLETE_WINGS = (6, "incomplete red or blue wing coverage")
    LOW_SIGNAL = (7, "below min_peak_intensity")
    SATURATED = (8, "saturated")


def _limited_slope(profiles):
    """
    Estimate the change of intensity across each pixel from its two neighbors.

    This is needed for pixels that are only partly inside a wing, because the intensity
    of a steep line changes strongly within a pixel. The smaller difference to a
    neighbor limits the slope, so that a cosmic ray next to a wing has little effect.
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
    wing_range: u.km / u.s = (50, 150) * u.km / u.s,
    min_peak_intensity=None,
):
    """
    Calculate red-blue asymmetry maps from a spectrogram cube.

    The asymmetry is computed for each spatial pixel as
    :math:`(I_R - I_B) / I_p`, where ``I_R`` and ``I_B`` are mean intensities
    in matching red and blue velocity ranges and ``I_p`` is the peak intensity (see Notes).

    Parameters
    ----------
    cube : `irispy.spectrograph.SGCube`
        Input cube with a wavelength axis and at least one other axis.
        For one spectrum from a single scan, use ``scan[3, 24:25]``.
    rest_wavelength : `astropy.units.Quantity`, optional
        Rest wavelength of the line. Pass it if the :ref:`default rest wavelength <irispy-default-rest-wavelength>`
        is ambiguous or unavailable.
    wing_range : `astropy.units.Quantity`, optional
        Two velocities of 0 or more, measured from the peak of each spectrum. The red wing lies between
        them, and the blue wing between their negatives. The peak is searched for within the upper
        velocity of ``rest_wavelength`` (see Notes).
    min_peak_intensity : `astropy.units.Quantity`, optional
        Minimum intensity of the peak pixel (see Notes). Weaker spectra are flagged as
        `~irispy.red_blue.RedBlueQualityFlag.LOW_SIGNAL`. By default there is no intensity cutoff.
        ``u.DN`` means the DN of the data.

    Returns
    -------
    `ndcube.NDCollection`
        The ``"red_blue_asymmetry"`` and ``"quality"`` maps retain all axes except wavelength.
        The asymmetry is NaN and masked wherever ``"quality"`` is not
        `~irispy.red_blue.RedBlueQualityFlag.OK`.
        ``meta["rest wavelength"]`` of each map is the rest wavelength that was used, and
        ``meta["wing range"]`` is ``wing_range`` in km/s.

        The maps have no uncertainty. See :ref:`irispy-red-blue-noise` for an example of how to
        test the effect of noise.

    Raises
    ------
    ValueError
        If the cube has no wavelength within ``wing_range[1]`` of ``rest_wavelength``.

    Notes
    -----
    :cite:t:`depontieu2009` and :cite:t:`tian2011` used red-blue asymmetries to find upflows in the
    transition region and corona. This function is not a port of either method, so read the papers
    before comparing values with theirs. Here, the wings are means of the measured pixels. The default
    range of 50 to 150 km/s is not taken from a publication.

    The asymmetry of each spectrum is calculated in these steps:

    * The peak pixel is the brightest pixel within ``wing_range[1]`` of ``rest_wavelength``.
      The spectrum is flagged `~irispy.red_blue.RedBlueQualityFlag.NO_FINITE_DATA` if it has no finite
      pixel there, and `~irispy.red_blue.RedBlueQualityFlag.NO_POSITIVE_PEAK` if the peak pixel is not
      above zero.
    * If the peak pixel is the first or last pixel of this range, the next pixel outside the range must be
      fainter. Otherwise the intensity may still rise there, and the spectrum is flagged
      `~irispy.red_blue.RedBlueQualityFlag.PEAK_AT_EDGE`.
    * The peak is the vertex of the parabola through the peak pixel and its two neighbors, or the peak
      pixel itself if a neighbor is missing. ``I_p`` is the height of the peak, limited to 1.125 times the
      peak pixel.
    * ``I_R`` and ``I_B`` are the means over ``wing_range`` on the red and blue side of the peak. Each
      pixel is weighted by the part of it inside the range. If only a part is inside, its intensity is
      corrected with the slope between the neighboring pixels. Negative pixels are kept, because noise around
      zero averages to zero. The spectrum is flagged
      `~irispy.red_blue.RedBlueQualityFlag.INCOMPLETE_WINGS` if a pixel in a wing is missing
      or outside the spectral window.

    In a line with two peaks of similar brightness, such as Mg II k, noise or spectral binning can
    change which peak is the brightest, and with it the sign of the asymmetry.

    Spectra with a saturated pixel (see :ref:`irispy-tutorial-saturated-data`) within
    ``wing_range[1]`` of ``rest_wavelength`` or of the peak are flagged
    `~irispy.red_blue.RedBlueQualityFlag.SATURATED`.

    If the spectrum has a background, subtract it first with
    `~irispy.calibration.subtract_background`.

    To compare several bands using the same peak for each profile, see
    :ref:`irispy-red-blue-velocity-bands`.
    """
    if min_peak_intensity is not None:
        min_peak_intensity = _to_unit(min_peak_intensity, cube.unit, "min_peak_intensity")
    rest_wavelength = resolve_rest_wavelength(cube, rest_wavelength).to(u.AA)
    check_velocity_range(wing_range, "wing_range")
    if wing_range[0] < 0:
        msg = f"wing_range must not contain negative velocities, but it is {wing_range}"
        raise ValueError(msg)

    wavelength_axis = cube._wavelength_axis
    wavelengths = cube.spectral_axis
    velocity = ((wavelengths - rest_wavelength) / rest_wavelength * constants.c).to_value(u.km / u.s)
    low, high = wing_range.to_value(u.km / u.s)
    step = (cube.spectral_dispersion / rest_wavelength * constants.c).to_value(u.km / u.s)
    # The peak is at most high from the rest wavelength and a wing ends at most high from the peak. The last
    # pixel of the wing also needs its neighbor.
    reach = np.abs(velocity) <= 2 * high + 2 * step
    velocity = velocity[reach]
    # Search for the peak only in these pixels, so that another line or a spike elsewhere is not used instead
    limits = rest_wavelength * (1 + [-high, high] * u.km / u.s / constants.c)
    searched = _wavelength_indices(wavelengths[reach], limits, allow_empty=True)
    if not searched.size:
        covered = np.sort(wavelengths.to_value(u.AA)[[0, -1]])
        msg = (
            f"No wavelength of the cube ({covered[0]:.2f} to {covered[1]:.2f} Å) lies within "
            f"wing_range[1]={high} km/s of rest_wavelength={rest_wavelength.to_value(u.AA):.3f} Å"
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
        # The peak pixel and its neighbors. At an end of the window, the peak pixel replaces the missing neighbor.
        around = np.clip(peak_index[:, None] + [-1, 0, 1], 0, velocity.size - 1)
        below, top, above = np.take_along_axis(profiles, around, axis=-1).T
        rising = ((peak_index == first) & ~(below < top)) | ((peak_index == last) & ~(above < top))
        # Center each spectrum on the vertex of the parabola through its peak pixel and the two neighbors. If it
        # were centered on the peak pixel, a symmetric line that peaks between two pixels would get an asymmetry
        # as large as real ones. The vertex is within half a pixel, except for rising spectra, which are flagged.
        with np.errstate(divide="ignore", invalid="ignore"):
            offset = np.nan_to_num(np.clip(0.5 * (below - above) / (below - 2 * top + above), -0.5, 0.5))
        # If the neighbors are positive, the vertex is at most 1/8 higher than the peak pixel. Limit it to that, as
        # a dip next to a cosmic ray would make it much higher.
        height = np.minimum(top + np.nan_to_num(offset * (above - below) / 4), 1.125 * top)
        from_center = velocity - (velocity[peak_index] + offset * step)[:, None]

        slope = _limited_slope(profiles) / step
        means = []
        for start, stop in ((low, high), (-high, -low)):
            left = np.maximum(from_center - step / 2, start)
            right = np.minimum(from_center + step / 2, stop)
            # Weight each pixel by the part of it inside the wing
            weight = np.clip(right - left, 0, None)
            intensity = profiles + slope * ((left + right) / 2 - from_center)
            # NaN if a pixel of the wing is missing or outside the window, as the mean of the other pixels
            # would be biased
            total = np.where(weight > 0, weight * intensity, 0).sum(axis=-1)
            means.append(np.where(np.isclose(weight.sum(axis=-1), high - low), total, np.nan) / (high - low))
        difference = means[0] - means[1]

        # Flag saturated pixels in the wings and where the peak is searched for, as a fainter peak is found if the
        # real one is saturated and masked. Ignore them elsewhere, such as in C II 1334 when measuring C II 1336.
        near = np.abs(from_center) <= high + step / 2
        near[:, in_range] = True
        # The first flag that applies is used
        flags = {
            RedBlueQualityFlag.SATURATED: (saturated[rows] & near).any(axis=-1),
            RedBlueQualityFlag.LOW_SIGNAL: top < (-np.inf if min_peak_intensity is None else min_peak_intensity.value),
            RedBlueQualityFlag.NO_FINITE_DATA: np.isnan(top),
            RedBlueQualityFlag.PEAK_AT_EDGE: rising,
            RedBlueQualityFlag.NO_POSITIVE_PEAK: top <= 0,
            RedBlueQualityFlag.INCOMPLETE_WINGS: np.isnan(difference),
        }
        quality[rows] = np.select(list(flags.values()), list(flags), RedBlueQualityFlag.OK)
        np.divide(difference, height, out=red_blue[rows], where=quality[rows] == RedBlueQualityFlag.OK)

    red_blue = red_blue.reshape(output_shape)
    quality = quality.reshape(output_shape)

    template = make_spatial_template(cube, wavelength_axis)
    # Each map copies the template's meta
    template.meta["rest wavelength"] = rest_wavelength
    template.meta["wing range"] = wing_range.to(u.km / u.s)
    result_cubes = [
        ("red_blue_asymmetry", make_map_cube(template, red_blue, u.dimensionless_unscaled, mask_invalid=True)),
        ("quality", make_map_cube(template, quality, u.dimensionless_unscaled)),
    ]

    return NDCollection(result_cubes, aligned_axes=(tuple(range(len(output_shape))),) * 2)
