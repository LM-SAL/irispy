"""
Red-blue asymmetry utilities for IRIS spectrogram cubes.
"""

import warnings
from copy import deepcopy
from typing import override

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline

import astropy.units as u
from astropy import constants
from astropy.wcs import WCS

from ndcube import NDMeta

from irispy.meta import _drop_binned_samples
from irispy.spectrograph import RasterCollection, SpectrogramCube
from irispy.utils._spectral import (
    _QualityFlag,
    _to_unit,
    check_scaled,
    check_velocity_range,
    default_rest_wavelength,
    make_map_cube,
    make_spatial_template,
    spectral_extra_coords,
)
from irispy.utils.utils import _boolean_mask, _saturated_pixels

__all__ = ["RBAQualityFlag", "calculate_red_blue_asymmetry"]

# Minimum fraction of each wing, by weight, whose interpolated values must be finite.
# This is a choice of this module, not a value from the literature: a profile with less is
# flagged INCOMPLETE_WINGS.
_MIN_WING_COVERAGE = 0.8
# Spatial pixels whose profiles are interpolated at a time: without return_profiles only one
# chunk of interpolated profiles is held. 1000 is about 1.5 times faster per profile than 20000
# on one thread, and below the roughly 8192 / k profiles from which OpenBLAS solves the spline of
# degree k >= 2 on several threads, for two to three times the CPU time and no faster.
_CHUNK_ROWS = 1000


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
    TOO_FEW_POINTS = (3, "too few finite points")
    INTERP_FAILED = (4, "interpolation failed")
    PEAK_IS_ZERO = (5, "peak is zero or non-finite")
    INCOMPLETE_WINGS = (6, "incomplete red or blue wing coverage")
    LOW_SIGNAL = (7, "below min_intensity")
    SATURATED = (8, "saturated")


def _make_velocity_wcs(array_shape, velocity_axis, velocity_grid, pixel_axis_names):
    """
    Return a profile WCS whose only meaningful world axis is Doppler velocity.

    Do not copy the input cube WCS here: profile cubes may have fewer axes than
    the source cube, so stale FITS-WCS axes can warn or fail during construction.
    """
    naxis = len(array_shape)
    wcs_axis = naxis - 1 - velocity_axis
    cdelt = float(np.nanmean(np.diff(velocity_grid))) if velocity_grid.size > 1 else 1.0

    wcs = WCS(naxis=naxis)
    # mpl-animators labels the sliders from the FITS world axis names.
    wcs.wcs.cname = list(pixel_axis_names)
    wcs.wcs.cname[wcs_axis] = "Velocity"
    wcs.wcs.ctype[wcs_axis] = "VELO"
    wcs.wcs.cunit[wcs_axis] = "km/s"
    # FITS pixel 1 is Python index 0 on every axis.
    wcs.wcs.crpix = np.ones(naxis)
    wcs.wcs.crval[wcs_axis] = float(velocity_grid[0])
    wcs.wcs.cdelt[wcs_axis] = cdelt
    wcs.array_shape = tuple(array_shape)
    wcs.wcs.set()
    return wcs


class _ProfileMeta(NDMeta):
    @override
    def rebin(self, bin_shape):
        return _drop_binned_samples(self, super().rebin(bin_shape))


def _make_profile_cube(cube, *, data, velocity_grid, wavelength_axis, meta):
    # The velocity grid replaces the wavelength samples but leaves the other axes in place.
    axes = {key: dims for key, dims in getattr(cube.meta, "axes", {}).items() if wavelength_axis not in dims}
    for key in ("saturated", "raster binning"):
        meta.pop(key, None)
    if "exposure time" in meta:
        meta["time"] = cube.time
        if "exposure time" in axes:
            axes["time"] = axes["exposure time"]
    return SpectrogramCube(
        data,
        wcs=_make_velocity_wcs(data.shape, wavelength_axis, velocity_grid, cube.wcs.low_level_wcs.pixel_axis_names),
        unit=cube.unit,
        meta=_ProfileMeta(deepcopy(meta), axes=axes, data_shape=data.shape),
        mask=~np.isfinite(data),
        extra_coords=spectral_extra_coords(cube.extra_coords, wavelength_axis, profile=True),
    )


@u.quantity_input
def calculate_red_blue_asymmetry(
    cube,
    *,
    rest_wavelength: u.AA = None,
    velocity_range: u.km / u.s = (50, 150) * u.km / u.s,
    dv: u.km / u.s = 10 * u.km / u.s,
    spline_degree=3,
    min_intensity=None,
    return_profiles=True,
):
    """
    Calculate red-blue asymmetry maps from a spectrogram cube.

    The asymmetry is computed for each spatial pixel as
    :math:`(I_R - I_B) / I_p`, where ``I_R`` and ``I_B`` are mean intensities
    in matching red and blue velocity ranges and ``I_p`` is the interpolated
    peak intensity (see Notes).

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube`
        Keep at least one axis besides wavelength for the output maps.
        For one spectrum from a single scan, use ``scan[3, 24:25]``.
    rest_wavelength : `astropy.units.Quantity`, optional
        Doppler reference. Defaults to ``cube.meta.rest_wavelength`` with a
        :ref:`catalog fallback <irispy-default-rest-wavelength>`. Required if neither is available.
    velocity_range : `astropy.units.Quantity`, optional
        Two positive velocities. The red wing spans these velocities and the blue wing their
        negatives, both measured from the peak of each profile, which is looked for no farther
        than the upper velocity from ``rest_wavelength`` (see Notes).
    dv : `astropy.units.Quantity`, optional
        Velocity spacing of the interpolated profile, which is sampled at multiples of ``dv``
        from the peak of each profile.
    spline_degree : `int`, optional
        Spline degree for `scipy.interpolate.make_interp_spline`.
    min_intensity : `astropy.units.Quantity`, optional
        Minimum intensity of the peak pixel (see Notes). We flag weaker profiles as
        `~irispy.utils.red_blue.RBAQualityFlag.LOW_SIGNAL`. By default there is no intensity cutoff.
        ``u.DN`` stands for the data's DN.
    return_profiles : `bool`, optional
        If `True`, include the ``"interpolated_profile"`` cube in the output.

    Returns
    -------
    `irispy.spectrograph.RasterCollection`
        The ``"red_blue_asymmetry"`` and ``"quality"`` maps retain all axes except wavelength.
        The asymmetry is NaN and masked wherever ``"quality"`` is not
        `~irispy.utils.red_blue.RBAQualityFlag.OK`.
        With ``return_profiles=True``, the last axis of ``"interpolated_profile"``
        is velocity relative to each line peak. The other axes count from zero.
        Use ``profile.time`` for exposure midpoints and ``profile.exposure_time``
        for durations. Keep the scan and step axes separate when binning.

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
    theirs: the profile is interpolated with a spline on a regular velocity grid centered on its
    peak, the asymmetry is the difference of the mean intensities of the two wings over the
    interpolated peak intensity, and the default wing range of 50 to 150 km/s and the requirement
    that 80% of each wing is finite have no source.

    The peak pixel of a profile is its brightest pixel within ``velocity_range[1]`` of
    ``rest_wavelength``. A profile with no finite pixel there is flagged
    `~irispy.utils.red_blue.RBAQualityFlag.NO_FINITE_DATA`. A peak pixel that is the first or last
    there is measured when the next pixel beyond it is lower, and flagged
    `~irispy.utils.red_blue.RBAQualityFlag.PEAK_AT_EDGE` when that pixel is as bright or brighter,
    missing or past the end of the window, as the profile may still rise there. The peak is the
    vertex of the parabola through the peak pixel and the pixels on either side, or the peak
    pixel when one of those is missing. The spline goes through all the pixels of the profile,
    and ``I_p`` is the interpolated profile at the peak. ``I_R`` and ``I_B`` are its means over
    ``velocity_range`` either side of the peak, each of its velocities weighted by how much of the
    ``dv``-wide band centered on it lies in the range, so that they change little with ``dv`` for
    a range several ``dv`` wide. Use a smaller ``dv`` for a narrower range.

    Profiles with a saturated pixel (see :ref:`irispy-tutorial-saturated-data`) within
    ``velocity_range[1]`` of ``rest_wavelength``, where the peak is looked for, or within
    ``velocity_range[1]`` of the peak plus ``dv`` or the cube's wavelength step, whichever is larger,
    are flagged `~irispy.utils.red_blue.RBAQualityFlag.SATURATED`.
    Subtract a background first with `~irispy.utils.spectrograph.subtract_background` if the line
    sits on one.

    To compare several bands using the same peak for each profile, see
    :ref:`irispy-red-blue-velocity-bands`.
    """
    check_scaled(cube)
    if min_intensity is not None:
        min_intensity = _to_unit(min_intensity, cube.unit, "min_intensity")
    if rest_wavelength is None:
        rest_wavelength = default_rest_wavelength(cube)
        if rest_wavelength is None:
            msg = (
                "rest_wavelength was not provided and could not be read from cube.meta. "
                "Pass rest_wavelength explicitly or provide a cube with SGMeta containing TWAVE keywords."
            )
            raise ValueError(msg)
    rest_wavelength = rest_wavelength.to(u.nm)
    if rest_wavelength.shape != () or not np.isfinite(rest_wavelength.value) or rest_wavelength <= 0 * u.nm:
        msg = "rest_wavelength must be a positive finite scalar wavelength"
        raise ValueError(msg)

    check_velocity_range(velocity_range)
    if velocity_range[0] < 0:
        msg = f"velocity_range must be positive, not {velocity_range}"
        raise ValueError(msg)

    dv = dv.to_value(u.km / u.s)
    if dv <= 0:
        msg = "dv must be positive"
        raise ValueError(msg)
    spline_degree = int(spline_degree)
    if spline_degree < 0:
        msg = "spline_degree must be a non-negative integer"
        raise ValueError(msg)

    wavelength_axis = cube.wavelength_axis
    wavelengths = cube.axis_world_coords(wavelength_axis)[0].to(u.nm)
    rest_wavelength = rest_wavelength.to(wavelengths.unit)
    velocity = ((wavelengths - rest_wavelength) / rest_wavelength * constants.c).to_value(u.km / u.s)
    velocity_range_kms = tuple(velocity_range.to_value(u.km / u.s))
    low, high = velocity_range_kms
    # Multiples of dv from the peak, out to at least velocity_range[1] + dv: the grid holds the peak,
    # which I_p is read at, and its wings are mirror images
    steps = np.ceil(high / dv) + 1
    interp_velocity = dv * np.arange(-steps, steps + 1)
    peak_bin = interp_velocity.size // 2
    # Each velocity stands for the dv about it, and a wing weights it by the overlap with
    # velocity_range, so that the wing is the mean over the range whatever dv
    red_weight = np.clip(
        np.minimum(interp_velocity + dv / 2, high) - np.maximum(interp_velocity - dv / 2, low), 0, None
    )
    blue_weight = red_weight[::-1]
    # The pixels the peak is looked for in, so that another line, the end of the window or a
    # spike brighter than the line is not taken for it
    searched = np.flatnonzero(np.abs(velocity) <= high)
    if not searched.size:
        covered = np.sort(wavelengths.to_value(u.AA)[[0, -1]])
        msg = (
            f"No wavelength of the cube ({covered[0]:.2f} to {covered[1]:.2f} Å) lies within "
            f"velocity_range[1]={high} km/s of rest_wavelength={rest_wavelength.to_value(u.AA):.3f} Å"
        )
        raise ValueError(msg)
    first, last = searched[0], searched[-1]
    in_range = slice(first, last + 1)

    data = np.asarray(cube.data, dtype=float)
    data = np.where((data < 0) | _boolean_mask(cube), np.nan, data)
    data = np.moveaxis(data, wavelength_axis, -1)
    output_shape = data.shape[:-1]
    # One row per spatial pixel
    profiles = data.reshape(-1, data.shape[-1])

    quality = np.full(len(profiles), RBAQualityFlag.OK, dtype=np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        raw_peak = np.nanmax(profiles[:, in_range], axis=-1)
    if min_intensity is not None:
        quality[raw_peak < min_intensity.value] = RBAQualityFlag.LOW_SIGNAL

    min_points = spline_degree + 1
    finite = np.isfinite(profiles)
    finite_velocity = np.isfinite(velocity)
    todo = quality == RBAQualityFlag.OK
    quality[todo & ~finite[:, in_range].any(axis=-1)] = RBAQualityFlag.NO_FINITE_DATA
    todo &= quality == RBAQualityFlag.OK
    peak_index = first + np.argmax(np.where(finite[:, in_range], profiles[:, in_range], -np.inf), axis=-1)
    # The peak pixel and its neighbors; at an end of the window, the peak pixel stands in for the
    # missing neighbor
    around = np.clip(peak_index[:, None] + [-1, 0, 1], 0, profiles.shape[1] - 1)
    below, top, above = np.take_along_axis(profiles, around, axis=-1).T
    rising = ((peak_index == first) & ~(below < top)) | ((peak_index == last) & ~(above < top))
    quality[todo & rising] = RBAQualityFlag.PEAK_AT_EDGE
    todo &= quality == RBAQualityFlag.OK
    # The spline goes through all the finite pixels at finite velocities
    points = finite & finite_velocity
    quality[todo & (points.sum(axis=-1) < min_points)] = RBAQualityFlag.TOO_FEW_POINTS
    todo &= quality == RBAQualityFlag.OK
    # Each profile is centered on the vertex of the parabola through its peak pixel and the two
    # neighbors, or on the peak pixel when a neighbor is missing. Centered on the peak pixel, a
    # symmetric line between two pixels had an asymmetry as large as real ones.
    # A flagged peak pixel at an end of the search range can have three pixels in line
    with np.errstate(divide="ignore", invalid="ignore"):
        offset = 0.5 * (below - above) / (below - 2 * top + above)
    center = velocity[peak_index] + np.nan_to_num(offset * (velocity[around[:, 2]] - velocity[around[:, 0]]) / 2)

    # The pixels the peak is looked for in, as a masked saturated peak leaves a fainter one to be
    # found, and those the wings and I_p are interpolated from, with dv or a pixel to spare, as the
    # spline at the end of a wing depends on the next pixel. The latter are measured from the peak
    # pixel where a flag leaves the center meaningless. A saturated line elsewhere in the window, as
    # C II 1334 is for C II 1336, does not flag the profile.
    saturated = np.moveaxis(_saturated_pixels(cube), wavelength_axis, -1).reshape(profiles.shape)
    rows = np.flatnonzero(saturated.any(axis=-1))
    anchor = np.where(todo, center, velocity[peak_index])
    near = np.abs(velocity - anchor[rows, None]) <= high + max(dv, np.abs(np.diff(velocity)).max(initial=0))
    near[:, in_range] = True
    quality[rows[(saturated[rows] & near).any(axis=-1)]] = RBAQualityFlag.SATURATED
    todo &= quality == RBAQualityFlag.OK

    def interpolate_rows(x, y, center):
        """
        The splines through the rows of ``y`` at ``x``, each at ``interp_velocity`` from
        its own ``center``.
        """
        t, c, k = make_interp_spline(x, y, k=spline_degree, axis=-1).tck
        at = center[:, None] + interp_velocity
        inside = (at >= x[0]) & (at <= x[-1])
        # The k + 1 B-splines that are nonzero at each velocity, to weight with the coefficients of its row
        basis = BSpline.design_matrix(np.where(inside, at, x[0]).ravel(), t, k)
        shape = (*at.shape, k + 1)
        terms = basis.data.reshape(shape) * c[basis.indices.reshape(shape), np.arange(len(at))[:, None, None]]
        return np.where(inside, terms.sum(axis=-1), np.nan)

    def asymmetries(profiles, center, measured_peak, points, todo, quality):
        """
        Calculate asymmetries and interpolated profiles for a chunk of rows, updating
        quality in place.
        """
        interpolated = np.full((len(profiles), interp_velocity.size), np.nan)
        # Fit spectra without gaps together on their shared velocity grid.
        complete = todo & points.all(axis=-1)
        order = np.argsort(velocity)
        rows = np.flatnonzero(complete)
        try:
            interpolated[rows] = interpolate_rows(velocity[order], profiles[rows][:, order], center[rows])
        except ValueError:
            quality[rows] = RBAQualityFlag.INTERP_FAILED
        for row in np.flatnonzero(todo & ~complete):
            kept = points[row]
            shifted_velocity = velocity[kept] - center[row]
            order = np.argsort(shifted_velocity)
            x = shifted_velocity[order]
            values = profiles[row][kept][order]
            try:
                interpolated[row] = make_interp_spline(x, values, k=spline_degree)(interp_velocity, extrapolate=False)
            except ValueError:
                quality[row] = RBAQualityFlag.INTERP_FAILED

        finite_interpolated = np.isfinite(interpolated)
        incomplete = ((finite_interpolated * red_weight).sum(axis=-1) < _MIN_WING_COVERAGE * red_weight.sum()) | (
            (finite_interpolated * blue_weight).sum(axis=-1) < _MIN_WING_COVERAGE * blue_weight.sum()
        )
        quality[(quality == RBAQualityFlag.OK) & incomplete] = RBAQualityFlag.INCOMPLETE_WINGS
        usable = quality == RBAQualityFlag.OK
        # A spline through a measured zero can leave a rounding error at the peak.
        interpolated[usable & (measured_peak == 0), peak_bin] = 0
        rows = np.flatnonzero(usable)
        profile = interpolated[rows]
        red_intensity, blue_intensity = (
            np.nansum(profile * weight, axis=-1) / (np.isfinite(profile) * weight).sum(axis=-1)
            for weight in (red_weight, blue_weight)
        )
        # Use the fitted center because the spline maximum can be a spike or an overshoot across a gap.
        peak = profile[:, peak_bin]
        # An absolute tolerance would reject different peaks in different radiance units.
        zero = ~np.isfinite(peak) | (peak == 0)
        quality[rows[zero]] = RBAQualityFlag.PEAK_IS_ZERO
        rows, peak = rows[~zero], peak[~zero]
        numerator = (red_intensity - blue_intensity)[~zero]
        red_blue = np.full(len(profiles), np.nan)
        red_blue[rows] = numerator / peak
        return red_blue, interpolated

    red_blue = np.full(len(profiles), np.nan)
    if return_profiles:
        interpolated = np.full((len(profiles), interp_velocity.size), np.nan)
    for start in range(0, len(profiles), _CHUNK_ROWS):
        chunk = slice(start, start + _CHUNK_ROWS)
        red_blue[chunk], chunk_profiles = asymmetries(
            profiles[chunk], center[chunk], top[chunk], points[chunk], todo[chunk], quality[chunk]
        )
        if return_profiles:
            interpolated[chunk] = chunk_profiles

    red_blue = red_blue.reshape(output_shape)
    quality = quality.reshape(output_shape)

    meta = {
        "rba_rest_wavelength": rest_wavelength.to_value(u.nm),
        "rba_rest_wavelength_unit": "nm",
        "rba_velocity_range": velocity_range_kms,
        "rba_dv": dv,
        "rba_spline_degree": spline_degree,
    }

    template = make_spatial_template(cube, wavelength_axis)
    result_cubes = [
        ("red_blue_asymmetry", make_map_cube(template, red_blue, u.dimensionless_unscaled, mask_invalid=True)),
        ("quality", make_map_cube(template, quality, u.dimensionless_unscaled)),
    ]
    for _, map_cube in result_cubes:
        map_cube.meta.update(meta)

    if return_profiles:
        interpolated_data = np.moveaxis(interpolated.reshape(*output_shape, -1), -1, wavelength_axis)
        result_cubes.append(
            (
                "interpolated_profile",
                _make_profile_cube(
                    cube,
                    data=interpolated_data,
                    velocity_grid=interp_velocity,
                    wavelength_axis=wavelength_axis,
                    meta={**cube.meta, **meta, "rba_profile": "interpolated_peak_centered"},
                ),
            )
        )

    map_axes = tuple(range(len(output_shape)))
    profile_axes = tuple(axis for axis in range(cube.data.ndim) if axis != wavelength_axis)
    return RasterCollection(result_cubes, aligned_axes=(map_axes,) * 2 + (profile_axes,) * (len(result_cubes) - 2))
