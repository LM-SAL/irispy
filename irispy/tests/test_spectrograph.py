import io
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import InverseVariance, StdDevUncertainty, VarianceUncertainty
from astropy.tests.helper import assert_quantity_allclose
from astropy.time import Time
from astropy.wcs import WCS

from irispy.data.test import get_test_filepath
from irispy.io import read_raster
from irispy.sji import SJICube
from irispy.spectrograph import SpectrogramCube
from irispy.tests.helpers import assert_frame_matches, figure_test, make_test_spectrogram_cube
from irispy.utils.constants import SLIT_WIDTH
from irispy.utils.moments import average_window


@pytest.fixture
def cube(raster_sg_files):
    """
    The Si IV 1403 window of three raster scans.
    """
    return read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]


@pytest.mark.parametrize("cube_class", [SpectrogramCube, SJICube])
def test_cube_requires_unit_as_a_keyword(si_iv_scans, cube_class):
    # NDCube takes a third positional argument as the uncertainty
    with pytest.raises(TypeError, match="positional"):
        cube_class(si_iv_scans.data, si_iv_scans.wcs, si_iv_scans.unit)


def test_fits_data_comparison(sns_sg_file):
    raster = read_raster(sns_sg_file)
    with fits.open(sns_sg_file) as hdulist:
        for i in (1, 2, 3):
            expected = np.where(np.isin(hdulist[i].data, [-200, -199]), np.nan, hdulist[i].data)
            np.testing.assert_array_equal(raster[hdulist[0].header[f"TDESC{i}"]].data[0], expected)


def test_time_between_rasters(cube):
    wave, sky, _ = cube.wcs.pixel_to_world(4, 23, 7, 0)
    # The last midpoint is 14:10:48.560. The shutter closes at 52.559 and reopens at 53.960.
    exposed, closed, reopened = Time(["2014-03-29T14:10:51", "2014-03-29T14:10:53", "2014-03-29T14:10:55"])
    for time in (exposed, closed, reopened):
        wavelength, *position = cube.wcs.world_to_pixel(wave, sky, time)
        np.testing.assert_allclose(wavelength, 4)
        assert np.isnan(position).all()

    def point(t):
        return [None, None, t]

    with pytest.raises(ValueError, match="No exposure"):
        cube.crop(point(closed), point(closed + 0.5 * u.s))
    first = cube.crop(point(closed), point(exposed))
    np.testing.assert_array_equal(first.data, cube.data[0, 7])
    assert first.time == cube.time[0, 7]
    second = cube.crop(point(closed), point(reopened), keepdims=True)
    np.testing.assert_array_equal(second.data, cube.data[1:2, :1])
    # The rectangle between successive scans spans both ends of the step axis.
    both = cube.crop(point(exposed), point(reopened))
    np.testing.assert_array_equal(both.data, cube.data[:2])
    np.testing.assert_array_equal(both.mask, cube.mask[:2])


def test_inverse_at_fixed_step(cube):
    series = cube[:, 3]
    world = cube.wcs.pixel_to_world(4, 23, [3, 4, 3.05, 3], [0, 0, 0, 1])
    wave, row, raster = series.wcs.world_to_pixel(*world)
    np.testing.assert_allclose(wave, 4)
    np.testing.assert_allclose(row, [23, np.nan, np.nan, 23])
    np.testing.assert_allclose(raster, [0, np.nan, np.nan, 1])

    # Step 3.05 is inside the slit while the shutter is open, but misses the midpoint.
    wavelength, sky, time = world
    point = [wavelength, sky[2], time[2]]
    np.testing.assert_array_equal(series.crop(point, keepdims=True).data, series.data[:1, 23:24, 4:5])
    np.testing.assert_array_equal(series.crop([None, None, time[2]]).data, series.data[0])
    assert np.isnan(series[:, 23, 4].wcs.world_to_pixel(*point[1:]))


def test_inverse_at_fixed_raster(cube):
    scan = cube[1:][0]
    world = cube.wcs.pixel_to_world(4, 23, 3.05, [0, 1])
    wave, row, step = scan.wcs.world_to_pixel(*world)
    np.testing.assert_allclose(wave, 4)
    np.testing.assert_allclose(row, [np.nan, 23])
    np.testing.assert_allclose(step, [np.nan, 3.05], atol=1e-3)

    # The last step of the previous scan must not expand the cutout to all eight steps.
    start = cube.wcs.pixel_to_world(1, 23, 7, 0)
    end = cube.wcs.pixel_to_world(3, 25, 0, 1)
    np.testing.assert_array_equal(scan.crop(start, end, keepdims=True).data, scan.data[:1, 23:26, 1:4])


def test_fixed_step_inverse_after_wavelength_rebin(cube):
    cube = cube[..., :28]
    world = cube.wcs.pixel_to_world(4.5, 23, [3, 4], 1)
    for series in (cube.rebin((1, 1, 1, 2))[:, 3], cube[:, 3].rebin((1, 1, 2))):
        for view, expected_row in ((series, 23), (series[:, 10:50], 13)):
            wave, row, raster = view.wcs.world_to_pixel(*world)
            np.testing.assert_allclose(wave, 2)
            np.testing.assert_allclose(row, [expected_row, np.nan])
            np.testing.assert_allclose(raster, [1, np.nan])


def test_fixed_scan_inverse_after_slit_rebin(cube):
    cube = cube[:, :, :108]
    world = cube.wcs.pixel_to_world(4, 22.5, [0, 7, 0], [1, 1, 2])
    for scan in (cube[1].rebin((1, 2, 1)), cube.rebin((1, 1, 2, 1))[1]):
        wave, row, step = scan.wcs.world_to_pixel(*world)
        np.testing.assert_allclose(wave, 4)
        np.testing.assert_allclose(row, [11, 11, np.nan])
        np.testing.assert_allclose(step, [0, 7, np.nan], atol=1e-9)


def test_time_crop_at_fixed_step(cube):
    series = cube[1:, 3, 20:30, 2:12]
    lower, upper = series.time[1] - [3, 2] * u.s
    w0, w1 = series.spectral_axis[[1, 4]]
    cutout = series.crop([w0, None, lower], [w1, None, upper])
    expected = cube.data[2, 3, 20:30, 3:7]
    np.testing.assert_array_equal(cutout.data, expected)
    with pytest.raises(ValueError, match="No exposure"):
        series.crop([None, None, cube.time[2, 4]], [None, None, cube.time[2, 5]])


def test_sky_and_time_crop_on_one_axis(cube):
    steps = cube[0, :, 50, 5]
    for series in (steps, cube[:, 3, 50, 5]):
        point = series.wcs.pixel_to_world(1)
        cutout = series.crop(point, keepdims=True)
        np.testing.assert_array_equal(cutout.data, series.data[1:2])
        np.testing.assert_array_equal(cutout.time, series.time[1:2])
    between = steps.wcs.pixel_to_world(2.5)[0]
    with pytest.raises(ValueError, match="No exposure covers"):
        steps.crop([between, steps.time[2]], keepdims=True)


def test_slit_coverage_during_an_exposure(cube):
    start, end = cube.wcs.pixel_to_world(3, 23, 7, 0), cube.wcs.pixel_to_world(6, 26, 7, 0)
    start[-1] += 2 * u.s
    end[-1] += 3 * u.s
    for sub in (cube, cube[0], cube[:, 7], cube[:2, 5:, 20:30, 1:8]):
        np.testing.assert_array_equal(sub.crop(start, end).data, cube.data[0, 7, 23:27, 3:7])
    # The next scan's first exposure sees the other end of the field.
    start[-1] = end[-1] = cube.time[1, 0]
    with pytest.raises(ValueError, match="No exposure"):
        cube.crop(start, end)


@pytest.mark.parametrize(("first", "last", "step"), [(3.49, 4, 4), (3, 3.51, 3)])
def test_sky_crop_does_not_add_a_closed_exposure(cube, first, last, step):
    cube = cube[0]
    # One limit falls in the shutter gap but rounds to the neighboring raster step.
    lower = cube.wcs.pixel_to_world(4, 24, first)
    upper = cube.wcs.pixel_to_world(12, 28, last)
    for a, b in ((lower, upper), (upper, lower)):
        cutout = cube.crop(a, b)
        assert cutout.time.isscalar
        assert cutout.time == cube.time[step]
        with pytest.raises(ValueError, match="Leave out wcs"):
            cube.crop(a, b, wcs=cube[:].wcs)


def test_raster_crop_with_extra_coordinates(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    cube.extra_coords.add("focus", 0, np.arange(8) * u.um)
    np.testing.assert_array_equal(cube.crop([2 * u.um], [4 * u.um], wcs=cube.extra_coords).data, cube.data[2:5])
    with pytest.raises(ValueError, match="Leave out wcs"):
        cube.crop([2 * u.um], [4 * u.um], wcs=cube[:].extra_coords)


def test_wavelength_limit_uses_shutter_interval(cube):
    point = cube.wcs.pixel_to_world(4, 24, 3, 0)
    point[-1] += 1 * u.s
    limit = [cube.spectral_axis[12], None, None]
    # The inverse can interpolate to a step in a gap, but the shutter is closed there.
    gap = cube.wcs.pixel_to_world(4, 24, 3.49, 0)
    for reverse in (False, True):
        corners = (limit, point) if reverse else (point, limit)
        np.testing.assert_array_equal(cube.crop(*corners).data, cube.data[0, 3, 24, 4:13])
        corners = (limit, gap) if reverse else (gap, limit)
        with pytest.raises(ValueError, match="No exposure overlaps"):
            cube.crop(*corners)


def test_wavelength_limit_on_one_exposure(cube):
    exposure = cube[0, 3]
    point = exposure.wcs.pixel_to_world(4, 24)
    limit = [exposure.spectral_axis[12], None]
    for corners in ((point, limit), (limit, point)):
        np.testing.assert_array_equal(exposure.crop(*corners).data, exposure.data[24, 4:13])


def test_time_crop_at_shutter_edges(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Mg II k 2796")["Mg II k 2796"]
    for edge in (cube.time - cube.exposure_time / 2, cube.time + cube.exposure_time / 2):
        for index in np.ndindex(edge.shape):
            assert cube.crop([None, None, Time(edge[index].isot)]).time == cube.time[index]


def test_time_crop_after_binning(cube):
    point = [None, None, cube.time[0, 2]]
    rows = cube[:, :, :10].rebin((1, 1, 2, 1))
    np.testing.assert_array_equal(rows.crop(point).data, rows.data[0, 2])


@pytest.mark.parametrize("name", ["isot", "datetime", "jd", "mjd", "unix"])
def test_rounded_times_find_their_exposures(cube, name):
    times = Time(getattr(cube.time, name), format=name)
    raster, step = np.indices(times.shape)
    wave, sky, _ = cube.wcs.pixel_to_world(4, 23, step, raster)
    np.testing.assert_allclose(cube.wcs.world_to_pixel(wave, sky, times)[2:], [step, raster])
    for k in range(times.shape[1]):
        row, index = cube[:, k, :, 4].wcs.world_to_pixel(sky[:, k], times[:, k])
        np.testing.assert_allclose(row, 23)
        np.testing.assert_array_equal(index, raster[:, k])
    outside = cube.time[:, -1] + 2 * u.ms
    for view in (cube, cube[:, -1]):
        assert np.isnan(view.wcs.world_to_pixel(wave, sky[:, -1], outside)[-1]).all()


def test_raster_crop_single_exposure():
    filename = get_test_filepath("moffat/iris_l2_20130902_182935_4000005156_raster_t000_r00000_moffat_test.fits")
    cube = read_raster(filename, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    lower, upper = (cube.wcs.pixel_to_world(2, row, 0) for row in (2, 4))
    opened = cube.meta["auxiliary times"][0]
    for time in (opened, cube.time[0], opened + cube.exposure_time[0]):
        cut = cube.crop([*lower[:2], time], [*upper[:2], time])
        np.testing.assert_array_equal(cut.data, cube.data[0, 2:5, 2])
    # A single exposure has no neighboring midpoint to constrain the time inverse.
    for offset in (-600, 600):
        points = [[w, sky, t + offset * u.s] for w, sky, t in (lower, upper)]
        with pytest.raises(ValueError, match="No exposure"):
            cube.crop(*points)


def test_raster_crop_single_point_and_spectrum(raster_sg_file):
    cube = read_raster(raster_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    cut = cube.crop(cube.wcs.pixel_to_world(3, 23, 2), keepdims=True)
    np.testing.assert_array_equal(cut.data, cube.data[2:3, 23:24, 3:4])
    spectrum = cube[2, 23]
    for corners in (spectrum.spectral_axis[[3, 6]], [[wave] for wave in spectrum.spectral_axis[[3, 6]]]):
        np.testing.assert_array_equal(spectrum.crop(*corners).data, spectrum.data[3:7])


def test_raster_crop_needs_the_same_coordinates_at_every_corner(raster_sg_file):
    cube = read_raster(raster_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    wave, sky, time = cube.wcs.pixel_to_world(3, 23, 2)
    skies, times = SkyCoord([sky, sky]), Time([time, time])
    skies[1] = times[1] = np.ma.masked
    nowhere = SkyCoord(np.nan * u.arcsec, sky.Ty, frame=sky.frame)
    # Only a complete point lends its position and time to a corner with a wavelength
    for corners, message in (
        (([wave, sky, time], [None, sky, time]), "at every corner"),
        (([wave, sky, time], [wave, None, time]), "at every corner"),
        (([wave, sky, time], [wave, sky, None]), "at every corner"),
        (([None, None, None], [None, None, time]), "at every corner"),
        (([None, None, None], [None, sky, None]), "at every corner"),
        (([wave, None, None], [wave, None, time]), "at every corner"),
        (([wave, None, None], [None, None, None]), "at every corner"),
        (([wave, None, None], [wave * np.nan, None, None]), "must be finite"),
        (([wave, sky, time], [wave * np.inf, sky, time]), "must be finite"),
        (([None, sky, None], [None, nowhere, None]), "must be finite"),
        (([None, skies[1], None],), "not masked"),
        (([None, None, times[1]],), "not masked"),
    ):
        for ordered in (corners, corners[::-1]):
            with pytest.raises(ValueError, match=message):
                cube.crop(*ordered)


def test_crop_by_values_refuses_rasters(raster_sg_file):
    cube = read_raster(raster_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    for part, corner in ((cube, cube.wcs.low_level_wcs.pixel_to_world_values(3, 23, 2)), (cube[2, 23], [133.5])):
        with pytest.raises(TypeError, match="Use crop"):
            part.crop_by_values(corner, units=part.wcs.world_axis_units)


def test_raster_crop_with_more_than_two_corners(raster_sg_file):
    cube = read_raster(raster_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    corners = [[None, cube.wcs.pixel_to_world(3, row, step)[1], None] for row in (23, 26) for step in (2, 3)]
    np.testing.assert_array_equal(cube.crop(*corners).data, cube.data[2:4, 23:27])


def test_raster_crop_converts_units_and_frames(raster_sg_file):
    cube = read_raster(raster_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    corners = [cube.wcs.pixel_to_world(3, 23, 2), cube.wcs.pixel_to_world(6, 26, 3)]
    converted = [[wave.to(u.AA), sky.heliographic_stonyhurst, time.tai] for wave, sky, time in corners]
    np.testing.assert_array_equal(cube.crop(*converted).data, cube.data[2:4, 23:27, 3:7])
    np.testing.assert_array_equal(
        cube.crop([None, None, cube.time[2:3]], [None, None, cube.time[4:5]]).data, cube.data[2:5]
    )


def test_raster_crop_independent_sky_and_time_bounds(raster_sg_file):
    cube = read_raster(raster_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    start = cube.wcs.pixel_to_world(3, 23, 2)
    end = cube.wcs.pixel_to_world(6, 26, 3)
    end[-1] = cube.time[5]  # The upper sky corner misses the slit at the end of the interval.
    assert np.isnan(cube.wcs.world_to_pixel(*end)[1])
    expected = cube[2:6, 23:27, 3:7]
    for cutout in (cube.crop(start, end), cube[1:7, 20:30, 2:].crop(end, start)):
        np.testing.assert_array_equal(cutout.data, expected.data)
        np.testing.assert_array_equal(cutout.mask, expected.mask)
        assert (cutout.time == expected.time).all()
    with pytest.raises(ValueError, match="No exposure"):
        cube[4:].crop(start, end)


def test_crop_slit_with_sky_coordinates(cube):
    slit = cube[1, 3, :, 5]
    lower = cube.wcs.pixel_to_world(5, 23, 2.45, 1)[1]
    upper = cube.wcs.pixel_to_world(5, 26, 3.55, 1)[1]
    # Both corners miss the slit, but the box crosses it.
    for corners in ((lower, upper), ([lower], [upper]), (upper, [lower])):
        np.testing.assert_array_equal(slit.crop(*corners).data, slit.data[23:27])


def test_crop_from_a_time_to_the_end(cube):
    for (low, high), wavelengths in (((None, None), slice(None)), (cube.spectral_axis[[3, 6]], slice(3, 7))):
        cut = cube.crop([low, None, cube.time[1, 2]], [high, None, cube.time.max()])
        np.testing.assert_array_equal(cut.data, cube.data[1:, ..., wavelengths])


def test_raster_crop_between_slits(raster_sg_files):
    stack = read_raster(raster_sg_files, spectral_windows="C II 1336")["C II 1336"]
    cube = stack[0]
    start = [None, *cube.wcs.pixel_to_world(0, 23, 2.45)[1:]]
    end = [None, *cube.wcs.pixel_to_world(0, 26, 2.55)[1:]]
    with pytest.raises(ValueError, match="No exposure"):
        cube.crop(start, end)
    end = [None, *cube.wcs.pixel_to_world(0, 26, 3.55)[1:]]
    sky = ([None, start[1], None], [None, end[1], None])
    np.testing.assert_array_equal(cube.crop(*sky).data, cube.data[3, 23:27])
    binned = cube[1:7, 20:32, 1:].rebin((1, 1, 2))
    np.testing.assert_array_equal(binned.crop(*sky).data, binned.data[2, 3:7])
    with pytest.raises(ValueError, match="before rebinning"):
        binned.rebin((1, 2, 1)).crop(*sky)
    cutout = cube.crop(start, end)
    # Both endpoints fall between exposures. Only step 3 overlaps the interval.
    assert cutout.time == cube.time[3]
    np.testing.assert_array_equal(cutout.data, cube.data[3, 23:27])
    np.testing.assert_array_equal(cutout.mask, cube.mask[3, 23:27])
    np.testing.assert_array_equal(stack.crop(start, end).data, cutout.data)


def test_raster_crop_includes_both_rows_at_a_boundary(raster_sg_file):
    cube = read_raster(raster_sg_file, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    start = [None, *cube.wcs.pixel_to_world(0, 23.5, 2)[1:]]
    end = [None, *cube.wcs.pixel_to_world(0, 26.5, 2)[1:]]
    np.testing.assert_array_equal(cube.crop(start, end).data, cube.data[2, 23:28])


def test_raster_crop_before_first_exposure_with_gap_at_end():
    filename = get_test_filepath("data_gap/iris_l2_20150622_212524_3620104038_raster_t000_r00049_test.fits")
    cube = read_raster(filename, spectral_windows="C II 1336")["C II 1336"][0]
    edge = cube.wcs.pixel_to_world(3, 6, -0.5)[1]
    before = cube.time[0] - (cube.time[1] - cube.time[0])
    _, sky, time = cube.wcs.pixel_to_world(3, 9, 3)
    # The slit is rolled by -45°, so the box extends beyond the rows of its two corners.
    cropped = cube.crop([None, edge, before], [None, sky, time])
    np.testing.assert_array_equal(cropped.data, cube.data[:4, 2:13])
    assert np.isnan(cube.wcs.low_level_wcs.pixel_to_world_values(3, 6, -1)[1:]).all()


def test_raster_crop_keeps_the_rows_of_its_corners_on_a_rolled_slit():
    filename = get_test_filepath("unparsable_card/iris_l2_20140917_050324_3860356063_raster_t000_r00000_test.fits")
    cube = read_raster(filename, spectral_windows="C II 1336")["C II 1336"][0]
    # At a roll of 70°, only rows 5 and 6 overlap the box. The first eight wavelength pixels are masked.
    corners = cube.wcs.pixel_to_world(20, 3, 0.4), cube.wcs.pixel_to_world(24, 6, 1)
    expected = cube.data[1, 3:7, 20:25]
    np.testing.assert_array_equal(cube.crop(*corners).data, expected)
    # The first corner still sets a row when the other is off the slit.
    corners[1][-1] += 1 * u.s
    for lower, upper in (corners, corners[::-1]):
        np.testing.assert_array_equal(cube.crop(lower, upper).data, expected)


def test_raster_crop_missing_pointing_at_both_times():
    filename = get_test_filepath("data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r00067_test.fits")
    windows = read_raster(filename, spectral_windows=["C II 1336", "Mg II k 2796"])
    fuv, nuv = windows["C II 1336"][0], windows["Mg II k 2796"][0]
    # Only the FUV detector exposed at step 2, the one step with pointing.
    lower = fuv.wcs.pixel_to_world(0, 23, 2)[1]
    upper = fuv.wcs.pixel_to_world(0, 26, 2)[1]
    cutout = fuv.crop([None, lower, fuv.time[1]], [None, upper, fuv.time[4]])
    np.testing.assert_array_equal(cutout.data, fuv.data[2, 23:27])
    with pytest.raises(ValueError, match="No exposure"):
        nuv.crop([None, lower, nuv.time[1]], [None, upper, nuv.time[4]])


def test_time_is_the_time_coordinate(sns_sg_file):
    for (cube,) in read_raster(sns_sg_file).values():
        for piece in (cube, cube[:, 5], cube[1:3, 4:9, 2:20], cube[0:1]):
            time, expected = piece.time, piece.axis_world_coords("time")[0]
            assert (time.shape, time.scale, time.format) == (expected.shape, expected.scale, expected.format)
            # The same instants; the WCS splits them into jd1 and jd2 differently, so == can be off by a rounding
            assert_quantity_allclose((time - expected).to(u.s), 0 * u.s, atol=1 * u.ns)
        exposure, expected = cube[-1].time, cube.time[-1]
        assert (exposure.shape, exposure.scale, exposure.format) == ((), expected.scale, expected.format)
        assert exposure == expected


def test_raster_time_uses_exposure_midpoints(cube):
    scan = cube[1]
    midpoints = scan.time
    starts = scan.meta["auxiliary times"]
    expected = starts + scan.exposure_time / 2
    assert_quantity_allclose((midpoints - expected).to(u.s), 0 * u.s, atol=1 * u.ns)
    scan.extra_coords.add("time", 0, starts, physical_types="time")
    np.testing.assert_array_equal(scan.time, midpoints)
    assert scan[3].time == midpoints[3]
    extra = scan.axis_world_coords("time", wcs=scan.extra_coords)[0]
    assert_quantity_allclose((extra - starts).to(u.s), 0 * u.s, atol=1 * u.ns)
    np.testing.assert_array_equal(scan.crop([None, None, midpoints[3]]).data, scan.data[3])

    # A single scan still has one midpoint per step.
    cube.extra_coords.add("time", 0, cube.meta["auxiliary times"][:, 0], physical_types="time")
    np.testing.assert_array_equal(cube[1].time, midpoints)
    assert cube[1, 3].time == midpoints[3]


@pytest.mark.parametrize("item", [np.s_[:], np.s_[1], np.s_[:, 1], np.s_[1, 1], np.s_[..., 5]])
def test_apply_exposure_time_correction_raster(si_iv_scans, item):
    exposure_time = np.broadcast_to(si_iv_scans.exposure_time.to_value(u.s)[..., None, None], si_iv_scans.shape)[item]
    cube = si_iv_scans[item]
    corrected = cube.apply_exposure_time_correction()
    assert corrected.unit == cube.unit / u.s
    np.testing.assert_allclose(corrected.data, cube.data / exposure_time)


@pytest.mark.parametrize("uncertainty_type", [StdDevUncertainty, VarianceUncertainty, InverseVariance])
def test_apply_exposure_time_correction_uncertainty(si_iv_scans, uncertainty_type):
    cube = si_iv_scans[0]
    expected = cube.uncertainty.array
    cube.uncertainty = cube.uncertainty.represent_as(uncertainty_type)

    corrected = cube.apply_exposure_time_correction()
    exposure_time = cube.exposure_time.to_value(u.s)[:, None, None]
    np.testing.assert_allclose(corrected.uncertainty.array, expected / exposure_time, rtol=1e-6)

    corrected.uncertainty = corrected.uncertainty.represent_as(uncertainty_type)
    undone = corrected.apply_exposure_time_correction(undo=True)
    np.testing.assert_allclose(undone.uncertainty.array, expected, rtol=1e-6)


def test_apply_exposure_time_correction_undo(si_iv_scans):
    corrected = si_iv_scans.apply_exposure_time_correction()
    with pytest.raises(ValueError, match="already includes a time"):
        corrected.apply_exposure_time_correction()

    undone = corrected.apply_exposure_time_correction(undo=True)
    assert undone.unit == si_iv_scans.unit
    np.testing.assert_allclose(undone.data, si_iv_scans.data, rtol=1e-6)
    with pytest.raises(ValueError, match="no correction to undo"):
        undone.apply_exposure_time_correction(undo=True)


def test_time_uses_wcs_before_extra_coords(si_iv_scans):
    cube = si_iv_scans[0, 1]
    midpoint = cube.time
    cube.extra_coords.add("time", 0, midpoint + np.arange(cube.shape[0]) * u.s, physical_types="time")
    assert cube.time == midpoint


def test_time_from_extra_coordinates_after_slicing():
    cube = make_test_spectrogram_cube(np.ones((3, 4, 2)), [1402.77, 1402.80] * u.AA)
    times = Time("2026-10-07") + np.arange(3) * 0.37 * u.s
    cube.extra_coords.add("time", 0, times, physical_types="time")
    assert_quantity_allclose((cube.time - times).to(u.s), 0 * u.s, atol=1 * u.ns)
    assert cube[1].time == times[1]


def test_spectrogram_cube_negative_indices(sns_sg_file):
    cube = read_raster(sns_sg_file)["C II 1336"][0]
    assert cube[1:5][-1].time == cube.time[4]
    np.testing.assert_array_equal(cube[1:5][-1].data, cube.data[4])
    with pytest.raises(IndexError, match="with a step is not supported"):
        cube[::2]


def test_raster_pixel_scales(sns_sg_file):
    window = read_raster(sns_sg_file, spectral_windows="C II 1336")["C II 1336"]
    header = fits.getheader(sns_sg_file, 1)
    assert window.wavelength_axis == 3
    assert window[0].wavelength_axis == 2
    assert_quantity_allclose(window.spectral_dispersion, header["CDELT1"] * u.AA)
    by_hand = SpectrogramCube(window.data, window.wcs, unit=window.unit)
    assert_quantity_allclose(by_hand[0, :2].spectral_dispersion, header["CDELT1"] * u.AA)
    with pytest.raises(ValueError, match=r"Pass meta=cube\.meta"):
        _ = by_hand.solid_angle
    assert_quantity_allclose(window.solid_angle, header["CDELT2"] * u.arcsec * SLIT_WIDTH)


def test_raster_crop_without_metadata(sns_sg_file):
    cube = read_raster(sns_sg_file, spectral_windows="C II 1336")["C II 1336"]
    by_hand = SpectrogramCube(cube.data, cube.wcs, unit=cube.unit)
    wave, sky, time = cube.wcs.pixel_to_world(5, 40, 2, 0)
    for point in ([wave, sky, time], [None, sky, None], [None, None, time]):
        with pytest.raises(ValueError, match=r"Pass meta=cube\.meta"):
            by_hand.crop(point)
    assert by_hand.crop([wave, None, None]).shape == cube.crop([wave, None, None]).shape


def test_length_one_step_axis(sns_sg_file):
    # The combined WCS of a length-1 step axis raises in ndcube
    cube = read_raster(sns_sg_file)["C II 1336"][0][0:1]
    assert cube.wavelength_axis == 2
    assert "('em.wl',)" in str(cube)


def test_spectral_properties_require_wavelength_axis(sns_sg_file):
    cube = read_raster(sns_sg_file, spectral_windows="Si IV 1403")["Si IV 1403"]
    step = cube.spectral_axis[1] - cube.spectral_axis[0]
    assert_quantity_allclose(cube[..., 3:4].spectral_dispersion, step)
    for image in (cube[..., 3], average_window(cube, [1402, 1404] * u.AA)):
        for name in ("wavelength_axis", "spectral_dispersion"):
            with pytest.raises(ValueError, match="wavelength axis"):
                getattr(image, name)


@pytest.mark.parametrize("supply_axes", [False, True])
def test_plot_across_scans(raster_sg_files, supply_axes):
    cube = read_raster(raster_sg_files, spectral_windows="C II 1336")["C II 1336"]
    for view in (cube[:, 3, 50, 5], cube[:, 3, 50, 1:]):
        ax = view.plot(axes=plt.subplot(projection=view.wcs) if supply_axes else None)
        svg = io.StringIO()
        with mpl.rc_context({"svg.fonttype": "none"}):
            ax.figure.savefig(svg, format="svg")
        labels = re.findall(r">([^<]+)</text>", svg.getvalue())
        assert {"Scan number", "0", "1", "2"} <= set(labels)
        plt.close(ax.figure)
    wave, scan = ax.wcs.pixel_to_world_values(2, 1)
    assert wave == pytest.approx(cube.spectral_axis[3].to_value(u.nm))
    assert scan == 1


def test_scan_axis_in_animation(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="C II 1336")["C II 1336"]
    animator = cube[:, :, 20:30].plot(fig=plt.figure(), plot_axes=["y", ..., "x"], axes_units=[None, None, None, u.AA])
    animator.sliders[0]._slider.set_val(1)
    assert_frame_matches(animator.im.get_array(), cube[:, 1, 20])
    assert animator.axes.get_ylabel() == "Scan number"
    # Moving the slider keeps the requested unit.
    assert animator.axes.coords["wavelength"].get_format_unit() == u.AA
    plt.close("all")


def test_exposure_plot_labels_latitude_on_the_left(raster_sg_files):
    ax = read_raster(raster_sg_files[0], spectral_windows="C II 1336")["C II 1336"][0, 0].plot()
    assert "l" in ax.coords["latitude"].get_ticklabel_position()
    plt.close(ax.figure)


def test_spectrogram_cube_plot_defaults(sns_sg_file):
    cube = read_raster(sns_sg_file)["Si IV 1403"][0][0]
    # The IRIS FUV color table, as sunpy registers it, for an FUV window
    assert cube.meta.detector_band == "FUV"
    assert cube.plotter._default_cmap_name() == "irissjiFUV"
    ax = cube.plot()
    assert ax.images[0].get_cmap().name == "irissjiFUV"
    plt.close(ax.figure)


@pytest.mark.parametrize(
    ("kwargs", "labels"),
    [({}, ["2832", "2833", "2834"]), ({"aspect": "auto"}, ["2832", "2832.5", "2833", "2833.5", "2834"])],
)
def test_spectrogram_plot_labels_narrow_window(sns_sg_file, kwargs, labels):
    # The 2832 window is 2.3 Å wide, and only 92 pixels wide in a plot with the default aspect
    ax = read_raster(sns_sg_file)["2832"][0][0].plot(**kwargs)
    svg = io.StringIO()
    with mpl.rc_context({"svg.fonttype": "none"}):
        ax.figure.savefig(svg, format="svg")
    plt.close(ax.figure)
    assert re.findall(r">(283\d[.\d]*)</text>", svg.getvalue()) == labels


@pytest.mark.parametrize(
    ("file_fixture", "plot_axes", "expected"),
    [
        # The 2" steps of this raster are 12 times its 0.17" slit pixels: CDELT2 / CDELT3 is 0.0834
        ("bursts_si_iv_file", ["x", "y"], 0.0834),
        ("bursts_si_iv_file", None, 1 / 0.0834),
        # The steps of a sit-and-stare are times, so its maps keep square pixels
        ("sns_sg_file", None, 1),
    ],
)
def test_raster_map_is_drawn_with_its_true_proportions(request, file_fixture, plot_axes, expected):
    raster = read_raster(request.getfixturevalue(file_fixture), spectral_windows="Si IV 1403")
    raster_map = raster["Si IV 1403"][0][:, :, 10]
    assert raster_map.plot(plot_axes=plot_axes).get_aspect() == pytest.approx(expected, rel=0.01)
    plt.close("all")


@pytest.mark.parametrize("plot_axes", [None, ["x", "y"]])
def test_raster_map_with_missing_middle_step_keeps_its_scale(plot_axes):
    filename = get_test_filepath("data_gap/iris_l2_20150622_212524_3620104038_raster_t000_r00049_test.fits")
    raster_map = read_raster(filename)["C II 1336"][0, :, :, 4]
    # Steps 7 to 15 have no pointing. Including them should not stretch the seven measured steps.
    measured = raster_map[:7].plot(plot_axes=plot_axes).get_aspect()
    assert measured != 1  # Square pixels would mean the measured steps also fell back.
    assert raster_map.plot(plot_axes=plot_axes).get_aspect() == pytest.approx(measured)
    # One step or none with pointing is too few to measure the step spacing from.
    for first in (6, 7):
        assert raster_map[first:].plot(plot_axes=plot_axes).get_aspect() == 1
    plt.close("all")


@figure_test
def test_spectrogram_figure(sns_sg_file):
    # One exposure of the Si IV 1403 window: slit position against wavelength
    read_raster(sns_sg_file)["Si IV 1403"][0][0].plot()


def test_plot_masked_slit_row_with_percentile_limits(cube):
    view = cube[0, :2, :1]
    assert view.mask[0].all()
    clip = (1, 99.5) * u.percent
    assert view[0].plot(clip_interval=clip).images[0].get_array().mask.all()
    assert view.plot(fig=plt.figure(), clip_interval=clip).im.get_array().mask.all()
    plt.close("all")


def test_plot_wavelength_label_follows_the_unit(si_iv_scans):
    spectrum = si_iv_scans[0, 0, 0]
    ax = spectrum.plot()
    assert ax.coords[0].get_axislabel() == "Wavelength [Å]"
    spectrum.plot(axes=ax, axes_units=[u.nm])
    assert ax.coords[0].get_axislabel() == "Wavelength [nm]"
    assert ax.coords[0].get_format_unit() == u.nm
    plt.close("all")


def test_line_slider_can_return_from_a_masked_spectrum(cube):
    spectra = cube[0, 0, :2]
    animator = spectra.plot(fig=plt.figure(), plot_axes=[None, "x"])
    for row in (1, 0, 1):
        animator.sliders[0]._slider.set_val(row)
        assert_frame_matches(animator.im.get_ydata(), spectra[row])
        assert animator.axes.coords[0].get_format_unit() == u.AA
    plt.close("all")


def test_sit_and_stare_map_shows_time(sns_sg_file):
    ax = read_raster(sns_sg_file, spectral_windows="Si IV 1403")["Si IV 1403"][0, :, :, 5].plot()
    ax.figure.canvas.draw()
    assert ax.coords["time"].get_ticklabel_visible()
    assert ax.coords["time"].get_ticklabel_position()
    plt.close("all")


def test_raster_plot_handles_ndcube_high_level_wcs(cube):
    # One step forces the plotter to slice the WCS supplied by ndcube.
    animator = cube[:, :1].explode_along_axis(0).plot(fig=plt.figure())
    animator.sliders[0]._slider.set_val(1)
    assert_frame_matches(animator.im.get_array(), cube[1, 0])
    shown, expected = (wcs.pixel_to_world_values(3, 54) for wcs in (animator.axes.wcs, cube[1, 0].wcs.low_level_wcs))
    np.testing.assert_allclose(shown, expected)
    plt.close("all")


def test_raster_plot_skips_fixed_sliders(cube):
    for view, options, labels in (
        (cube[:1], {"clip_interval": (1, 99.5) * u.percent}, ["Raster step"]),
        (cube[:, 3:4], {"slider_labels": ["Visit", "Step"]}, ["Visit"]),
        (cube[:1, 3:4], {"axes_units": [u.s, u.arcsec, u.arcsec, u.nm]}, []),
    ):
        fig = plt.figure()
        animator = view.plot(fig=fig, **options)
        assert animator.slider_labels == labels
        assert_frame_matches(animator.im.get_array(), view[0, 0])
        # irispy only forwards keys to mpl-animators if a slider remains.
        event = mpl.backend_bases.KeyEvent("key_press_event", fig.canvas, key="right")
        fig.canvas.callbacks.process(event.name, event)
        if labels:
            fig.canvas.draw()
            slider = animator.sliders[0]
            assert slider.get_window_extent().width > slider.texts[0].get_window_extent().width
            movie = animator.get_animation()
            assert len(list(movie.new_frame_seq())) == np.squeeze(view.data).shape[0]
            fig.canvas.draw()
            assert_frame_matches(animator.im.get_array(), view[0, 1] if view.shape[0] == 1 else view[1, 0])
        else:
            with pytest.raises(ValueError, match="one frame"):
                animator.get_animation()
        plt.close(fig)


@pytest.mark.parametrize(
    ("plot_axes", "axis", "label"),
    [(None, 1, "Raster step"), ([None, "y", None, "x"], 2, "Slit row")],
)
def test_spectrogram_cube_plot_uses_iris_slider_labels(cube, plot_axes, axis, label):
    fig = plt.figure()
    animator = cube.plot(fig=fig, plot_axes=plot_axes)
    assert animator.slider_axes == [0, axis]
    assert animator.slider_labels == ["Scan number", label]
    plt.close(fig)


def test_spectrogram_cube_from_data_and_wcs():
    # For example, a map of fitted line parameters with the WCS of the cube they came from.
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["HPLT-TAN", "HPLN-TAN"]
    cube = SpectrogramCube(np.ones((4, 5)) * u.km / u.s, wcs)
    assert cube.unit == u.km / u.s
    assert cube.uncertainty is None
    assert str(cube)
