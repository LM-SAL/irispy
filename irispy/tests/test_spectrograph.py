import io
import re
import copy

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

import astropy.units as u
from astropy.io import fits
from astropy.tests.helper import assert_quantity_allclose
from astropy.time import Time
from astropy.wcs import WCS

from ndcube import NDCubeSequence

from irispy.data.test import get_test_filepath
from irispy.io.spectrograph import read_spectrograph_lvl2
from irispy.io.utils import read_files
from irispy.spectrograph import SpectrogramCube, SpectrogramCubeSequence
from irispy.tests.helpers import figure_test, make_test_spectrogram_cube
from irispy.utils.constants import SLIT_WIDTH
from irispy.utils.moments import average_window
from irispy.utils.spectrograph import mask_raster_region
from irispy.visualization import _registered_colormap


def test_fits_data_comparison(sns_sg_file):
    """
    Make sure the data is the same in pyfits and irispy.
    """
    iris_l2_test_raster = read_spectrograph_lvl2(sns_sg_file)
    with fits.open(sns_sg_file) as hdulist:
        spectral_window1 = hdulist[0].header["TDESC1"]
        spectral_window2 = hdulist[0].header["TDESC2"]
        spectral_window3 = hdulist[0].header["TDESC3"]
        data1 = copy.deepcopy(hdulist[1].data)
        data2 = copy.deepcopy(hdulist[2].data)
        data3 = copy.deepcopy(hdulist[3].data)
        np.testing.assert_array_almost_equal(iris_l2_test_raster[spectral_window1].data[0], data1)
        np.testing.assert_array_almost_equal(iris_l2_test_raster[spectral_window2].data[0], data2)
        np.testing.assert_array_almost_equal(iris_l2_test_raster[spectral_window3].data[0], data3)


def test_spectrogram_cube_slice_preserves_coordinates(sns_sg_file):
    raster = read_spectrograph_lvl2(sns_sg_file)
    cube = raster["C II 1336"][0]

    assert cube[0].time == cube.time[0]
    assert (cube[:1].time == cube.time[:1]).all()


def test_time_between_rasters(raster_sg_files):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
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


def test_inverse_at_fixed_step(raster_sg_files):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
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


def test_inverse_at_fixed_raster(raster_sg_files):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    scan = cube[1:][0]
    world = cube.wcs.pixel_to_world(4, 23, 3.05, [0, 1])
    wave, row, step = scan.wcs.world_to_pixel(*world)
    np.testing.assert_allclose(wave, 4)
    np.testing.assert_allclose(row, [np.nan, 23])
    np.testing.assert_allclose(step, [np.nan, 3.05])

    # The last step of the previous scan must not expand the cutout to all eight steps.
    start = cube.wcs.pixel_to_world(1, 23, 7, 0)
    end = cube.wcs.pixel_to_world(3, 25, 0, 1)
    np.testing.assert_array_equal(scan.crop(start, end, keepdims=True).data, scan.data[:1, 23:26, 1:4])


def test_fixed_step_inverse_after_wavelength_rebin(raster_sg_files):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"][..., :28]
    world = cube.wcs.pixel_to_world(4.5, 23, [3, 4], 1)
    for series in (cube.rebin((1, 1, 1, 2))[:, 3], cube[:, 3].rebin((1, 1, 2))):
        for view, expected_row in ((series, 23), (series[:, 10:50], 13)):
            wave, row, raster = view.wcs.world_to_pixel(*world)
            np.testing.assert_allclose(wave, 2)
            np.testing.assert_allclose(row, [expected_row, np.nan])
            np.testing.assert_allclose(raster, [1, np.nan])


@pytest.mark.parametrize("size", [2, 8])
def test_fixed_scan_inverse_after_step_rebin(raster_sg_files, size):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    world = cube.wcs.pixel_to_world(4, 23, [0, 7, 0], [1, 1, 2])
    for scan in (cube[1].rebin((size, 1, 1)), cube.rebin((1, size, 1, 1))[1]):
        wave, row, step = scan.wcs.world_to_pixel(*world)
        np.testing.assert_allclose(wave, 4)
        np.testing.assert_allclose(row, [23, 23, np.nan])
        np.testing.assert_allclose(step, np.array([0.5, 7.5, np.nan]) / size - 0.5)


def test_time_crop_at_fixed_step(raster_sg_files):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    series = cube[1:, 3, 20:30, 2:12]
    lower, upper = series.time[1] - [3, 2] * u.s
    w0, w1 = series.spectral_axis[[1, 4]]
    cutout = series.crop([w0, None, lower], [w1, None, upper])
    expected = cube.data[2, 3, 20:30, 3:7]
    np.testing.assert_array_equal(cutout.data, expected)
    epoch = cube[0].meta.date_reference
    values = [[w.to(u.AA), None, None, (t - epoch).to(u.min)] for w, t in ((w1, upper), (w0, lower))]
    np.testing.assert_array_equal(series.crop_by_values(*values).data, expected)
    with pytest.raises(ValueError, match="No exposure"):
        series.crop([None, None, cube.time[2, 4]], [None, None, cube.time[2, 5]])


def test_sky_and_time_crop_on_one_axis(raster_sg_files):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    steps = cube[0, :, 50, 5]
    for series in (steps, cube[:, 3, 50, 5]):
        point = series.wcs.pixel_to_world(1)
        values = series.wcs.low_level_wcs.pixel_to_world_values(1)
        for cutout in (
            series.crop(point, keepdims=True),
            series.crop_by_values(values, units=series.wcs.world_axis_units, keepdims=True),
        ):
            np.testing.assert_array_equal(cutout.data, series.data[1:2])
            np.testing.assert_array_equal(cutout.time, series.time[1:2])
    between = steps.wcs.pixel_to_world(2.5)[0]
    with pytest.raises(ValueError, match="No exposure covers"):
        steps.crop([between, steps.time[2]], keepdims=True)


def test_slit_coverage_during_an_exposure(raster_sg_files):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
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
def test_sky_crop_does_not_add_a_closed_exposure(raster_sg_files, first, last, step):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    # One limit falls in the shutter gap but rounds to the neighboring raster step.
    lower = cube.wcs.pixel_to_world(4, 24, first)
    upper = cube.wcs.pixel_to_world(12, 28, last)
    for a, b in ((lower, upper), (upper, lower)):
        cutout = cube.crop(a, b)
        assert cutout.time.isscalar
        assert cutout.time == cube.time[step]


def test_time_crop_at_fuv_shutter_edges(raster_sg_files):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    opened = cube.meta["auxiliary times"]
    for edge in (opened, opened + cube.exposure_time):
        for index in np.ndindex(edge.shape):
            assert cube.crop([None, None, edge[index]]).time == cube.time[index]


@pytest.mark.parametrize("by_values", [False, True])
def test_wavelength_limit_uses_shutter_interval(raster_sg_files, by_values):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    if by_values:
        world = cube.wcs.low_level_wcs.pixel_to_world_values
        crop = cube.crop_by_values
        kwargs = {"units": cube.wcs.world_axis_units}
        second = 1
    else:
        world = cube.wcs.pixel_to_world
        crop = cube.crop
        kwargs = {}
        second = 1 * u.s
    point = list(world(4, 24, 3, 0))
    point[-1] += second
    limit = [world(12, 24, 3, 0)[0]] + [None] * (len(point) - 1)
    # The inverse can interpolate to a step in a gap, but the shutter is closed there.
    gap = world(4, 24, 3.49, 0)
    if by_values:
        with pytest.raises(ValueError, match="finite time"):
            crop([*point[:-1], np.nan], limit, **kwargs)
    for reverse in (False, True):
        corners = (limit, point) if reverse else (point, limit)
        np.testing.assert_array_equal(crop(*corners, **kwargs).data, cube.data[0, 3, 24, 4:13])
        corners = (limit, gap) if reverse else (gap, limit)
        with pytest.raises(ValueError, match="No exposure overlaps"):
            crop(*corners, **kwargs)


@pytest.mark.parametrize("by_values", [False, True])
def test_wavelength_limit_on_one_exposure(raster_sg_files, by_values):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    exposure = cube[0, 3]
    if by_values:
        world = exposure.wcs.low_level_wcs.pixel_to_world_values
        crop = exposure.crop_by_values
        kwargs = {"units": exposure.wcs.world_axis_units}
    else:
        world = exposure.wcs.pixel_to_world
        crop = exposure.crop
        kwargs = {}
    point = world(4, 24)
    limit = [world(12, 24)[0]] + [None] * (len(point) - 1)
    for corners in ((point, limit), (limit, point)):
        np.testing.assert_array_equal(crop(*corners, **kwargs).data, exposure.data[24, 4:13])


def test_time_crop_at_shutter_edges(raster_sg_files):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Mg II k 2796")["Mg II k 2796"]
    for edge in (cube.time - cube.exposure_time / 2, cube.time + cube.exposure_time / 2):
        for index in np.ndindex(edge.shape):
            cutout = cube.crop([None, None, edge[index]])
            assert cutout.time == cube.time[index]


def test_time_crop_after_binning(raster_sg_files):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    point = [None, None, cube.time[0, 2]]
    with pytest.raises(ValueError, match="Crop by time before binning raster steps"):
        cube.rebin((1, 2, 1, 1)).crop(point)
    rows = cube[:, :, :10].rebin((1, 1, 2, 1))
    np.testing.assert_array_equal(rows.crop(point).data, rows.data[0, 2])


def _delayed_raster(raster_sg_files, hours):
    # Move the second FUV scan later in the observation, in memory only.
    with fits.open(raster_sg_files[1], memmap=False) as later:
        aux = later[-2]
        aux.data[:, aux.header["TIME"]] += hours * 3600
        return read_spectrograph_lvl2([raster_sg_files[0], later], spectral_windows="Si IV 1403")["Si IV 1403"]


@pytest.mark.parametrize("hours", [11, 13])
def test_midpoints_after_long_delay(raster_sg_files, hours):
    cube = _delayed_raster(raster_sg_files, hours)
    detector = cube.meta["auxiliary times"] + cube.exposure_time / 2
    steps = np.arange(cube.shape[1])
    wave, sky, time = cube.wcs.pixel_to_world(4, 23, steps, 1)
    for midpoints in (detector[1], time):
        _, row, step, raster = cube.wcs.world_to_pixel(wave, sky, midpoints)
        np.testing.assert_allclose(row, 23)
        np.testing.assert_array_equal(step, steps)
        np.testing.assert_array_equal(raster, 1)
        np.testing.assert_array_equal(cube[1].wcs.world_to_pixel(wave, sky, midpoints)[-1], steps)
        for k in steps:
            np.testing.assert_allclose(cube[:, k].wcs.world_to_pixel(wave, sky[k], midpoints[k]), [4, 23, 1])

    # Neither side of the two exact encodings is another midpoint.
    epoch = cube[0].meta.date_reference
    seconds = ((detector[1, 0] - epoch).sec, (time[0] - epoch).sec)
    outside = [np.nextafter(min(seconds), -np.inf), np.nextafter(max(seconds), np.inf)]
    low = cube[:, 0].wcs.low_level_wcs
    point = low.pixel_to_world_values(4, 23, 1)
    wave, row, raster = low.world_to_pixel_values(*point[:-1], outside)
    np.testing.assert_allclose(wave, 4)
    assert np.isnan([row, raster]).all()


def test_shutter_edge_after_half_a_day(raster_sg_files):
    # Beyond 12 hours Astropy splits the elapsed time into a day and a fraction.
    cube = _delayed_raster(raster_sg_files, 13)
    # The sky box alone covers several exposures in both scans.
    lower, upper = cube.wcs.pixel_to_world(4, [22, 24], [2, 4], 1)[1]
    opened = cube.time[1, 3] - cube.exposure_time[1, 3] / 2
    assert cube.crop([None, None, opened]).time == cube.time[1, 3]
    region = mask_raster_region(cube, lower, upper, time_range=(opened, opened))
    assert not region.mask[1, 3, 23, 4]
    np.testing.assert_array_equal(np.argwhere(~region.mask.all(axis=(-2, -1))), [[1, 3]])


def test_raster_crop_single_exposure():
    filename = get_test_filepath("moffat/iris_l2_20130902_182935_4000005156_raster_t000_r00000_moffat_test.fits")
    cube = read_spectrograph_lvl2(filename, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    lower, upper = (cube.wcs.pixel_to_world(2, row, 0) for row in (2, 4))
    opened = cube.meta["auxiliary times"][0]
    for time in (opened, cube.time[0], opened + cube.exposure_time[0]):
        cut = cube.crop([*lower[:2], time], [*upper[:2], time])
        np.testing.assert_array_equal(cut.data, cube.data[0, 2:5, 2])
    # A single exposure has no neighboring midpoint to constrain the time inverse.
    values = [cube.wcs.low_level_wcs.pixel_to_world_values(2, row, 0) for row in (2, 4)]
    for offset in (-600, 600):
        points = [[w, sky, t + offset * u.s] for w, sky, t in (lower, upper)]
        with pytest.raises(ValueError, match="No exposure"):
            cube.crop(*points)
        shifted = [[w, x, y, t + offset] for w, x, y, t in values]
        with pytest.raises(ValueError, match="No exposure"):
            cube.crop_by_values(*shifted, units=cube.wcs.world_axis_units)


def test_raster_crop_single_point_and_spectrum(raster_sg_file):
    cube = read_spectrograph_lvl2(raster_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    point = cube.wcs.low_level_wcs.pixel_to_world_values(3, 23, 2)
    cut = cube.crop_by_values(point, units=cube.wcs.world_axis_units, keepdims=True)
    np.testing.assert_array_equal(cut.data, cube.data[2:3, 23:24, 3:4])
    spectrum = cube[2, 23]
    cut = spectrum.crop([spectrum.spectral_axis[3]], [spectrum.spectral_axis[6]])
    np.testing.assert_array_equal(cut.data, spectrum.data[3:7])


def test_raster_crop_incomplete_corners(raster_sg_file):
    cube = read_spectrograph_lvl2(raster_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    start = cube.wcs.pixel_to_world(3, 23, 2)
    end = cube.wcs.pixel_to_world(6, 26, 3)
    slit = cube[3, :, 5]
    with pytest.raises(ValueError, match="sky position"):
        slit.crop([slit.wcs.pixel_to_world(24)], [None])
    with pytest.raises(ValueError, match="time at both corners"):
        cube.crop([None, None, start[-1]], [None, None, None])
    # ndcube can combine a wavelength limit with a fully specified point.
    cut = cube.crop([start[0], None, None], end)
    np.testing.assert_array_equal(cut.data, cube.data[3, 26, 3:7])
    with pytest.raises(ValueError, match="time at both corners"):
        cube.crop(start, [*end[:2], None])
    with pytest.raises(ValueError, match="sky position"):
        cube.crop([start[0], None, start[2]], end)
    values = list(cube.wcs.low_level_wcs.pixel_to_world_values(3, 23, 2))
    units = cube.wcs.world_axis_units
    with pytest.raises(ValueError, match="sky position"):
        cube.crop_by_values(values, [*values[:2], None, values[-1]], units=units)
    with pytest.raises(ValueError, match="time at both corners"):
        cube.crop_by_values(values, [*values[:-1], None], units=units)
    for axis in (1, 2):
        corner = values.copy()
        corner[axis] = np.inf
        with pytest.raises(ValueError, match="finite sky"):
            cube.crop_by_values(values, corner, units=units)
    limit = [values[0], None, None, None]
    invalid = [*values[:-1], np.nan]
    for corners in ((limit, invalid), (invalid, limit)):
        with pytest.raises(ValueError, match="finite time"):
            cube.crop_by_values(*corners, units=units)
    lower, upper = ([None, None, None, bound] for bound in (-np.inf, np.inf))
    np.testing.assert_array_equal(cube.crop_by_values(lower, upper, units=units).data, cube.data)
    lower[0], upper[0] = cube.spectral_axis[[3, 6]].to_value(units[0])
    np.testing.assert_array_equal(cube.crop_by_values(lower, upper, units=units).data, cube.data[..., 3:7])
    for axis, message in enumerate(("finite wavelength", "finite sky", "finite sky", "time limit cannot be NaN")):
        missing = values.copy()
        missing[axis] = np.nan
        for corners in ((missing, values), (values, missing)):
            with pytest.raises(ValueError, match=message):
                cube.crop_by_values(*corners, units=units)


def test_raster_crop_independent_sky_and_time_bounds(raster_sg_file):
    cube = read_spectrograph_lvl2(raster_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    start = cube.wcs.pixel_to_world(3, 23, 2)
    end = cube.wcs.pixel_to_world(6, 26, 3)
    end[-1] = cube.time[5]  # The upper sky corner misses the slit at the end of the interval.
    assert np.isnan(cube.wcs.world_to_pixel(*end)[1])
    expected = cube[2:6, 23:27, 3:7]
    epoch = cube.meta.date_reference
    values = [(w.to_value(u.AA), sky.Tx.arcsec, sky.Ty.arcsec, (t - epoch).sec) for w, sky, t in (end, start)]
    for cutout in (
        cube.crop(start, end),
        cube[1:7, 20:30, 2:].crop(end, start),
        cube.crop_by_values(*values, units=(u.AA, u.arcsec, u.arcsec, u.s)),
    ):
        np.testing.assert_array_equal(cutout.data, expected.data)
        np.testing.assert_array_equal(cutout.mask, expected.mask)
        assert (cutout.time == expected.time).all()
    with pytest.raises(ValueError, match="No exposure"):
        cube[4:].crop(start, end)
    with pytest.raises(ValueError, match="sky region before rebinning"):
        cube[:, :30].rebin((1, 2, 1)).crop(start, end)


def test_crop_slit_with_sky_coordinates(raster_sg_files):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    slit = cube[1, 3, :, 5]
    lower = cube.wcs.pixel_to_world(5, 23, 2.45, 1)[1]
    upper = cube.wcs.pixel_to_world(5, 26, 3.55, 1)[1]
    # Both corners miss the slit, but the box crosses it.
    for corners in ((lower, upper), ([lower], [upper]), (upper, [lower])):
        np.testing.assert_array_equal(slit.crop(*corners).data, slit.data[23:27])
    sky = [(p.Tx, p.Ty) for p in (lower, upper)]
    values = [(x.deg, y.deg) for x, y in sky]
    np.testing.assert_array_equal(slit.crop_by_values(*sky).data, slit.data[23:27])
    np.testing.assert_array_equal(slit.crop_by_values(*values, units=(u.deg, u.deg)).data, slit.data[23:27])
    with pytest.raises(TypeError, match="units="):
        slit.crop_by_values(*values)
    with pytest.raises(TypeError, match="units="):
        slit.crop_by_values(*values, units=(u.deg, None))
    with pytest.raises(ValueError, match="one unit"):
        slit.crop_by_values(*values, units=(u.deg,))


def test_raster_crop_between_slits(raster_sg_files):
    stack = read_spectrograph_lvl2(raster_sg_files, spectral_windows="C II 1336")["C II 1336"]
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
    cube = read_spectrograph_lvl2(raster_sg_file, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    start = [None, *cube.wcs.pixel_to_world(0, 23.5, 2)[1:]]
    end = [None, *cube.wcs.pixel_to_world(0, 26.5, 2)[1:]]
    np.testing.assert_array_equal(cube.crop(start, end).data, cube.data[2, 23:28])


def test_raster_crop_before_first_exposure_with_gap_at_end(raster_sg_file, tmp_path):
    with fits.open(raster_sg_file) as hdulist:
        # A trailing gap, as in raster 49 of the 2015 June 22 observation: the archive writes its pointing as 0.
        auxiliary = hdulist[-2]
        auxiliary.data[4:, [auxiliary.header["XCENIX"], auxiliary.header["YCENIX"]]] = 0
        hdulist.writeto(tmp_path / "gap.fits")
    cube = read_spectrograph_lvl2(tmp_path / "gap.fits", spectral_windows="C II 1336")["C II 1336"][0]
    edge = cube.wcs.pixel_to_world(3, 23, -0.5)[1]
    before = cube.time[0] - (cube.time[1] - cube.time[0])
    _, sky, time = cube.wcs.pixel_to_world(3, 26, 3)
    cropped = cube.crop([None, edge, before], [None, sky, time])
    np.testing.assert_array_equal(cropped.data, cube.data[:4, 23:27])
    assert np.isnan(cube.wcs.low_level_wcs.pixel_to_world_values(3, 23, -1)[1:]).all()


def test_raster_crop_keeps_the_rows_of_its_corners_on_a_rolled_slit():
    filename = get_test_filepath("unparsable_card/iris_l2_20140917_050324_3860356063_raster_t000_r00000_test.fits")
    cube = read_spectrograph_lvl2(filename, spectral_windows="C II 1336")["C II 1336"][0]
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
    windows = read_spectrograph_lvl2(filename, spectral_windows=["C II 1336", "Mg II k 2796"])
    fuv, nuv = windows["C II 1336"][0], windows["Mg II k 2796"][0]
    # Only the FUV detector exposed at step 2, the one step with pointing.
    lower = fuv.wcs.pixel_to_world(0, 23, 2)[1]
    upper = fuv.wcs.pixel_to_world(0, 26, 2)[1]
    cutout = fuv.crop([None, lower, fuv.time[1]], [None, upper, fuv.time[4]])
    np.testing.assert_array_equal(cutout.data, fuv.data[2, 23:27])
    with pytest.raises(ValueError, match="No exposure"):
        nuv.crop([None, lower, nuv.time[1]], [None, upper, nuv.time[4]])


def test_time_is_the_time_coordinate(sns_sg_file):
    for (cube,) in read_files(sns_sg_file).values():
        for piece in (cube, cube[:, 5], cube[1:3, 4:9, 2:20], cube[0:1]):
            time, expected = piece.time, piece.axis_world_coords("time")[0]
            assert (time.shape, time.scale, time.format) == (expected.shape, expected.scale, expected.format)
            # The same instants; the WCS splits them into jd1 and jd2 differently, so == can be off by a rounding
            assert_quantity_allclose((time - expected).to(u.s), 0 * u.s, atol=1 * u.ns)
        exposure, expected = cube[-1].time, cube.time[-1]
        assert (exposure.shape, exposure.scale, exposure.format) == ((), expected.scale, expected.format)
        assert exposure == expected


def test_raster_time_uses_exposure_midpoints(raster_sg_files):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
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


def test_time_from_extra_coordinates_after_slicing():
    cube = make_test_spectrogram_cube(np.ones((3, 4, 2)), [1402.77, 1402.80] * u.AA)
    times = Time("2026-10-07") + np.arange(3) * 0.37 * u.s
    cube.extra_coords.add("time", 0, times, physical_types="time")
    assert_quantity_allclose((cube.time - times).to(u.s), 0 * u.s, atol=1 * u.ns)
    assert cube[1].time == times[1]


def test_spectrogram_cube_negative_indices(sns_sg_file):
    cube = read_spectrograph_lvl2(sns_sg_file)["C II 1336"][0]
    last = cube.shape[0] - 1

    def slit_bottom(sliced):
        return sliced.wcs.array_index_to_world(0, 0)[1]

    assert slit_bottom(cube[-1]) == slit_bottom(cube[last])
    assert slit_bottom(cube[1:5][-1]) == slit_bottom(cube[4])
    assert cube[-3:].shape == (3, *cube.shape[1:])
    with pytest.raises(IndexError, match="length-0 axis"):
        cube[3:3]
    for item in (slice(None, None, 2), slice(None, None, -1), (slice(None), slice(5, 1, -1))):
        with pytest.raises(IndexError, match="with a step is not supported"):
            cube[item]


def test_spectral_dispersion():
    wavelengths = np.arange(10) * 0.02 * u.nm + 140 * u.nm
    cube = make_test_spectrogram_cube(np.ones((1, 1, 10)), wavelengths)
    dispersion = cube.spectral_dispersion
    assert dispersion.unit.is_equivalent(u.nm)
    assert u.isclose(dispersion, 0.02 * u.nm, rtol=0.01)


def test_solid_angle():
    wavelengths = np.arange(10) * 0.02 * u.nm + 140 * u.nm
    cube = make_test_spectrogram_cube(np.ones((1, 1, 10)), wavelengths)
    angle = cube.solid_angle
    assert angle.unit.is_equivalent(u.sr)
    expected = 1.0 * u.arcsec * SLIT_WIDTH
    assert u.isclose(angle.to(u.sr), expected.to(u.sr), rtol=0.01)


def test_wavelength_axis():
    wavelengths = np.arange(10) * 0.02 * u.nm + 140 * u.nm
    cube = make_test_spectrogram_cube(np.ones((1, 1, 10)), wavelengths)
    assert cube.wavelength_axis == 2


def test_spectrogram_sequence_slices_as_ndcube_sequence(sns_sg_file):
    # Any slice but an integer raised the OBSID check on the empty sequence ndcube starts from
    cube = read_spectrograph_lvl2(sns_sg_file)["C II 1336"][0]
    sequence = SpectrogramCubeSequence([cube, cube], common_axis=0)
    reference = NDCubeSequence([cube, cube], common_axis=0)
    for sliced, expected in (
        (sequence[0:2], reference[0:2]),
        (sequence[:, 0:5], reference[:, 0:5]),
        (sequence.index_as_cube[3:9], reference.index_as_cube[3:9]),
    ):
        assert isinstance(sliced, SpectrogramCubeSequence)
        assert [c.shape for c in sliced.data] == [c.shape for c in expected.data]


def test_length_one_step_axis(sns_sg_file):
    # The combined WCS of a length-1 step axis raises in ndcube
    cube = read_spectrograph_lvl2(sns_sg_file)["C II 1336"][0][0:1]
    assert cube.wavelength_axis == 2
    assert "('em.wl',)" in str(cube)


@pytest.mark.parametrize("property_name", ["wavelength_axis", "spectral_dispersion"])
def test_spectral_properties_raise_without_wave(property_name):
    header = fits.Header()
    header["NAXIS"] = 2
    header["NAXIS1"] = 5
    header["NAXIS2"] = 2
    header["CTYPE1"] = "HPLT-TAN"
    header["CTYPE2"] = "HPLN-TAN"
    header["CDELT1"] = 0.1
    header["CRVAL1"] = 0
    header["CRPIX1"] = 1
    header["CUNIT1"] = "arcsec"
    header["CDELT2"] = 0.1
    header["CRVAL2"] = 0
    header["CRPIX2"] = 1
    header["CUNIT2"] = "arcsec"
    wcs = WCS(header)
    cube = SpectrogramCube(np.ones((2, 5)), wcs=wcs, uncertainty=None, unit=u.DN, meta={}, mask=None)
    with pytest.raises(ValueError, match="wavelength axis"):
        getattr(cube, property_name)


def test_solid_angle_missing_hplt_raises():
    header = fits.Header()
    header["NAXIS"] = 3
    header["NAXIS1"] = 5
    header["NAXIS2"] = 2
    header["NAXIS3"] = 1
    header["CTYPE1"] = "WAVE"
    header["CTYPE2"] = "TIME"
    header["CTYPE3"] = "UTC"
    header["CDELT1"] = 0.02
    header["CRVAL1"] = 140.0
    header["CRPIX1"] = 1
    header["CUNIT1"] = "nm"
    header["CDELT2"] = 1.0
    header["CRVAL2"] = 0
    header["CRPIX2"] = 1
    header["CUNIT2"] = "s"
    header["CDELT3"] = 1.0
    header["CRVAL3"] = 0
    header["CRPIX3"] = 1
    header["CUNIT3"] = "s"
    wcs = WCS(header)
    cube = SpectrogramCube(np.ones((1, 2, 5)), wcs=wcs, uncertainty=None, unit=u.DN, meta={}, mask=None)
    with pytest.raises(ValueError, match="no HPLT ctype"):
        _ = cube.solid_angle


def test_spectral_dispersion_real_data(sns_sg_file):
    raster = read_files(sns_sg_file)
    cube = raster["Si IV 1403"][0]
    dispersion = cube.spectral_dispersion
    assert dispersion.unit.is_equivalent(u.nm)
    assert dispersion.value > 0


def test_spectral_dispersion_requires_wavelength_axis(sns_sg_file):
    cube = read_files(sns_sg_file, spectral_windows="Si IV 1403")["Si IV 1403"]
    step = cube.spectral_axis[1] - cube.spectral_axis[0]
    assert_quantity_allclose(cube[..., 3:4].spectral_dispersion, step)
    for image in (cube[..., 3], average_window(cube, [1402, 1404] * u.AA)):
        with pytest.raises(ValueError, match="wavelength axis"):
            _ = image.spectral_dispersion


def test_solid_angle_real_data(sns_sg_file):
    raster = read_files(sns_sg_file)
    cube = raster["Si IV 1403"][0]
    angle = cube.solid_angle
    assert angle.unit.is_equivalent(u.sr)
    assert angle.value > 0


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("supply_axes", [False, True])
def test_plot_across_scans(raster_sg_files, count, supply_axes):
    cube = read_spectrograph_lvl2(raster_sg_files[:count], spectral_windows="C II 1336")["C II 1336"]
    for view in (cube[:, 3, 50, 5], cube[:, 3, :, 5], cube[:, 3, 50, 1:]):
        axes = plt.subplot(projection=view.wcs) if supply_axes else None
        ax = view.plot(axes=axes)
        try:
            svg = io.StringIO()
            with mpl.rc_context({"svg.fonttype": "none"}):
                ax.figure.savefig(svg, format="svg")
            labels = re.findall(r">([^<]+)</text>", svg.getvalue())
            assert "Scan number" in labels
            assert all(str(i) in labels for i in range(count))
            if "wavelength" in view.wcs.low_level_wcs.pixel_axis_names:
                wave, scan = ax.wcs.pixel_to_world_values(2, 1)
                assert wave == pytest.approx(cube.spectral_axis[3].to_value(u.nm))
                assert scan == 1
        finally:
            plt.close(ax.figure)


def test_scan_axis_in_animation(raster_sg_files):
    cube = read_spectrograph_lvl2(raster_sg_files[:2], spectral_windows="C II 1336")["C II 1336"]
    fig = plt.figure()
    try:
        animator = cube.plot(fig=fig, plot_axes=["y", ..., "x"], axes_units=[None, None, None, u.AA])
        assert animator.axes.coords["wavelength"].get_format_unit() == u.AA
        fig.canvas.draw()
        assert animator.axes.get_ylabel() == "Scan number"
        event = mpl.backend_bases.KeyEvent("key_press_event", fig.canvas, key="right")
        fig.canvas.callbacks.process(event.name, event)
        assert animator.axes.coords["wavelength"].get_format_unit() == u.AA
    finally:
        plt.close(fig)

    ax = cube[0, 0].plot()
    try:
        assert "l" in ax.coords["latitude"].get_ticklabel_position()
    finally:
        plt.close(ax.figure)


def test_spectrogram_cube_plot_defaults(sns_sg_file):
    cube = read_files(sns_sg_file)["Si IV 1403"][0][0]
    # The IRIS FUV color table, as sunpy registers it, for an FUV window
    assert cube.meta.detector_band == "FUV"
    assert cube.plotter._default_cmap_name() == "irissjiFUV"
    ax = cube.plot()
    assert ax.images[0].get_cmap().name == "irissjiFUV"
    plt.close(ax.figure)


@pytest.mark.parametrize(
    ("kwargs", "labels"),
    [({}, ["283.20", "283.35"]), ({"aspect": "auto"}, ["283.20", "283.25", "283.30", "283.35", "283.40"])],
)
def test_spectrogram_plot_labels_narrow_window(sns_sg_file, kwargs, labels):
    # The 2832 window spans 0.23 nm, which the default equal aspect draws 92 pixels wide
    ax = read_files(sns_sg_file)["2832"][0][0].plot(**kwargs)
    svg = io.StringIO()
    with mpl.rc_context({"svg.fonttype": "none"}):
        ax.figure.savefig(svg, format="svg")
    plt.close(ax.figure)
    assert re.findall(r">(283\.\d+)</text>", svg.getvalue()) == labels


def test_default_colormap_falls_back_to_viridis():
    assert _registered_colormap("irissjiNUV") == "irissjiNUV"
    assert _registered_colormap("irissji1700") == "viridis"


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
    raster = read_spectrograph_lvl2(request.getfixturevalue(file_fixture), spectral_windows="Si IV 1403")
    raster_map = raster["Si IV 1403"][0][:, :, 10]
    assert raster_map.plot(plot_axes=plot_axes).get_aspect() == pytest.approx(expected, rel=0.01)
    plt.close("all")


@pytest.mark.parametrize("plot_axes", [None, ["x", "y"]])
def test_raster_map_with_missing_middle_step_keeps_its_scale(plot_axes):
    filename = get_test_filepath("data_gap/iris_l2_20150622_212524_3620104038_raster_t000_r00049_test.fits")
    raster_map = read_files(filename)["C II 1336"][0, :, :, 4]
    # Steps 7 to 15 have no pointing. Including them should not stretch the seven measured steps.
    measured = raster_map[:7].plot(plot_axes=plot_axes).get_aspect()
    assert measured != 1  # Square pixels would mean the measured steps also fell back.
    assert raster_map.plot(plot_axes=plot_axes).get_aspect() == pytest.approx(measured)
    plt.close("all")


@pytest.mark.parametrize("raster", ["r00066", "r00067"])
def test_raster_map_with_a_data_gap_plots(raster):
    """
    Steps without an exposure have no pointing: none of the 8 steps of r00066 has one,
    and one of r00067, too few to measure the step spacing from.
    """
    collection = read_files(
        get_test_filepath(f"data_gap/iris_l2_20140329_140938_3860258481_raster_t000_{raster}_test.fits")
    )
    for window in ("C II 1336", "2832"):
        assert collection[window][0][:, :, 5].plot().get_aspect() == 1
        plt.close("all")


@figure_test
def test_spectrogram_figure(sns_sg_file):
    # One exposure of the Si IV 1403 window: slit position against wavelength
    read_files(sns_sg_file)["Si IV 1403"][0][0].plot()


@pytest.mark.parametrize(
    ("plot_axes", "labels"),
    [(None, ["Raster step", "Scan number"]), (["y", None, "x"], ["Slit row", "Scan number"])],
)
def test_spectrogram_sequence_plot_uses_iris_slider_labels(raster_sg_files, plot_axes, labels):
    window = read_files(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    sequence = SpectrogramCubeSequence([window[0], window[1]], common_axis=0)
    fig = plt.figure()
    try:
        assert sequence.plot(fig=fig, plot_axes=plot_axes).slider_labels == labels
    finally:
        plt.close(fig)


def test_sequence_plot_keeps_only_axes_that_vary(raster_sg_files):
    window = read_files(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    for scans, labels in (
        ([window[0]], ["Raster step"]),
        ([window[0][:1]], []),
        ([window[0][:1], window[1][:1]], ["Scan number"]),
        ([window[0][0], window[1][0]], ["Scan number"]),
    ):
        fig = plt.figure()
        try:
            animator = SpectrogramCubeSequence(scans, common_axis=0).plot(fig=fig)
            assert animator.slider_labels == labels
            if len(scans) > 1:
                event = mpl.backend_bases.KeyEvent("key_press_event", fig.canvas, key="right")
                fig.canvas.callbacks.process(event.name, event)
                np.testing.assert_array_equal(animator.im.get_array(), np.squeeze(scans[1].data))
        finally:
            plt.close(fig)


@pytest.mark.parametrize("start", [0, 7])
def test_sequence_plot_includes_every_exposure_in_partial_scans(raster_sg_files, start):
    window = read_files(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    sequence = SpectrogramCubeSequence([window[0], window[1]], common_axis=0)
    partial = sequence.index_as_cube[start : start + 9]
    fig = plt.figure()
    try:
        animator = partial.plot(fig=fig, axes_units=[..., u.AA])
        assert animator.slider_labels == ["Exposure"]
        for i in range(9):
            animator.sliders[0]._slider.set_val(i)
            scan, step = divmod(start + i, 8)
            np.testing.assert_array_equal(animator.im.get_array(), window[scan].data[step])
            expected = window[scan][step].wcs.low_level_wcs.pixel_to_world_values(3, 10)
            np.testing.assert_allclose(animator.wcs.pixel_to_world_values(3, 10), expected)
        with pytest.raises(ValueError, match="plot each scan"):
            partial.plot(plot_axes=["y", None, "x"])
        with pytest.raises(ValueError, match="plot each scan"):
            partial.plot(axes_coordinates=["em.wl"])
        with pytest.raises(ValueError, match="plot each scan"):
            partial[:, :, 10].plot()
        assert animator.axes.coords[0].get_format_unit() == u.AA
    finally:
        plt.close(fig)


def test_plot_single_spectrum_across_steps(sns_sg_file):
    scan = read_files(sns_sg_file, spectral_windows="Si IV 1403")["Si IV 1403"][0][:3, 20:21]
    fig = plt.figure()
    try:
        animator = scan.plot(fig=fig, plot_axes=[..., "x"])
        assert animator.slider_labels == ["Raster step"]
        event = mpl.backend_bases.KeyEvent("key_press_event", fig.canvas, key="right")
        fig.canvas.callbacks.process(event.name, event)
        np.testing.assert_array_equal(animator.im.get_ydata(), scan.data[1, 0])
        assert animator.axes.coords[0].get_format_unit() == u.nm
    finally:
        plt.close(fig)


def test_plot_masked_slit_row_with_percentile_limits(raster_sg_files):
    scan = read_files(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    view = scan[:2, :1]
    assert view.mask[0].all()
    clip = (1, 99.5) * u.percent
    ax = view[0].plot(clip_interval=clip)
    try:
        assert ax.images[0].get_array().mask.all()
    finally:
        plt.close(ax.figure)
    fig = plt.figure()
    try:
        animator = view.plot(fig=fig, clip_interval=clip)
        assert animator.im.get_array().mask.all()
    finally:
        plt.close(fig)


def test_line_slider_can_return_from_a_masked_spectrum(raster_sg_files):
    scan = read_files(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    fig = plt.figure()
    try:
        animator = scan[0, :2].plot(fig=fig, plot_axes=[None, "x"])
        for key in ("right", "left", "right"):
            event = mpl.backend_bases.KeyEvent("key_press_event", fig.canvas, key=key)
            fig.canvas.callbacks.process(event.name, event)
        np.testing.assert_array_equal(animator.im.get_ydata(), scan.data[0, 1])
    finally:
        plt.close(fig)


def test_sit_and_stare_map_shows_time(sns_sg_file):
    cube = read_files(sns_sg_file, spectral_windows="Si IV 1403")["Si IV 1403"]
    ax = cube[0, 0].plot()
    try:
        assert "l" in ax.coords["latitude"].get_ticklabel_position()
    finally:
        plt.close(ax.figure)
    ax = cube[0, :, :, 5].plot()
    try:
        ax.figure.canvas.draw()
        assert ax.coords["time"].get_ticklabel_visible()
        assert ax.coords["time"].get_ticklabel_position()
    finally:
        plt.close(ax.figure)


def test_raster_plot_skips_fixed_sliders(raster_sg_files):
    cube = read_files(raster_sg_files)["Si IV 1403"]
    for view, options, labels in (
        (cube[:1], {"clip_interval": (1, 99.5) * u.percent}, ["Raster step"]),
        (cube[:, 3:4], {"slider_labels": ["Visit", "Step"]}, ["Visit"]),
        (cube[:1, 3:4], {"axes_units": [u.s, u.arcsec, u.arcsec, u.nm]}, []),
    ):
        fig = plt.figure()
        try:
            animator = view.plot(fig=fig, **options)
            assert animator.slider_labels == labels
            np.testing.assert_array_equal(animator.im.get_array(), view.data[0, 0])
            event = mpl.backend_bases.KeyEvent("key_press_event", fig.canvas, key="right")
            fig.canvas.callbacks.process(event.name, event)
            if labels:
                fig.canvas.draw()
                slider = animator.sliders[0]
                assert slider.get_window_extent().width > slider.texts[0].get_window_extent().width
                movie = animator.get_animation()
                assert len(list(movie.new_frame_seq())) == np.squeeze(view.data).shape[0]
                fig.canvas.draw()
                np.testing.assert_array_equal(animator.im.get_array(), np.squeeze(view.data)[1])
            else:
                with pytest.raises(ValueError, match="one frame"):
                    animator.get_animation()
        finally:
            plt.close(fig)


@pytest.mark.parametrize(
    ("plot_axes", "axis", "label"),
    [(None, 1, "Raster step"), ([None, "y", None, "x"], 2, "Slit row")],
)
def test_spectrogram_cube_plot_uses_iris_slider_labels(raster_sg_files, plot_axes, axis, label):
    cube = read_files(raster_sg_files)["Si IV 1403"]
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
