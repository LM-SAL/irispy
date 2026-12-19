import numpy as np
import pytest

import asdf
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.tests.helper import assert_quantity_allclose
from astropy.time import Time
from astropy.wcs import WCS

from ndcube import NDCube
from sunpy.coordinates import Helioprojective, get_body_heliographic_stonyhurst

from irispy._gwcs import _create_raster_gwcs, _slit_coverage, _table_lookup, _time_to_raster
from irispy.data.test import get_test_filepath
from irispy.io.spectrograph import _slit_geometry, read_spectrograph_lvl2
from irispy.spectrograph import SpectrogramCube


def test_table_lookup_reaches_the_outer_pixel_edges_and_no_further():
    values = [10, 20, 40] * u.s
    edges_and_centers = [-0.5, 0, 0.5, 2, 2.5] * u.pix
    assert_quantity_allclose(_table_lookup(values)(edges_and_centers), [5, 10, 15, 40, 50] * u.s)
    assert_quantity_allclose(
        _table_lookup(values, method="nearest")([-0.5, 0.4, 0.6, 2.5] * u.pix), [10, 10, 20, 40] * u.s
    )
    beyond = [-0.6, 2.6] * u.pix
    assert np.isnan(_table_lookup(values)(beyond)).all()
    # A held table is for world to pixel, where a NaN pixel breaks a crop
    assert_quantity_allclose(_table_lookup(values, hold=True)(beyond), [5, 50] * u.s)


def test_fractional_step_in_fourth_raster():
    # Mg II k steps 2 and 3 in sample.RASTER_TAR, in seconds from the first DATE_OBS.
    times = [[3.71, 5.31], [31.62, 33.21], [59.53, 61.15], [87.46, 89.09]] * u.s
    inverse = _time_to_raster(times, Time("2021-10-01T06:09:25"))
    step, raster = inverse([87.46, 87.949, 89.09] * u.s)
    assert_quantity_allclose(step, [0, 0.3, 1] * u.pix)
    assert_quantity_allclose(raster, [3, 3, 3] * u.pix)
    # Even the closest representable times inside the gap have no pixel.
    gap = np.nextafter([61.15, 87.46], [87.46, 61.15]) * u.s
    for axis in inverse(gap):
        assert np.isnan(axis).all()


def _raster_inputs(filename, extension=1):
    with fits.open(filename) as hdulist:
        window = hdulist[0].header[f"TDESC{extension}"]
        cube = read_spectrograph_lvl2(hdulist, spectral_windows=window)[window][0]
        header = hdulist[extension].header
        steps = slice(None, None, -1) if hdulist[0].header["STEPS_AV"] < -0.01 else slice(None)
        geometry = _slit_geometry(header, hdulist[-2], steps)
    return cube, header, geometry


def _raster_window(filename, extension=1):
    cube, header, geometry = _raster_inputs(filename, extension)
    wcs = _create_raster_gwcs(header, geometry, cube.time, cube.meta["exposure FOV center"].observer)
    return cube, wcs


def test_saved_midpoint_roundoff_does_not_extend_a_scan(raster_sg_file, tmp_path):
    # At 233 and 322 seconds on this leap-second day, UTC roundoff spans many floats.
    scan, header, geometry = _raster_inputs(raster_sg_file)
    start = Time("2015-06-30T10:01:56")
    observer = get_body_heliographic_stonyhurst("earth", start)
    times = start + (233 + 89 * np.arange(scan.shape[0]))[None, :] * u.s
    wcs = _create_raster_gwcs(header, [v[None, :] for v in geometry], times, observer)
    path = tmp_path / "raster.asdf"
    asdf.AsdfFile({"wcs": wcs}).write_to(path)
    with asdf.open(path) as saved:
        restored = saved["wcs"]
        point = restored.pixel_to_world_values(4, 23, [0, 1], 0)
        detector = point[-1]
        returned = (restored.pixel_to_world(4, 23, [0, 1], 0)[-1] - start).sec
        between = np.nextafter(returned, detector)
        assert np.all((returned < between) & (between < detector))
        world = (*point[:-1], np.stack([detector, returned, between]))
        step, raster = restored.world_to_pixel_values(*world)[-2:]
        np.testing.assert_array_equal(step[:2], [[0, 1], [0, 1]])
        # The intermediate value is outside the scan at step zero and inside it at step one.
        np.testing.assert_array_equal(raster, [[0, 0], [0, 0], [np.nan, 0]])
        series = SpectrogramCube(scan.data[None, :], restored)[:, 1]
        pixels = series.wcs.low_level_wcs.world_to_pixel_values(*world)
        np.testing.assert_array_equal(pixels[-1][:, 1], [0, 0, np.nan])


def _slit_plane(header, geometry, step):
    """
    Use WCSLIB to project distances across the slit in arcsec and rows along it.
    """
    x, y, dx, dy = (values[step] for values in geometry)
    scale = np.hypot(dx, dy)
    plane = WCS(naxis=2)
    plane.wcs.ctype = ["HPLN-TAN", "HPLT-TAN"]
    plane.wcs.crpix = [1, header["CRPIX2"]]
    plane.wcs.crval = np.array([x, y]) / 3600
    plane.wcs.cd = np.array([[dy / scale, dx], [-dx / scale, dy]]) / 3600
    return plane


@pytest.mark.parametrize("rolled", [False, True])
def test_raster_gwcs_includes_both_slit_edges(raster_sg_file, rolled):
    if rolled:
        raster_sg_file = get_test_filepath(
            "unparsable_card/iris_l2_20140917_050324_3860356063_raster_t000_r00000_test.fits"
        )
    cube, header, geometry = _raster_inputs(raster_sg_file)
    wcs = _raster_window(raster_sg_file)[-1]
    # Check both nominal edges and the half-millionth of a pixel allowed for roundoff.
    for step in range(cube.shape[0]):
        plane = _slit_plane(header, geometry, step)
        scale = np.hypot(geometry[2][step], geometry[3][step])
        right = 0.165 + np.array([-1, 0, 0.25, 0.75]) * 1e-6 * scale
        distances = np.r_[-right[::-1], right]
        lon, lat = plane.pixel_to_world_values(distances, 24)
        wave, center, time = wcs.pixel_to_world(1, 24, step)
        positions = SkyCoord(lon, lat, unit=u.deg, frame=center.frame)
        rows = wcs.world_to_pixel(wave, positions, time)[1]
        np.testing.assert_allclose(rows, [np.nan, 24, 24, 24, 24, 24, 24, np.nan], rtol=0, atol=1e-7)


def test_raster_gwcs_sit_and_stare(sns_sg_file):
    cube, wcs = _raster_window(sns_sg_file)
    steps = np.arange(cube.shape[0])
    wavelength, sky, time = wcs.pixel_to_world(5, 10, steps)
    reference, pointing, _ = cube.wcs.pixel_to_world(5, 10, steps)
    assert_quantity_allclose(wavelength, reference)
    assert_quantity_allclose(sky.Tx, pointing.Tx, rtol=0, atol=1e-5 * u.arcsec)
    assert_quantity_allclose(sky.Ty, pointing.Ty, rtol=0, atol=1e-5 * u.arcsec)
    assert_quantity_allclose((time - cube.time).to(u.s), 0 * u.s, atol=1 * u.ns)
    wave, row, step = wcs.world_to_pixel(wavelength, sky, time)
    np.testing.assert_allclose(wave, 5)
    np.testing.assert_allclose(row, 10)
    np.testing.assert_allclose(step, steps, atol=1e-9)

    # The first two slit footprints overlap at this position. The third misses it.
    position = wcs.pixel_to_world(5, 10, 0.5)[1]
    _, row, step = wcs.world_to_pixel(wavelength, position, cube.time[:3])
    np.testing.assert_array_equal(np.isfinite(row), [True, True, False])
    np.testing.assert_allclose(step, [0, 1, 2])


def test_raster_gwcs_rolled_slit():
    filename = get_test_filepath("unparsable_card/iris_l2_20140917_050324_3860356063_raster_t000_r00000_test.fits")
    cube, wcs = _raster_window(filename)
    with fits.open(filename) as hdulist:
        header = hdulist[1].header
        _, _, dx, dy = _slit_geometry(header, hdulist[-2], slice(None))
    # The TAN plane radius is the tangent of the angular separation from the pointing.
    center = cube.meta["exposure FOV center"][0]
    angle = np.arctan2(dx[0], dy[0]) * u.rad
    radius = np.hypot(dx[0], dy[0]) * (header["NAXIS2"] - header["CRPIX2"]) * u.arcsec
    end = center.directional_offset_by(angle, np.arctan(radius.to_value(u.rad)) * u.rad)
    wavelength, sky, time = wcs.pixel_to_world(0, cube.shape[1] - 1, 0)
    assert sky.separation(end) < 1e-8 * u.arcsec
    # Just inside and outside both edges of the 0.33 arcsec slit.
    points = center.directional_offset_by(angle + 90 * u.deg, [-0.166, -0.164, 0.164, 0.166] * u.arcsec)
    wave, row, step = wcs.world_to_pixel(wavelength, points, time)
    np.testing.assert_allclose(row, [np.nan, header["CRPIX2"] - 1, header["CRPIX2"] - 1, np.nan])
    np.testing.assert_allclose(wave, 0, atol=1e-9)
    np.testing.assert_allclose(step, 0)
    opposite = center.directional_offset_by(angle, 180 * u.deg)
    assert np.isnan(wcs.world_to_pixel(wavelength, opposite, time)[1])


def test_raster_gwcs_reversed_nuv_steps_and_bin_centers(v34_sg_file, tmp_path):
    cube, wcs = _raster_window(v34_sg_file, 2)
    assert wcs.array_shape == cube.shape
    ref = fits.getval(v34_sg_file, "CRPIX2", ext=2) - 1
    centers = wcs.pixel_to_world(4, ref, np.arange(cube.shape[0]))[1]
    assert np.all(centers.separation(cube.meta["exposure FOV center"]) < 1e-8 * u.arcsec)
    binned = NDCube(cube.data, wcs=wcs)[2:6].rebin((2, 1, 1))
    wavelength, sky, time = binned.wcs.pixel_to_world(4, 0, 0)
    assert_quantity_allclose(wavelength, cube.wcs.pixel_to_world(4, 0, 2)[0])
    midpoint = cube.time[2] + (cube.time[3] - cube.time[2]) / 2
    assert abs(time - midpoint) < 1 * u.ns
    endpoints = wcs.pixel_to_world(4, 0, [2, 3])[1]
    assert_quantity_allclose(sky.Tx, endpoints.Tx.mean(), rtol=0, atol=1e-7 * u.arcsec)
    assert_quantity_allclose(sky.Ty, endpoints.Ty.mean(), rtol=0, atol=1e-7 * u.arcsec)
    asdf.AsdfFile({"wcs": wcs}).write_to(tmp_path / "raster.asdf")
    with asdf.open(tmp_path / "raster.asdf") as saved:
        np.testing.assert_allclose(saved["wcs"].world_to_pixel(wavelength, sky, time), [4, 0, 2.5], atol=1e-9)


@pytest.mark.parametrize("raster", [66, 67])
def test_raster_gwcs_missing_pointing(raster):
    filename = get_test_filepath(f"data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r{raster:05d}_test.fits")
    cube, wcs = _raster_window(filename)
    # Only step 2 of raster 67 has pointing. Neither neighbor can supply a bin center.
    steps = np.array([1, 1.5, 2, 2.5, 3])
    wavelength, sky, time = wcs.pixel_to_world(5, 23, steps)
    valid = (raster == 67) & (steps == 2)
    np.testing.assert_array_equal(np.isfinite(sky.Tx), valid)
    np.testing.assert_array_equal(np.isfinite(sky.Ty), valid)
    assert_quantity_allclose((time[::2] - cube.time[1:4]).to(u.s), 0 * u.s, atol=1 * u.ns)
    wave, row, step = wcs.world_to_pixel(wavelength, sky[2], time)
    np.testing.assert_allclose(wave, 5)
    np.testing.assert_allclose(row, np.where(valid, 23, np.nan))
    np.testing.assert_allclose(step, steps)


def test_raster_gwcs_crop_before_first_exposure_with_gap_at_end(raster_sg_file):
    with fits.open(raster_sg_file) as hdulist:
        cube = read_spectrograph_lvl2(hdulist, spectral_windows="C II 1336")["C II 1336"][0]
        header = hdulist[1].header
        x, y, dx, dy = _slit_geometry(header, hdulist[-2], slice(None))
        # A trailing gap, as in raster 49 of the 2015 June 22 observation.
        x[4:] = y[4:] = np.nan
        wcs = _create_raster_gwcs(header, (x, y, dx, dy), cube.time, cube.meta["exposure FOV center"].observer)

    edge = wcs.pixel_to_world(3, 23, -0.5)[1]
    before = cube.time[0] - (cube.time[1] - cube.time[0])
    _, sky, time = wcs.pixel_to_world(3, 26, 3)
    cropped = NDCube(cube.data, wcs=wcs).crop([None, edge, before], [None, sky, time])
    np.testing.assert_array_equal(cropped.data, cube.data[:4, 23:27])
    assert np.isnan(wcs.pixel_to_world_values(3, 23, -1)[1:]).all()


def _sky_box(left, right, bottom, top):
    return SkyCoord([left, right, right, left], [bottom, bottom, top, top], unit=u.arcsec, frame=Helioprojective)


@pytest.mark.parametrize(("left", "right"), [(np.nan, 488), (488, np.nan)])
def test_slit_coverage_rejects_missing_corners(raster_sg_file, left, right):
    cube, header, geometry = _raster_inputs(raster_sg_file)
    with pytest.raises(ValueError, match="finite sky coordinates"):
        _slit_coverage(header, geometry, cube.exposure_time, _sky_box(left, right, 227, 233))


def test_slit_coverage_between_steps(raster_sg_file):
    cube, header, geometry = _raster_inputs(raster_sg_file)
    # At these rows the slits of steps 2 and 3 are near 487.87 and 489.91 arcsec.
    gap = _sky_box(488.8, 489.0, 227, 233)
    assert not _slit_coverage(header, geometry, cube.exposure_time, gap).any()
    # The region grazes step 2 without containing its centerline.
    region = _sky_box(487.95, 488.1, 227, 233)
    expected = np.zeros(cube.shape[:2], dtype=bool)
    expected[2, 23:27] = True
    np.testing.assert_array_equal(_slit_coverage(header, geometry, cube.exposure_time, region), expected)


def test_slit_coverage_rolled_slit():
    filename = get_test_filepath("unparsable_card/iris_l2_20140917_050324_3860356063_raster_t000_r00000_test.fits")
    cube, header, geometry = _raster_inputs(filename)
    # The first box misses the tilted slit inside its bounding box. The second crosses
    # the slit with all four corners outside it.
    missed = _sky_box(991.08, 991.13, 248.26, 248.32)
    assert not _slit_coverage(header, geometry, cube.exposure_time, missed).any()
    crossed = _sky_box(992.4, 992.6, 247.4, 248.15)
    expected = np.zeros(cube.shape[:2], dtype=bool)
    expected[0, 4:6] = True
    np.testing.assert_array_equal(_slit_coverage(header, geometry, cube.exposure_time, crossed), expected)


def test_slit_coverage_grazing_edge(raster_sg_file):
    cube, header, geometry = _raster_inputs(raster_sg_file)
    plane = _slit_plane(header, geometry, 2)
    # A nearly parallel side crosses the roundoff limit halfway from row 20 to row 28.
    scale = np.hypot(geometry[2][2], geometry[3][2])
    lon, lat = plane.pixel_to_world_values([0.165, 0.165 + 1e-6 * scale, 0.3, 0.3], [20, 28, 28, 20])
    region = SkyCoord(lon, lat, unit=u.deg, frame=Helioprojective)
    coverage = _slit_coverage(header, geometry, cube.exposure_time, region)
    np.testing.assert_array_equal(np.flatnonzero(coverage[2]), np.arange(20, 25))


def test_slit_coverage_includes_shared_edges(raster_sg_file):
    cube, header, geometry = _raster_inputs(raster_sg_file)
    # Use WCSLIB to place an edge of the region on the right side of the slit,
    # spanning exactly the height of row 24. Its endpoints touch rows 23 and 25.
    plane = _slit_plane(header, geometry, 2)
    lon, lat = plane.pixel_to_world_values([0.165, 0.3, 0.3, 0.165], [23.5, 23.5, 24.5, 24.5])
    region = SkyCoord(lon, lat, unit=u.deg, frame=Helioprojective)
    expected = np.zeros(cube.shape[:2], dtype=bool)
    expected[2, 23:26] = True
    np.testing.assert_array_equal(_slit_coverage(header, geometry, cube.exposure_time, region), expected)


def test_slit_coverage_requires_an_exposure_on_the_selected_detector():
    filename = get_test_filepath("data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r00067_test.fits")
    region = _sky_box(498.65, 498.75, 227.29, 227.38)
    # Step 2 has pointing but only the FUV detector exposed.
    for extension in (1, 9):
        cube, header, geometry = _raster_inputs(filename, extension)
        expected = np.zeros(cube.shape[:2], dtype=bool)
        expected[2, 23] = extension == 1
        np.testing.assert_array_equal(_slit_coverage(header, geometry, cube.exposure_time, region), expected)
