import numpy as np
import pytest

import asdf
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.tests.helper import assert_quantity_allclose
from astropy.wcs import WCS

from sunpy.coordinates import Helioprojective

from irispy._gwcs import _slit_coverage, _table_lookup, _time_to_raster
from irispy.data.test import get_test_filepath
from irispy.io.spectrograph import _slit_geometry, read_raster


def test_table_lookup_pixel_edges():
    values = [10, 20, 40] * u.s
    edges_and_centers = [-0.5, 0, 0.5, 2, 2.5] * u.pix
    assert_quantity_allclose(_table_lookup(values)(edges_and_centers), [5, 10, 15, 40, 50] * u.s)
    assert_quantity_allclose(
        _table_lookup(values, method="nearest")([-0.5, 0.4, 0.6, 2.5] * u.pix), [10, 10, 20, 40] * u.s
    )
    beyond = [-0.6, 2.6] * u.pix
    assert np.isnan(_table_lookup(values)(beyond)).all()
    # With hold=True, positions beyond the edges get the value at the edge, because crop cannot use a NaN pixel.
    assert_quantity_allclose(_table_lookup(values, hold=True)(beyond), [5, 50] * u.s)


def test_time_to_raster_fractional_step():
    # Mg II k steps 2 and 3 in sample.RASTER_TAR, in seconds from the first DATE_OBS.
    times = [[3.71, 5.31], [31.62, 33.21], [59.53, 61.15], [87.46, 89.09]] * u.s
    inverse = _time_to_raster(times)
    step, raster = inverse([87.46, 87.949, 89.09] * u.s)
    assert_quantity_allclose(step, [0, 0.3, 1] * u.pix, atol=1e-3 * u.pix)
    assert_quantity_allclose(raster, [3, 3, 3] * u.pix)
    # A time rounded to milliseconds keeps its exposure, but a time between scans has no pixel.
    assert_quantity_allclose(inverse([61.1505, 87.4595] * u.s), [[1, 0], [2, 3]] * u.pix)
    assert np.isnan(inverse([61.152, 87.458] * u.s)).all()


def _raster_inputs(filename):
    cube = read_raster(filename, spectral_windows="C II 1336")["C II 1336"][0]
    with fits.open(filename) as hdulist:
        header = hdulist[1].header
        return cube, header, _slit_geometry(header, hdulist[-2], slice(None))


def _slit_plane(header, geometry, step):
    """
    Return a FITS WCS with the distance across the slit in arcsec and the slit row as
    its pixel axes.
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
def test_raster_gwcs_slit_edges(raster_sg_file, rolled):
    if rolled:
        raster_sg_file = get_test_filepath(
            "unparsable_card/iris_l2_20140917_050324_3860356063_raster_t000_r00000_test.fits"
        )
    cube, header, geometry = _raster_inputs(raster_sg_file)
    wcs = cube.wcs
    # Check both edges of the slit, with the tolerance of 5e-7 pixel for roundoff.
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
    # The opposite point of the sky is on the line of the slit, but behind the observer.
    opposite = center.directional_offset_by(0 * u.deg, 180 * u.deg)
    assert np.isnan(wcs.world_to_pixel(wave, opposite, time)[1])


def test_raster_gwcs_sit_and_stare(sns_sg_file):
    cube = read_raster(sns_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    wcs = cube.wcs
    steps = np.arange(cube.shape[0])
    with fits.open(sns_sg_file) as hdul:
        header, aux = hdul[1].header, hdul[-2]
        row = header["CRPIX2"] - 1
        wavelength, sky, time = wcs.pixel_to_world(5, row, steps)
        for angle, key in ((sky.Tx, "XCENIX"), (sky.Ty, "YCENIX")):
            assert_quantity_allclose(angle, aux.data[:, aux.header[key]] * u.arcsec, rtol=0, atol=1e-5 * u.arcsec)
    wave, row, step = wcs.world_to_pixel(wavelength, sky, time)
    np.testing.assert_allclose(wave, 5)
    np.testing.assert_allclose(row, header["CRPIX2"] - 1)
    np.testing.assert_allclose(step, steps, atol=1e-9)

    # The first two slit footprints overlap at this position. The third misses it.
    position = wcs.pixel_to_world(5, 10, 0.5)[1]
    _, row, step = wcs.world_to_pixel(wavelength[:3], position, cube.time[:3])
    np.testing.assert_array_equal(np.isfinite(row), [True, True, False])
    np.testing.assert_allclose(step, [0, 1, 2])


def test_raster_gwcs_v34(v34_sg_file, tmp_path):
    window = read_raster(v34_sg_file, spectral_windows="Mg II k 2796")["Mg II k 2796"]
    cube = window[0]
    full, wcs = window.wcs, cube.wcs
    assert wcs.array_shape == cube.shape
    ref = fits.getval(v34_sg_file, "CRPIX2", ext=2) - 1
    centers = wcs.pixel_to_world(4, ref, np.arange(cube.shape[0]))[1]
    assert np.all(centers.separation(cube.meta["exposure FOV center"]) < 1e-8 * u.arcsec)
    wavelength, sky, time = wcs.pixel_to_world(4, 0, 2.5)
    assert_quantity_allclose(wavelength, cube.wcs.pixel_to_world(4, 0, 2)[0])
    midpoint = cube.time[2] + (cube.time[3] - cube.time[2]) / 2
    assert abs(time - midpoint) < 1 * u.ns
    endpoints = wcs.pixel_to_world(4, 0, [2, 3])[1]
    assert_quantity_allclose(sky.Tx, endpoints.Tx.mean(), rtol=0, atol=1e-7 * u.arcsec)
    assert_quantity_allclose(sky.Ty, endpoints.Ty.mean(), rtol=0, atol=1e-7 * u.arcsec)
    asdf.AsdfFile({"wcs": full}).write_to(tmp_path / "raster.asdf")
    with asdf.open(tmp_path / "raster.asdf") as saved:
        np.testing.assert_allclose(saved["wcs"].world_to_pixel(wavelength, sky, time), [4, 0, 2.5, 0], atol=1e-9)


@pytest.mark.parametrize("raster", [66, 67])
def test_raster_gwcs_missing_pointing(raster):
    filename = get_test_filepath(f"data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r{raster:05d}_test.fits")
    cube = read_raster(filename, spectral_windows="C II 1336")["C II 1336"][0]
    wcs = cube.wcs
    # Only step 2 of raster 67 has pointing, so the positions halfway to steps 1 and 3 are NaN.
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


def test_raster_gwcs_time_beside_missing_pointing():
    filename = get_test_filepath("data_gap/iris_l2_20150622_212524_3620104038_raster_t000_r00049_test.fits")
    wcs = read_raster(filename, spectral_windows="C II 1336")["C II 1336"][0].wcs.low_level_wcs
    # Step 7 has no pointing. A rounded time of step 6 can fall just after its midpoint, toward step 7.
    *point, time = wcs.pixel_to_world_values(0, 5, 6)
    rows = wcs.world_to_pixel_values(*point, time + np.linspace(-9e-4, 9e-4, 1001))[1]
    np.testing.assert_allclose(rows, 5)


def test_slit_coverage_nan_longitude(raster_sg_file):
    cube, header, geometry = _raster_inputs(raster_sg_file)
    region = SkyCoord([np.nan, 488, 488, np.nan], [227, 227, 233, 233], unit=u.arcsec, frame=Helioprojective)
    with pytest.raises(ValueError, match="finite sky coordinates"):
        _slit_coverage(header, geometry, cube.exposure_time, region)


def test_slit_coverage_grazing_edge(raster_sg_file):
    cube, header, geometry = _raster_inputs(raster_sg_file)
    plane = _slit_plane(header, geometry, 2)
    scale = np.hypot(geometry[2][2], geometry[3][2])
    for x, y, rows in (
        # One side of the region is almost parallel to the slit edge and crosses the roundoff tolerance at row 24.
        ([0.165, 0.165 + 1e-6 * scale, 0.3, 0.3], [20, 28, 28, 20], range(20, 25)),
        # One side of the region lies on the slit edge and spans exactly row 24, so its ends touch rows 23 and 25.
        ([0.165, 0.3, 0.3, 0.165], [23.5, 23.5, 24.5, 24.5], range(23, 26)),
    ):
        region = SkyCoord(*plane.pixel_to_world_values(x, y), unit=u.deg, frame=Helioprojective)
        coverage = _slit_coverage(header, geometry, cube.exposure_time, region)
        assert np.argwhere(coverage).tolist() == [[2, row] for row in rows]
