import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

import asdf
import astropy.units as u
from astropy.io import fits
from astropy.nddata import StdDevUncertainty
from astropy.table import Table
from astropy.tests.helper import assert_quantity_allclose
from astropy.time import Time

from irispy.constants import SATURATION_LIMIT
from irispy.data.test import get_test_filepath
from irispy.io.spectrograph import _nuv_t_obs_from_source_filenames, read_raster


def test_crop_v34_raster(v34_sg_file):
    cube = read_raster(v34_sg_file, spectral_windows="Mg II k 2796")["Mg II k 2796"][0]
    cutout = cube.crop(cube.wcs.pixel_to_world(3, 8, 1), cube.wcs.pixel_to_world(7, 15, 4))
    np.testing.assert_array_equal(cutout.data, cube.data[1:5, 8:16, 3:8])


def test_raster_fractional_scan(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="C II 1336")["C II 1336"]
    raster = np.array([-1, -0.5, 0, 0.25, 0.5, np.nextafter(1.0, 0), 1, 1.75, 2, 2.5, 3])
    wave, x, y, time = cube.wcs.pixel_to_world_values(1, 24, 0.5, raster)
    np.testing.assert_allclose(wave, cube.spectral_axis[1].to_value(u.nm))
    for coord in (x, y, time):
        np.testing.assert_array_equal(np.isfinite(coord), np.isin(raster, np.arange(cube.shape[0])))
    # The same holds for one step of all scans.
    series = cube[:, 3].wcs.low_level_wcs
    assert np.isnan(series.pixel_to_world_values(1, 24, 0.5)[1:]).all()


def test_pixel_corners_of_a_scan(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="C II 1336")["C II 1336"]
    _, sky, time = cube[1].axis_world_coords(pixel_corners=True)
    steps = np.arange(cube.shape[1] + 1) - 0.5
    rows = np.arange(cube.shape[2] + 1) - 0.5
    _, expected_sky, expected_time = cube.wcs.pixel_to_world(0, rows[None, :], steps[:, None], 1)
    assert (time == expected_time[:, 0]).all()
    assert_quantity_allclose(sky.Tx, expected_sky.Tx, equal_nan=False)
    assert_quantity_allclose(sky.Ty, expected_sky.Ty, equal_nan=False)


def test_rebin_invalid_bins(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="C II 1336")["C II 1336"]
    for window, bins in (
        (cube[:, 3], (-1, 1, 1)),
        (cube, [3, 1, 1, 1] * u.pix),
        (cube, (1, 2, 1, 1)),
        (cube[0], (2, 1, 1)),
    ):
        with pytest.raises(ValueError, match=r"scan|step"):
            window.rebin(bins)
    with pytest.raises(ValueError, match="integer"):
        cube.rebin((1, 1, 1.5, 1))
    with pytest.raises(ValueError, match="divide"):
        cube.rebin((1, 1, 0, 1))
    with pytest.raises(TypeError, match="operation"):
        cube.rebin((1, 1, 2, 1), operation=np.sum)


def test_duplicate_detector_times(raster_sg_file):
    with pytest.raises(ValueError, match=r"r00000_test.fits.*step 0.*r00000_test.fits.*step 0"):
        read_raster([raster_sg_file, raster_sg_file], spectral_windows="C II 1336")


def test_saturated_in_later_scan(tmp_path, raster_sg_files):
    filename = tmp_path / "second.fits"
    with fits.open(raster_sg_files[1]) as second:
        window = second[0].header["TDESC1"]
        second[1].data[3, 0, 7] = SATURATION_LIMIT.value
        second.writeto(filename)
    files = [raster_sg_files[0], filename, raster_sg_files[2]]
    raster = read_raster(files, uncertainty=True)
    # Windows without clipped pixels have no "saturated" entry in their metadata.
    assert [name for name, other in raster.items() if "saturated" in other.meta] == [window]
    cube = raster[window]
    saturated = cube.meta["saturated"]
    assert saturated.sum() == 1
    assert saturated[1, 3, 0, 7]
    assert cube.mask[1, 3, 0, 7]
    assert cube.data[1, 3, 0, 7] == SATURATION_LIMIT.value
    assert np.isfinite(cube.uncertainty.array[1, 3, 0, 7])
    single = read_raster(filename, spectral_windows=window)[window]
    np.testing.assert_array_equal(single.meta["saturated"], saturated[1:2])
    for view in (cube, cube[1], cube[:, 3], cube[1:]):
        flags = view.meta["saturated"]
        np.testing.assert_array_equal(flags, view.data >= SATURATION_LIMIT.value)
        assert np.shares_memory(flags, saturated)
        assert not np.shares_memory(deepcopy(view).meta["saturated"], saturated)


@pytest.mark.parametrize(
    ("window", "photons_per_dn", "readout_noise"), [("Si IV 1403", 4, 3.1), ("Mg II k 2796", 18, 1.2)]
)
def test_raster_uncertainty(raster_sg_file, window, photons_per_dn, readout_noise):
    cube = read_raster(raster_sg_file, spectral_windows=window, uncertainty=True)[window]
    expected = np.sqrt(cube.data.clip(min=0) / photons_per_dn + readout_noise**2)
    np.testing.assert_allclose(cube.uncertainty.array, expected, rtol=1e-5)


def test_pixel_statistics_sliced(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    headers = [fits.getheader(path) for path in raster_sg_files]
    np.testing.assert_array_equal(cube.meta.file_percent_present, [h["PERCENTD"] for h in headers])
    np.testing.assert_array_equal(cube.meta.window_percent_present, [h["TPCTD5"] for h in headers])

    meta = cube[1, :4, :10].rebin((1, 2, 1)).meta
    header = headers[1]
    assert header["TDESC5"] == "Si IV 1403"
    assert meta.file_recorded_pixels == header["DATAVALS"]
    assert meta.file_missing_pixels == header["MISSVALS"]
    assert meta.window_recorded_pixels == header["TDVALS5"]
    assert meta.window_missing_pixels == header["TMISSV5"]
    assert meta.window_percent_present == header["TPCTD5"]


def test_raster_window_cube(raster_sg_files):
    windows = ["Si IV 1403", "Mg II k 2796"]
    rasters = read_raster(raster_sg_files[::-1], spectral_windows=windows, uncertainty=True)
    assert rasters["Si IV 1403"].data.shape == (3, 8, 109, 29)
    for i, filename in enumerate(raster_sg_files):
        reference = read_raster(filename, spectral_windows=windows, uncertainty=True)
        for window in windows:
            cube, scan = rasters[window], reference[window][0]
            assert reference[window].shape == (1, *cube.shape[1:])
            np.testing.assert_array_equal(reference[window][:, 3].data, cube[i : i + 1, 3].data)
            np.testing.assert_array_equal(cube[i].data, scan.data)
            np.testing.assert_array_equal(cube[i].mask, scan.mask)
            assert isinstance(cube[i].uncertainty, StdDevUncertainty)
            np.testing.assert_array_equal(cube[i].uncertainty.array, scan.uncertainty.array)
            assert cube[i].meta.date_start == cube[i].meta.observer_coordinate.obstime == scan.meta.date_start
            assert cube[i].meta.observer_coordinate.obstime.isscalar
            assert cube.meta.observer_coordinate.obstime[i] == scan.meta.date_start
            assert cube[i].meta.fits_header["RASRPT"] == scan.meta.raster_repetition
            assert cube[i].meta["file name"] == Path(filename).name
            assert cube[i].meta.original_meta["DATE_OBS"] == scan.meta["DATE_OBS"]
            assert cube.meta.original_meta["DATE_OBS"][i] == scan.meta["DATE_OBS"]
            assert cube.meta.exposure_time_average[i] == scan.meta.exposure_time_average
            assert_quantity_allclose(cube[i].spectral_axis, scan.spectral_axis)
            assert_quantity_allclose((cube[i].time - scan.time).to(u.s), 0 * u.s, atol=1 * u.ns)

            series = cube[:, 3]
            np.testing.assert_array_equal(series[i].data, scan[3].data)
            assert series.exposure_time[i] == scan.exposure_time[3]
            assert series.meta.observer_radial_velocity[i] == scan.meta.observer_radial_velocity[3]
            wavelength, sky, time = series.wcs.pixel_to_world(5, 23, i)
            expected = scan.wcs.pixel_to_world(5, 23, 3)
            assert_quantity_allclose(wavelength, expected[0])
            assert_quantity_allclose(sky.Tx, expected[1].Tx)
            assert_quantity_allclose(sky.Ty, expected[1].Ty)
            assert abs(time - expected[2]) < 1 * u.ns
            np.testing.assert_allclose(series.wcs.world_to_pixel(wavelength, sky, time), [5, 23, i], atol=1e-9)


@pytest.mark.parametrize("count", [1, 3])
def test_raster_gwcs_between_steps_and_asdf(raster_sg_files, tmp_path, count):
    cube = read_raster(raster_sg_files[:count], spectral_windows="Si IV 1403")["Si IV 1403"]
    raster, step = np.meshgrid(np.arange(count), [0, 2, 2.5, 3, 7])
    world = cube.wcs.pixel_to_world(4, 23, step, raster)
    # The longitude changes almost linearly from step 2 to step 3.
    assert_quantity_allclose(world[1].Tx[2], (world[1].Tx[1] + world[1].Tx[3]) / 2)
    # Any time within 1 ms of an exposure midpoint gives exactly that step, so step 6.25 comes back slightly shifted.
    scan = cube[0].wcs
    assert scan.world_to_pixel(*scan.pixel_to_world(4, 23, 6.25))[2] == pytest.approx(6.25, abs=1e-3)
    # FITS exposure midpoints have more precision than the default ASDF time format.
    path = tmp_path / "rasters.asdf"
    asdf.AsdfFile({"wcs": cube.wcs}).write_to(path)
    with asdf.open(path) as saved:
        assert np.isnan(saved["wcs"].pixel_to_world_values(4, 23, 2.5, 0.5)[1:]).all()
        time = saved["wcs"].pixel_to_world(4, 23, step, raster)[-1]
        assert_quantity_allclose((time - world[-1]).to(u.s), 0 * u.s, atol=1 * u.ns)
        for actual, expected in zip(saved["wcs"].world_to_pixel(*world), (4, 23, step, raster), strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-9)


def test_raster_fits_header_slice_and_deepcopy(raster_sg_files, monkeypatch):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    for window in (cube, cube[:, 3], cube[1:]):
        deepcopy(window).meta.fits_header[0]["TESTCOPY"] = True
        assert "TESTCOPY" not in window.meta.fits_header[0]
    scan = cube[1]
    deepcopy(scan).meta.fits_header["TESTCOPY"] = True
    assert "TESTCOPY" not in scan.meta.fits_header
    # Copying all headers for each scan would make a loop over many scans slow.
    monkeypatch.setattr(fits.Header, "__deepcopy__", lambda *_: pytest.fail("copied a header"))
    assert cube[1].meta.fits_header is cube.meta.fits_header[1]
    assert cube[1][3].meta.fits_header is cube[1, 3].meta.fits_header
    assert cube[:, 3].meta.fits_header[1] is cube.meta.fits_header[1]


def test_raster_grid_mismatch(raster_sg_file):
    # Two cutouts of the same observation retain different numbers of slit rows.
    other = get_test_filepath("data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r00067_test.fits")
    with pytest.raises(ValueError, match=r"r00067_test.fits.*Si IV 1403.*NAXIS2.*110.*109"):
        read_raster([raster_sg_file, other], spectral_windows="Si IV 1403")


def test_raster_window_mismatch(bursts_si_iv_file):
    other = get_test_filepath("mg_features/iris_l2_20130902_182935_4000005156_raster_t000_r00000_mg_features_test.fits")
    with pytest.raises(
        ValueError, match=r"mg_features_test.fits.*spectral window 1 is 'Mg II k 2796', expected 'Si IV 1403'"
    ):
        read_raster([bursts_si_iv_file, other])


def test_raster_observation_mismatch(raster_sg_file, sns_sg_file):
    with pytest.raises(ValueError, match=r"\.fits.*STARTOBS.*expected"):
        read_raster([raster_sg_file, sns_sg_file])


def test_raster_first_scan_without_pointing():
    files = [
        get_test_filepath(f"data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r000{n}_test.fits")
        for n in (66, 67)
    ]
    cube = read_raster(files, spectral_windows="C II 1336")["C II 1336"]
    assert cube[0].mask.all()
    assert cube[0].meta.file_recorded_pixels == 0
    assert cube[0].meta.window_percent_present == 0
    assert np.isfinite(cube.time.jd).all()
    sky = cube.wcs.pixel_to_world(0, 23, 2, [0, 1])[1]
    assert np.isnan(sky.Tx[0])
    _wave, row, step, raster = cube.wcs.world_to_pixel(cube.spectral_axis[0], sky[1], cube.time[:, 2])
    np.testing.assert_allclose(row, [np.nan, 23])
    np.testing.assert_allclose(step, 2)
    np.testing.assert_allclose(raster, [0, 1])
    single = read_raster(files[1], spectral_windows="C II 1336")["C II 1336"][0]
    assert_quantity_allclose(sky.Ty[1], single.wcs.pixel_to_world(0, 23, 2)[1].Ty)


@pytest.mark.parametrize("container", [list, np.array, iter])
def test_read_raster_reordered_and_repeated_windows(sns_sg_file, container):
    # Each name must give the data of its own window, in any order. A window that is requested twice is returned once.
    all_windows = read_raster(sns_sg_file)
    subset = read_raster(sns_sg_file, spectral_windows=container(["Mg II k 2796", "Si IV 1394", "Mg II k 2796"]))
    assert list(subset) == ["Mg II k 2796", "Si IV 1394"]
    assert all(type(key) is str for key in subset)
    for key in subset:
        np.testing.assert_array_equal(subset[key].data, all_windows[key].data)
    assert list(read_raster(sns_sg_file, spectral_windows=2832)) == ["2832"]


def test_window_spectral_axis(sns_sg_file):
    # The windows of the wavelength drift file have CRPIX1 -116, -61 and -243.
    drift = get_test_filepath(
        "wavelength_drift/iris_l2_20140708_114109_3824262996_raster_t000_r00000_wavelength_drift_test.fits"
    )
    for filename in (sns_sg_file, drift):
        with fits.open(filename) as hdulist:
            for index, cube in enumerate(read_raster(filename).values(), start=1):
                header = hdulist[index].header
                assert cube.wcs.low_level_wcs.pixel_shape == cube.data.shape[::-1]
                expected = header["CRVAL1"] + header["CDELT1"] * (np.arange(header["NAXIS1"]) + 1 - header["CRPIX1"])
                (wavelength,) = cube.axis_world_coords_values("em.wl")
                np.testing.assert_allclose(wavelength.to_value(u.AA), expected, rtol=1e-12)


def test_window_meta(sns_sg_file):
    header = fits.getheader(sns_sg_file)
    for window, (cube,) in read_raster(sns_sg_file).items():
        assert cube.meta.fits_header == header
        assert cube.meta.original_meta == header
        assert {key: cube.meta[key] for key in header} == dict(header.items())
        assert cube.meta.spectral_window == window


def test_sns_read_raster(sns_sg_file):
    raster = read_raster(sns_sg_file)
    header = fits.getheader(sns_sg_file)
    assert list(raster) == [header[f"TDESC{i}"] for i in range(1, header["NWIN"] + 1)]
    assert "Si IV 1403" in str(raster)
    si_iv = raster["Si IV 1403"]
    assert si_iv.shape == tuple(si_iv.meta.data_shape) == (1, 187, 40, 29)
    assert si_iv.time[-1, -1].isot in str(si_iv)
    meta = si_iv[0].meta
    assert meta.data_shape.tolist() == [187, 40, 29]
    # The detector, summing and wavelength range are those of the window.
    assert meta.detector == "FUV2"
    assert meta.spectral_summing_factor == 2
    assert raster["Mg II k 2796"].meta.spectral_summing_factor == 1
    assert_quantity_allclose(meta.wavelength_range, (1398.60550787, 1406.03398787) * u.AA)


def test_read_raster_auxiliary_pointing_and_times(raster_sg_file):
    raster = read_raster(raster_sg_file, spectral_windows=["C II 1336", "Mg II k 2796"])
    fuv, nuv = raster["C II 1336"][0], raster["Mg II k 2796"][0]
    with fits.open(raster_sg_file) as hdulist:
        auxiliary, columns = hdulist[-2].data, hdulist[-2].header
        for cube, index in ((fuv, 1), (nuv, 9)):  # the FITS extensions of the two windows
            header = hdulist[index].header
            sky = cube.wcs.pixel_to_world(0, header["CRPIX2"] - 1, np.arange(header["NAXIS3"]))[1]
            assert sky.observer.radius > 1e11 * u.m
            np.testing.assert_allclose(sky.Tx.arcsec, auxiliary[:, columns["XCENIX"]])
            np.testing.assert_allclose(sky.Ty.arcsec, auxiliary[:, columns["YCENIX"]])
    assert fuv.time[0].isot == "2014-03-29T14:09:43.000"
    assert nuv.time[0].isot == "2014-03-29T14:09:42.940"
    assert fuv.meta["FUV start time"][0].isot == "2014-03-29T14:09:39.000"


def test_slit_direction(sns_sg_file, tmp_path):
    # The raster with a roll of 70° has different step and slit scales. The sit-and-stare has no step scale,
    # and in a focus scan CDELT3 is a drift.
    rolled = get_test_filepath("unparsable_card/iris_l2_20140917_050324_3860356063_raster_t000_r00000_test.fits")
    focus = tmp_path / "focus.fits"
    with fits.open(sns_sg_file) as hdulist:
        hdulist[1].header["CDELT3"] = 0.013
        hdulist.writeto(focus)
    for filename, x_scale in [(rolled, "CDELT3"), (sns_sg_file, "CDELT2"), (focus, "CDELT2")]:
        with fits.open(filename) as hdulist:
            cube = read_raster(filename, spectral_windows="C II 1336")["C II 1336"][0]
            header, aux = hdulist[1].header, hdulist[-2]
            steps, rows, _ = cube.shape
            _, sky, _ = cube.wcs.pixel_to_world(0, np.array([[0], [rows - 1]]), np.arange(steps))
            # Measure the slit direction on the tangent plane at the reference row.
            center = cube.wcs.pixel_to_world(0, header["CRPIX2"] - 1, np.arange(steps))[1]
            offset = sky.transform_to(center.skyoffset_frame()).cartesian
            dx, dy = np.diff([offset.y / offset.x, offset.z / offset.x], axis=1)[:, 0] * u.rad.to(u.arcsec) / (rows - 1)
            np.testing.assert_allclose(dx, header[x_scale] * aux.data[:, aux.header["PC3_2IX"]])
            np.testing.assert_allclose(dy, header["CDELT2"] * aux.data[:, aux.header["PC2_2IX"]])


@pytest.mark.parametrize("windows", ["", [], np.array([]), iter(())], ids=["string", "list", "array", "iterator"])
def test_read_raster_empty_window_selection(sns_sg_file, windows):
    with pytest.raises(ValueError, match=r"spectral_windows.*None"):
        read_raster(sns_sg_file, spectral_windows=windows)


@pytest.mark.parametrize("windows", [["C II 1336", "2796"], 2796])
def test_read_raster_missing_spectral_window(sns_sg_file, windows):
    with pytest.raises(ValueError, match=r"Spectral windows \['2796'\] not in .*, which has \['C II 1336', "):
        read_raster(sns_sg_file, spectral_windows=windows)


def test_nuv_times_invalid_source_filename():
    names = ["iris20140329_14093912_nuv.fits", ""]
    planned = Time(["2014-03-29T14:09:39", "2014-03-29T14:09:47"])
    for source in (Table({"NUVfilename": names}), Table({"NUVfilename": names[::-1]})):
        with pytest.raises(ValueError, match=r"scan\.fits: Invalid timestamp in NUV source filenames"):
            _nuv_t_obs_from_source_filenames(source, [8, 8] * u.s, planned, filename="scan.fits")


def test_read_raster_missing_source_row(raster_sg_file, tmp_path):
    filename = tmp_path / "missing_source_row.fits"
    with fits.open(raster_sg_file, memmap=False) as hdulist:
        hdulist[-1].header["TFIELDS"] = 9
        hdulist[-1].data = hdulist[-1].data[:-1]
        hdulist.writeto(filename)

    with pytest.raises(ValueError, match=r"Expected 8 NUV source filename rows.*found 7"):
        read_raster(filename, spectral_windows="Mg II k 2796")


def test_read_raster_missing_nuv_exposure(raster_sg_file, tmp_path, caplog):
    filename = tmp_path / "missing_nuv_exposure.fits"
    with fits.open(raster_sg_file, memmap=False) as hdulist:
        hdulist[-2].data[0, hdulist[-2].header["EXPTIMEN"]] = 0
        hdulist.writeto(filename)
    with caplog.at_level("WARNING", logger="sunpy"):
        cube = read_raster(filename, spectral_windows="Mg II k 2796")["Mg II k 2796"][0]
    assert f"EXPTIMEN is 0 s at row(s) [0] in {filename}" in caplog.text
    assert cube.exposure_time[0] == 0 * u.s
    assert abs((cube.time[0] - cube.meta["FUV start time"][0]).to_value(u.s)) < 1e-6


def test_read_raster_data_gap(caplog):
    # r00066 has no data and r00067 has no NUV exposure (see data_gap/overview.txt).
    # The reader must sort the files by time.
    no_data, no_nuv = (
        get_test_filepath(f"data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r0006{step}_test.fits")
        for step in (6, 7)
    )
    with caplog.at_level("WARNING", logger="sunpy"):
        raster = read_raster([no_nuv, no_data], spectral_windows=["C II 1336", "2832"])

    assert sum(str(no_data) in record.getMessage() for record in caplog.records) == 1
    auxiliary = fits.getdata(no_data, -2)[:, fits.getheader(no_data, -2)["TIME"]]
    times = Time(fits.getheader(no_data)["STARTOBS"]) + auxiliary * u.s
    for window, has_data in [("C II 1336", True), ("2832", False)]:
        empty, after = raster[window]
        assert np.all(empty.mask)
        empty_times = empty.time
        assert_quantity_allclose((empty_times - times).to(u.s), 0 * u.s, atol=1 * u.us)
        assert empty.meta["DATE_OBS"] == times[0].isot < after.meta["DATE_OBS"]
        assert np.all(np.isnan(empty.wcs.low_level_wcs.pixel_to_world_values(0, 0, np.arange(empty.shape[0]))[1:3]))
        assert np.all(np.isnan(empty.meta["exposure FOV center"].Tx))
        assert np.isnan(empty.meta.fov_center.Tx)
        assert np.isnan(empty.meta.roll_angle)
        assert np.all(after.mask) != has_data


def test_read_raster_leap_second(tmp_path, raster_sg_file):
    # The times of eight steps of 20150630_235415_3630104144, which ran over the leap second at the end of June 2015,
    # with the exposure time rounded to 2 s. The expected midpoints are from the names of the Level 1 files.
    fuv = ["0630_23595181", "0630_23595506", "0630_23595800", "0701_00000009"]
    fuv += ["0701_00000325", "0701_00000662", "0701_00000962", "0701_00001284"]
    nuv = ["0630_23595174", "0630_23595499", "0630_23595793", "0701_00000002"]
    nuv += ["0701_00000318", "0701_00000655", "0701_00000955", "0701_00001277"]
    with fits.open(raster_sg_file) as hdulist:
        hdulist[0].header["STARTOBS"] = "2015-06-30T23:54:15.450"
        aux, columns = hdulist[-2].data, hdulist[-2].header
        aux[:, columns["TIME"]] = [335.36, 338.61, 341.55, 343.64, 346.8, 350.17, 353.17, 356.39]
        aux[:, columns["EXPTIMEF"]] = aux[:, columns["EXPTIMEN"]] = 2
        hdulist[-1] = fits.table_to_hdu(Table({"NUVfilename": [f"iris2015{name}_nuv.fits" for name in nuv]}))
        hdulist.writeto(tmp_path / "leap_second.fits")
    raster = read_raster(tmp_path / "leap_second.fits", spectral_windows=["C II 1336", "Mg II k 2796"])
    for window, names in [("C II 1336", fuv), ("Mg II k 2796", nuv)]:
        midpoints = Time.strptime([f"2015{name}" for name in names], "%Y%m%d_%H%M%S%f")
        assert_quantity_allclose((raster[window][0].time - midpoints).to(u.s), 0 * u.s, atol=1 * u.us)
    # The fourth exposure began during the leap second
    assert raster["C II 1336"][0].meta["FUV start time"][3].isot == "2015-06-30T23:59:60.090"


def test_read_raster_unquoted_nan():
    # Files made before June 2018 write a NaN without quotes, such as STEPT_DV = NAN (unparsable_card/overview.txt)
    filename = get_test_filepath("unparsable_card/iris_l2_20140917_050324_3860356063_raster_t000_r00000_test.fits")
    assert np.isnan(read_raster(filename)["C II 1336"][0].meta.step_time_stddev)


def test_read_raster_quoted_nan(tmp_path, raster_sg_files):
    # Files made since June 2018 write a NaN as text, such as DATARMS = 'NaN'. The other scans keep their numbers.
    quoted = shutil.copy(raster_sg_files[0], tmp_path)
    fits.setval(quoted, "DATARMS", value="NaN")
    cube = read_raster([quoted, *raster_sg_files[1:]], spectral_windows="C II 1336")["C II 1336"]
    np.testing.assert_array_equal(np.isnan(cube.meta.file_rms), [True, False, False])


def test_read_raster_v34(v34_sg_file):
    # OBS 3460104433 steps the slit by -2", so solar x decreases along the steps of the file.
    windows = ["C II 1336", "Mg II k 2796"]
    with fits.open(v34_sg_file) as hdulist:
        assert hdulist[0].header["STEPS_AV"] < -0.01
        auxiliary = hdulist[-2]
        x_center = auxiliary.data[:, auxiliary.header["XCENIX"]]
        exposures = [auxiliary.data[:, auxiliary.header[key]] for key in ("EXPTIMEF", "EXPTIMEN")]
        file_data = [np.where(np.isin(hdulist[i].data, [-200, -199]), np.nan, hdulist[i].data) for i in (1, 2)]
        reference_rows = [hdulist[index].header["CRPIX2"] - 1 for index in (1, 2)]
    assert np.all(np.diff(x_center) < 0)

    flipped = read_raster(v34_sg_file, uncertainty=True)
    observed = read_raster(v34_sg_file, uncertainty=True, keep_v34_order=True)
    steps = np.arange(len(x_center))
    for window, data, row, exposure in zip(windows, file_data, reference_rows, exposures, strict=True):
        cube = flipped[window][0]
        np.testing.assert_array_equal(cube.data, data[::-1])
        reference = observed[window][0]
        np.testing.assert_array_equal(reference.data, data)
        np.testing.assert_array_equal(reference.exposure_time.to_value(u.s), exposure)
        np.testing.assert_array_equal(cube.exposure_time, reference.exposure_time[::-1])
        np.testing.assert_array_equal(cube.mask, np.isnan(data[::-1]))
        np.testing.assert_array_equal(cube.uncertainty.array, reference.uncertainty.array[::-1])
        assert np.all(np.diff(cube.time.jd) < 0)
        assert (cube.time == reference.time[::-1]).all()
        for key in ("FUV start time", "exposure FOV center", "observer radial velocity", "orbital phase"):
            assert np.all(cube.meta[key] == reference.meta[key][::-1])
        assert_quantity_allclose(cube.meta["exposure FOV center"].Tx, x_center[::-1] * u.arcsec)
        _, sky, _ = cube.wcs.pixel_to_world(np.zeros(len(steps)), np.full(len(steps), row), steps)
        np.testing.assert_allclose(sky.Tx.deg, x_center[::-1] / 3600)


def test_rebin_metadata(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    rows = cube[:, :, :10].rebin((1, 1, 2, 1))
    assert "slit row" not in rows.meta
    np.testing.assert_array_equal(rows.meta.exposure_mu, cube.meta.exposure_mu)
    np.testing.assert_array_equal(rows.meta.observer_radial_velocity, cube.meta.observer_radial_velocity)


def test_read_raster_progress(raster_sg_files, tmp_path):
    paths = [Path(shutil.copy(file, tmp_path)) for file in raster_sg_files]
    done = []

    def progress(files):
        for file in files:
            yield file
            # Without the file, the read fails if the next one is requested before this one is read.
            file.unlink()
            done.append(file)

    read_raster(paths[::-1], spectral_windows="Si IV 1403", progress=progress)
    assert done == paths
