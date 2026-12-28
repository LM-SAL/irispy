from copy import deepcopy

import numpy as np
import pytest

import asdf
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import StdDevUncertainty
from astropy.tests.helper import assert_quantity_allclose
from astropy.time import Time

from sunpy.coordinates import Helioprojective

from irispy.data.test import get_test_filepath
from irispy.io import spectrograph
from irispy.io.spectrograph import _nuv_t_obs_from_source_filenames, _read_spectrograph_lvl2, read_spectrograph_lvl2
from irispy.utils.constants import BAD_PIXEL_VALUE_SCALED, DN_UNIT, SATURATION_LIMIT


def test_fits_reader_warns_and_skips_a_window_with_invalid_wcs(raster_sg_files, monkeypatch, caplog):
    create_wcs = spectrograph._create_tabular_wcs

    def fail_once(*_args, **_kwargs):
        monkeypatch.setattr(spectrograph, "_create_tabular_wcs", create_wcs)
        msg = "Invalid slit geometry"
        raise ValueError(msg)

    monkeypatch.setattr(spectrograph, "_create_tabular_wcs", fail_once)
    with caplog.at_level("WARNING", logger="sunpy"):
        raster = read_spectrograph_lvl2(raster_sg_files[:2], spectral_windows="C II 1336")
    assert "Skipping window C II 1336" in caplog.text
    assert str(raster_sg_files[0]) in caplog.text
    assert "Invalid slit geometry" in caplog.text
    assert len(raster["C II 1336"]) == 1


def test_raster_reader_propagates_wcs_errors(raster_sg_file, monkeypatch):
    def fail(*_args, **_kwargs):
        msg = "Invalid slit geometry"
        raise ValueError(msg)

    monkeypatch.setattr("irispy.io.spectrograph._slit_geometry", fail)
    with pytest.raises(ValueError, match="Invalid slit geometry"):
        _read_spectrograph_lvl2(raster_sg_file, use_gwcs=True, spectral_windows="C II 1336")


@pytest.mark.parametrize("revert_v34", [False, True])
def test_raster_gwcs_reader(v34_sg_file, revert_v34):
    reference = read_spectrograph_lvl2(v34_sg_file, revert_v34=revert_v34, uncertainty=True)
    raster = _read_spectrograph_lvl2(v34_sg_file, use_gwcs=True, revert_v34=revert_v34, uncertainty=True)
    with fits.open(v34_sg_file) as hdulist:
        auxiliary = hdulist[-2]
        steps = slice(None) if revert_v34 else slice(None, None, -1)
        for window, key in (("C II 1336", "EXPTIMEF"), ("Mg II k 2796", "EXPTIMEN")):
            expected = auxiliary.data[steps, auxiliary.header[key]]
            np.testing.assert_array_equal(raster[window][0].exposure_time.to_value(u.s), expected)
    for window in ("C II 1336", "Mg II k 2796"):
        cube, original = raster[window][0], reference[window][0]
        np.testing.assert_array_equal(cube.data, original.data)
        np.testing.assert_array_equal(cube.mask, original.mask)
        np.testing.assert_array_equal(cube.uncertainty.array, original.uncertainty.array)
        assert cube.extra_coords.is_empty
        assert_quantity_allclose(cube.spectral_axis, original.spectral_axis)
        assert_quantity_allclose((cube.time - original.time).to(u.s), 0 * u.s, atol=1 * u.ns)
        assert cube[1:5][-1].time == cube.time[4]
        start = cube.wcs.pixel_to_world(3, 8, 1)
        end = cube.wcs.pixel_to_world(7, 15, 4)
        cutout = cube.crop(start, end)
        np.testing.assert_array_equal(cutout.data, original.data[1:5, 8:16, 3:8])
        assert (cutout.time == cube.time[1:5]).all()


def test_raster_indices_are_discrete(raster_sg_files):
    cube = _read_spectrograph_lvl2(raster_sg_files, use_gwcs=True, spectral_windows="C II 1336")["C II 1336"]
    raster = np.array([-0.5, 0, 0.25, 0.5, np.nextafter(1.0, 0), 1, 1.75, 2, 2.5])
    wave, x, y, time = cube.wcs.pixel_to_world_values(1, 24, 0.5, raster)
    np.testing.assert_allclose(wave, cube.spectral_axis[1].to_value(u.nm))
    for coord in (x, y, time):
        np.testing.assert_array_equal(np.isfinite(coord), raster == np.floor(raster))
    # A fixed step still spans separate visits.
    series = cube[:, 3].wcs.low_level_wcs
    assert np.isnan(series.pixel_to_world_values(1, 24, 0.5)[1:]).all()


def test_pixel_corners_need_a_single_scan(raster_sg_files):
    cube = _read_spectrograph_lvl2(raster_sg_files, use_gwcs=True, spectral_windows="C II 1336")["C II 1336"]
    # Corners lie between scans. Select a scan to get sky and time at step edges.
    time, y, x, wave = cube.axis_world_coords_values(pixel_corners=True)
    assert np.isnan(time).all()
    assert np.isnan(x).all()
    assert np.isnan(y).all()
    assert np.isfinite(wave).all()
    _, sky, time = cube[1].axis_world_coords(pixel_corners=True)
    steps = np.arange(cube.shape[1] + 1) - 0.5
    rows = np.arange(cube.shape[2] + 1) - 0.5
    _, expected_sky, expected_time = cube.wcs.pixel_to_world(0, rows[None, :], steps[:, None], 1)
    assert (time == expected_time[:, 0]).all()
    assert_quantity_allclose(sky.Tx, expected_sky.Tx, equal_nan=False)
    assert_quantity_allclose(sky.Ty, expected_sky.Ty, equal_nan=False)


def test_rebin_only_within_a_raster(raster_sg_files):
    cube = _read_spectrograph_lvl2(raster_sg_files, use_gwcs=True, spectral_windows="C II 1336")["C II 1336"]
    for window, bins in (
        (cube[:2], (2, 1, 1, 1)),
        (cube[:, 3], (-1, 1, 1)),
        (cube, [3, 1, 1, 1] * u.pix),
    ):
        with pytest.raises(ValueError, match="separate raster scans"):
            window.rebin(bins)
    # After selecting a scan, the first array axis is the step axis.
    expected = cube[0].rebin((2, 1, 1))
    binned = cube.rebin((1, 2, 1, 1))
    pairs = cube.time.reshape(*binned.time.shape, 2)
    assert_quantity_allclose((binned.time - pairs.mean(axis=-1)).to(u.s), 0 * u.s, atol=1 * u.ns)
    np.testing.assert_array_equal(binned.data[0], expected.data)
    np.testing.assert_array_equal(cube[:1].rebin((-1, 2, 1, 1)).data[0], expected.data)


def test_duplicate_detector_times(raster_sg_file):
    with pytest.raises(ValueError, match=r"r00000_test.fits.*step 0.*r00000_test.fits.*step 0"):
        _read_spectrograph_lvl2([raster_sg_file, raster_sg_file], use_gwcs=True, spectral_windows="C II 1336")


def test_saturation_first_appears_in_a_later_scan(raster_sg_files):
    with fits.open(raster_sg_files[1]) as second:
        window = second[0].header["TDESC1"]
        second[1].data[3, 0, 7] = SATURATION_LIMIT.value
        files = [raster_sg_files[0], second, raster_sg_files[2]]
        cube = _read_spectrograph_lvl2(files, use_gwcs=True, spectral_windows=window)[window]
    saturated = cube.meta["saturated"]
    assert saturated.sum() == 1
    assert saturated[1, 3, 0, 7]
    assert cube.mask[1, 3, 0, 7]
    for view in (cube, cube[1], cube[:, 3], cube[1:]):
        flags = view.meta["saturated"]
        np.testing.assert_array_equal(flags, view.data >= SATURATION_LIMIT.value)
        assert np.shares_memory(flags, saturated)
        assert not np.shares_memory(deepcopy(view).meta["saturated"], saturated)

    # A deep copy of one scan should only copy that scan's flags.
    copied = []

    class Flags(np.ndarray):
        def __deepcopy__(self, memo):
            copied.append(self.shape)
            return super().__deepcopy__(memo)

    cube.meta["saturated"] = saturated.view(Flags)
    deepcopy(cube[1])
    assert copied == [cube.shape[1:]]


def test_observer_follows_scan_selection(raster_sg_files):
    cube = _read_spectrograph_lvl2(raster_sg_files, use_gwcs=True, spectral_windows="Si IV 1403")["Si IV 1403"]
    assert cube.meta.observer.obstime.shape == (3,)
    scan = cube[2]
    time = scan.meta.observer.obstime
    assert time.isscalar
    assert time == scan.meta.date_reference


def test_raster_window_cube(raster_sg_files):
    windows = ["Si IV 1403", "Mg II k 2796"]
    rasters = _read_spectrograph_lvl2(raster_sg_files[::-1], use_gwcs=True, spectral_windows=windows, uncertainty=True)
    assert rasters["Si IV 1403"].data.shape == (3, 8, 109, 29)
    for i, filename in enumerate(raster_sg_files):
        reference = _read_spectrograph_lvl2(filename, use_gwcs=True, spectral_windows=windows, uncertainty=True)
        for window in windows:
            cube, scan = rasters[window], reference[window][0]
            assert reference[window].shape == (1, *cube.shape[1:])
            np.testing.assert_array_equal(reference[window][:, 3].data, cube[i : i + 1, 3].data)
            np.testing.assert_array_equal(cube[i].data, scan.data)
            np.testing.assert_array_equal(cube[i].mask, scan.mask)
            np.testing.assert_array_equal(cube[i].uncertainty.array, scan.uncertainty.array)
            assert cube[i].meta.date_reference == scan.meta.date_reference
            assert cube[i].meta.fits_header["RASRPT"] == scan.meta.raster_repetition
            assert cube[i].meta.original_meta["DATE_OBS"] == scan.meta["DATE_OBS"]
            assert cube.meta.original_meta["DATE_OBS"][i] == scan.meta["DATE_OBS"]
            assert cube.meta.exposure_time[i] == scan.meta.exposure_time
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
def test_saved_raster_cube_times(raster_sg_files, tmp_path, count):
    raster_sg_files = raster_sg_files[:count]
    cube = _read_spectrograph_lvl2(raster_sg_files, use_gwcs=True, spectral_windows="Si IV 1403")["Si IV 1403"]
    # FITS exposure midpoints have more precision than the default ASDF time format.
    raster, step = np.meshgrid(np.arange(count), [0, 2.5, 7])
    world = cube.wcs.pixel_to_world(4, 23, step, raster)
    path = tmp_path / "rasters.asdf"
    asdf.AsdfFile({"wcs": cube.wcs}).write_to(path)
    with asdf.open(path) as saved:
        assert np.isnan(saved["wcs"].pixel_to_world_values(4, 23, 2.5, 0.5)[1:]).all()
        time = saved["wcs"].pixel_to_world(4, 23, step, raster)[-1]
        assert_quantity_allclose((time - world[-1]).to(u.s), 0 * u.s, atol=1 * u.ns)
        for actual, expected in zip(saved["wcs"].world_to_pixel(*world), (4, 23, step, raster), strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-9)


def test_indexing_a_raster_shares_the_headers(raster_sg_files, monkeypatch):
    cube = _read_spectrograph_lvl2(raster_sg_files, use_gwcs=True, spectral_windows="Si IV 1403")["Si IV 1403"]
    # Copying every header for each scan makes iteration quadratic.
    monkeypatch.setattr(fits.Header, "__deepcopy__", lambda *_: pytest.fail("copied a header"))
    assert cube[1].meta.fits_header is cube.meta.fits_header[1]
    assert cube[1][3].meta.fits_header is cube[1, 3].meta.fits_header
    assert cube[:, 3].meta.fits_header[1] is cube.meta.fits_header[1]


def test_deepcopy_keeps_raster_headers_independent(raster_sg_files):
    cube = _read_spectrograph_lvl2(raster_sg_files, use_gwcs=True, spectral_windows="Si IV 1403")["Si IV 1403"]
    for window in (cube, cube[:, 3], cube[1:]):
        duplicate = deepcopy(window)
        duplicate.meta.fits_header[0]["TESTCOPY"] = True
        assert "TESTCOPY" not in window.meta.fits_header[0]
    scan = cube[1]
    deepcopy(scan).meta.fits_header["TESTCOPY"] = True
    assert "TESTCOPY" not in scan.meta.fits_header


def test_raster_grid_mismatch(raster_sg_file):
    # Two cutouts of the same observation retain different numbers of slit rows.
    other = get_test_filepath("data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r00067_test.fits")
    with pytest.raises(ValueError, match=r"r00067_test.fits.*Si IV 1403.*NAXIS2.*110.*109"):
        _read_spectrograph_lvl2([raster_sg_file, other], use_gwcs=True, spectral_windows="Si IV 1403")


def test_raster_window_mismatch(bursts_si_iv_file):
    other = get_test_filepath("mg_features/iris_l2_20130902_182935_4000005156_raster_t000_r00000_mg_features_test.fits")
    with pytest.raises(
        ValueError, match=r"mg_features_test.fits.*spectral window 1 is 'Mg II k 2796', expected 'Si IV 1403'"
    ):
        _read_spectrograph_lvl2([bursts_si_iv_file, other], use_gwcs=True)


def test_raster_observation_mismatch(raster_sg_file, sns_sg_file):
    with pytest.raises(ValueError, match=r"\.fits.*STARTOBS.*expected"):
        _read_spectrograph_lvl2([raster_sg_file, sns_sg_file], use_gwcs=True)


def test_raster_cube_starts_with_missing_pointing():
    files = [
        get_test_filepath(f"data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r000{n}_test.fits")
        for n in (66, 67)
    ]
    cube = _read_spectrograph_lvl2(files, use_gwcs=True, spectral_windows="C II 1336")["C II 1336"]
    assert cube[0].mask.all()
    assert np.isfinite(cube.time.jd).all()
    sky = cube.wcs.pixel_to_world(0, 23, 2, [0, 1])[1]
    assert np.isnan(sky.Tx[0])
    _wave, row, step, raster = cube.wcs.world_to_pixel(cube.spectral_axis[0], sky[1], cube.time[:, 2])
    np.testing.assert_allclose(row, [np.nan, 23])
    np.testing.assert_allclose(step, 2)
    np.testing.assert_allclose(raster, [0, 1])
    single = _read_spectrograph_lvl2(files[1], use_gwcs=True, spectral_windows="C II 1336")["C II 1336"][0]
    assert_quantity_allclose(sky.Ty[1], single.wcs.pixel_to_world(0, 23, 2)[1].Ty)


@pytest.mark.parametrize("container", [list, np.array])
def test_spectral_windows_order_read_spectrograph_lvl2(sns_sg_file, container):
    # Requesting windows in an order different from the file order must not swap the data.
    all_windows = read_spectrograph_lvl2(sns_sg_file)
    subset = read_spectrograph_lvl2(sns_sg_file, spectral_windows=container(["Mg II k 2796", "Si IV 1394"]))
    assert set(subset) == {"Mg II k 2796", "Si IV 1394"}
    for key in subset:
        np.testing.assert_array_equal(subset[key][0].data, all_windows[key][0].data)


def test_each_window_has_the_spectral_axis_of_its_header(sns_sg_file):
    # The windows of a file share one built WCS, each with its own wavelength axis; the windows of the
    # wavelength drift file have CRPIX1 -116, -61 and -243
    drift = get_test_filepath(
        "wavelength_drift/iris_l2_20140708_114109_3824262996_raster_t000_r00000_wavelength_drift_test.fits"
    )
    for filename in (sns_sg_file, drift):
        with fits.open(filename) as hdulist:
            for index, (cube,) in enumerate(read_spectrograph_lvl2(filename).values(), start=1):
                header = hdulist[index].header
                assert cube.wcs.pixel_shape == cube.data.shape[::-1]
                expected = header["CRVAL1"] + header["CDELT1"] * (np.arange(header["NAXIS1"]) + 1 - header["CRPIX1"])
                (wavelength,) = cube.axis_world_coords_values("em.wl")
                np.testing.assert_allclose(wavelength.to_value(u.AA), expected, rtol=1e-12)


def test_each_window_meta_is_of_the_primary_header(sns_sg_file):
    with fits.open(sns_sg_file) as hdulist:
        header = hdulist[0].header
        for window, (cube,) in read_spectrograph_lvl2(hdulist).items():
            assert cube.meta.fits_header is header
            assert cube.meta.original_meta == header  # a read-only view of it, made anew at each access
            assert {key: cube.meta[key] for key in header} == dict(header.items())
            assert cube.meta.spectral_window == window


def test_read_spectrograph_orders_files_by_date_obs(raster_sg_files):
    ordered = read_spectrograph_lvl2(raster_sg_files, spectral_windows="C II 1336")["C II 1336"]
    unordered = read_spectrograph_lvl2(raster_sg_files[::-1], spectral_windows="C II 1336")["C II 1336"]
    assert [cube.meta["DATE_OBS"] for cube in unordered] == sorted(cube.meta["DATE_OBS"] for cube in ordered)
    for cube, reference in zip(unordered, ordered, strict=True):
        np.testing.assert_array_equal(cube.data, reference.data)
        assert cube._fits_wcs.dateobs == reference._fits_wcs.dateobs


def test_sns_read_spectrograph_lvl2(sns_sg_file):
    raster_collection = read_spectrograph_lvl2(sns_sg_file)
    assert list(raster_collection.keys()) == [
        "C II 1336",
        "Fe XII 1349",
        "O I 1356",
        "Si IV 1394",
        "Si IV 1403",
        "2832",
        "2814",
        "Mg II k 2796",
    ]
    assert {type(key) for key in raster_collection} == {str}
    # Simple repr check
    assert str(raster_collection)
    # No metadata is expected on the collection
    assert raster_collection.meta is None

    si_iv = raster_collection["Si IV 1403"]
    # Simple repr check
    assert str(si_iv)
    # The sequence of the test data is only 1 long
    assert len(si_iv) == 1
    # The primary FITS header is attached to the sequence
    assert si_iv.meta is not None
    # Meta is attached one level down to the individual cube for now.
    assert si_iv[0].meta is not None
    meta = si_iv[0].meta
    assert si_iv[0].data.shape == (187, 40, 29)  # (lambda, y, x)
    assert np.all(si_iv[0].data.shape == meta.data_shape)
    # Meta is a dict with the FITS header keys and also provides
    # helper functions for specific values
    assert meta["TELESCOP"] == "IRIS" == meta.observatory
    assert meta["INSTRUME"] == "SPEC" == meta.instrument
    assert meta.detector == "FUV2"
    assert meta.spectral_band == "FUV"
    assert meta.automatic_exposure_control_enabled is True
    assert meta.date_end.isot == "2021-09-05T05:07:27.400"
    assert meta.date_reference.isot == "2021-09-05T00:18:33.810"
    assert meta.date_start.isot == "2021-09-05T00:18:33.810"
    assert_quantity_allclose(meta.distance_to_sun, 1.00827638 * u.AU)
    assert meta.exposure_control_triggers_in_observation == 0
    assert meta.exposure_control_triggers_in_raster == 0
    assert len(meta.fits_header) == 380 == (len(meta.keys()) + 13)  # History is missing
    assert meta.fov_center == SkyCoord(
        Tx=meta.get("XCEN"),
        Ty=meta.get("YCEN"),
        unit=u.arcsec,
        frame=Helioprojective,
        observer="earth",
        obstime=meta.date_reference,
    )
    assert meta.key_comments == {}
    assert meta.number_of_unique_raster_positions == 1
    assert meta.number_of_raster_positions == 1
    assert meta.observation_includes_saa is True
    assert meta.observatory_at_high_latitude is False
    assert meta.observing_campaign_start.isot == "2021-09-05T00:18:33.640"
    assert meta.observing_mode_description == "Medium sit-and-stare 0.3x60 1s  C II   Si IV   Mg II h/k   Mg II w s"
    assert meta.observing_mode_id == 3620258102
    assert meta.processing_level == 2
    assert meta.raster_fov_width_x == 0.16635 * u.arcsec
    assert meta.raster_fov_width_y == 66.54 * u.arcsec
    assert meta.satellite_rotation == 8.09432e-05 * u.deg
    assert meta.spatial_summing_factor == 1
    assert_quantity_allclose(meta.spectral_range, (1398.60550787, 1406.03398787) * u.angstrom)
    assert meta.spectral_summing_factor == 2
    assert meta.tracking_mode_enabled is False


def test_raster_all_files_read_spectrograph_lvl2(raster_sg_files):
    raster_collection = read_spectrograph_lvl2(raster_sg_files)
    assert list(raster_collection.keys()) == [
        "C II 1336",
        "1343",
        "Fe XII 1349",
        "O I 1356",
        "Si IV 1403",
        "2832",
        "2826",
        "2814",
        "Mg II k 2796",
    ]
    # Simple repr check
    assert str(raster_collection)
    # No metadata is expected on the collection
    assert raster_collection.meta is None

    si_iv = raster_collection["Si IV 1403"]
    # Simple repr check
    assert str(si_iv)
    # One raster per file.
    assert len(si_iv) == len(raster_sg_files)
    # The primary FITS header is attached to the sequence
    assert si_iv.meta is not None
    # Meta is attached one level down to the individual cube for now.
    assert si_iv[0].meta is not None
    meta = si_iv[0].meta
    assert si_iv[0].data.shape == (8, 109, 29)  # (lambda, y, x)
    assert np.all(si_iv[0].data.shape == meta.data_shape)
    # Meta is a dict with the FITS header keys and also provides
    # helper functions for specific values
    assert meta["TELESCOP"] == "IRIS" == meta.observatory
    assert meta["INSTRUME"] == "SPEC" == meta.instrument
    assert meta.detector == "FUV2"
    assert meta.spectral_band == "FUV"
    assert meta.automatic_exposure_control_enabled is True
    assert meta.date_end.isot == "2014-03-29T14:10:44.500"
    assert meta.date_reference.isot == "2014-03-29T14:09:39.000"
    assert meta.date_start.isot == "2014-03-29T14:09:39.000"
    assert_quantity_allclose(meta.distance_to_sun, 0.99849015 * u.AU)
    assert meta.exposure_control_triggers_in_observation == 526
    assert meta.exposure_control_triggers_in_raster == 0
    assert len(meta.fits_header) == 412 == (len(meta.keys()) + 12)  # History is missing
    assert meta.fov_center == SkyCoord(
        Tx=meta.get("XCEN"),
        Ty=meta.get("YCEN"),
        unit=u.arcsec,
        frame=Helioprojective,
        observer="earth",
        obstime=meta.date_reference,
    )
    assert meta.key_comments == {}
    assert meta.number_of_unique_raster_positions == 8
    assert meta.number_of_raster_positions == 180
    assert meta.observation_includes_saa is True
    assert meta.observatory_at_high_latitude is False
    assert meta.observing_campaign_start.isot == "2014-03-29T14:09:38.830"
    assert meta.observing_mode_description == "Very large coarse 8-step raster 14x175 8s  Si IV   Mg II h/k   Mg II"
    assert meta.observing_mode_id == 3860258481
    assert meta.processing_level == 2
    assert meta.raster_fov_width_x == 13.9680814743 * u.arcsec
    assert meta.raster_fov_width_y == 181.987 * u.arcsec
    assert meta.satellite_rotation == -0.000540529 * u.deg
    assert meta.spatial_summing_factor == 1
    assert_quantity_allclose(meta.spectral_range, (1398.63094787, 1405.95766787) * u.angstrom)
    assert meta.spectral_summing_factor == 2
    assert meta.tracking_mode_enabled is False


def test_read_spectrograph_lvl2_uses_auxiliary_pointing(raster_sg_file):
    windows = ["C II 1336", "Mg II k 2796"]
    raster = read_spectrograph_lvl2(raster_sg_file, spectral_windows=windows)

    with fits.open(raster_sg_file) as hdulist:
        window_indices = {hdulist[0].header[f"TDESC{i}"]: i for i in range(1, hdulist[0].header["NWIN"] + 1)}
        auxiliary_hdu = hdulist[-2]
        expected_longitude = auxiliary_hdu.data[:, auxiliary_hdu.header["XCENIX"]] / 3600
        expected_latitude = auxiliary_hdu.data[:, auxiliary_hdu.header["YCENIX"]] / 3600
        for window in windows:
            header = hdulist[window_indices[window]].header
            step_pixels = np.arange(header["NAXIS3"])
            _, latitude, longitude = raster[window][0].wcs.pixel_to_world_values(
                np.full_like(step_pixels, header["CRPIX1"] - 1, dtype=float),
                np.full_like(step_pixels, header["CRPIX2"] - 1, dtype=float),
                step_pixels,
            )
            assert list(raster[window][0]._fits_wcs.ctype)[1:] == ["HPLT-TAB", "HPLN-TAB"]
            assert raster[window][0]._fits_wcs.aux.dsun_obs > 1e11
            np.testing.assert_allclose(latitude, expected_latitude)
            np.testing.assert_allclose(longitude, expected_longitude)

    fuv_time = raster[windows[0]][0].axis_world_coords("time", wcs=raster[windows[0]][0].extra_coords)[0]
    nuv_time = raster[windows[1]][0].axis_world_coords("time", wcs=raster[windows[1]][0].extra_coords)[0]
    assert fuv_time[0].isot == "2014-03-29T14:09:43.000"
    assert nuv_time[0].isot == "2014-03-29T14:09:42.940"
    assert raster[windows[0]][0].meta["auxiliary times"][0].isot == "2014-03-29T14:09:39.000"


def test_slit_direction_follows_each_exposure(sns_sg_file):
    # The 70-degree raster has unequal step and slit scales. The sit-and-stare has no step scale.
    rolled = get_test_filepath("unparsable_card/iris_l2_20140917_050324_3860356063_raster_t000_r00000_test.fits")
    for filename, x_scale in [(rolled, "CDELT3"), (sns_sg_file, "CDELT2")]:
        with fits.open(filename) as hdulist:
            cube = read_spectrograph_lvl2(hdulist, spectral_windows="C II 1336")["C II 1336"][0]
            header, aux = hdulist[1].header, hdulist[-2]
            steps, rows, _ = cube.shape
            _, sky = cube.wcs.pixel_to_world(0, np.array([[0], [rows - 1]]), np.arange(steps))
            dx = (sky.Tx[1] - sky.Tx[0]).to_value(u.arcsec) / (rows - 1)
            dy = (sky.Ty[1] - sky.Ty[0]).to_value(u.arcsec) / (rows - 1)
            np.testing.assert_allclose(dx, header[x_scale] * aux.data[:, aux.header["PC3_2IX"]])
            np.testing.assert_allclose(dy, header["CDELT2"] * aux.data[:, aux.header["PC2_2IX"]])


def test_read_spectrograph_lvl2_reports_missing_spectral_window(sns_sg_file):
    with pytest.raises(ValueError, match=r"Spectral windows \['NOPE'\] not in .*, which has \['C II 1336', "):
        read_spectrograph_lvl2(sns_sg_file, spectral_windows=["C II 1336", "NOPE"])


def test_read_spectrograph_lvl2_reads_a_repeated_window_once(sns_sg_file):
    raster = read_spectrograph_lvl2(sns_sg_file, spectral_windows=["C II 1336", "Si IV 1394", "C II 1336"])
    assert list(raster) == ["C II 1336", "Si IV 1394"]
    assert len(raster["C II 1336"]) == 1


def test_nuv_times_reject_invalid_source_filename(raster_sg_file):
    with fits.open(raster_sg_file) as hdulist:
        source_data = hdulist[-1].data.copy()
        exposure_times = hdulist[-2].data[:, hdulist[-2].header["EXPTIMEN"]] * u.s
        auxiliary_times = Time(np.arange(len(exposure_times)), format="unix")
    source_data["NUVfilename"][0] = ""

    with pytest.raises(ValueError, match="Invalid timestamp in NUV source filenames"):
        _nuv_t_obs_from_source_filenames(source_data, exposure_times, auxiliary_times, filename=raster_sg_file)


def test_read_spectrograph_requires_one_source_row_per_step(raster_sg_file, tmp_path):
    filename = tmp_path / "missing_source_row.fits"
    with fits.open(raster_sg_file, memmap=False) as hdulist:
        hdulist[-1].header["TFIELDS"] = 9
        hdulist[-1].data = hdulist[-1].data[:-1]
        hdulist.writeto(filename)

    with pytest.raises(ValueError, match=r"Expected 8 NUV source filename rows.*found 7"):
        read_spectrograph_lvl2(filename, spectral_windows="Mg II k 2796")


def test_read_spectrograph_retains_missing_nuv_exposure(raster_sg_file, tmp_path, caplog):
    filename = tmp_path / "missing_nuv_exposure.fits"
    with fits.open(raster_sg_file, memmap=False) as hdulist:
        hdulist[-2].data[0, hdulist[-2].header["EXPTIMEN"]] = 0
        window_index = next(
            i for i in range(1, hdulist[0].header["NWIN"] + 1) if hdulist[0].header[f"TDESC{i}"] == "Mg II k 2796"
        )
        hdulist[window_index].data[0] = BAD_PIXEL_VALUE_SCALED
        hdulist.writeto(filename)

    with caplog.at_level("WARNING", logger="sunpy"):
        raster = read_spectrograph_lvl2(filename, spectral_windows="Mg II k 2796")

    cube = raster["Mg II k 2796"][0]
    times = cube.axis_world_coords("time", wcs=cube.extra_coords)[0]
    assert str(filename) in caplog.text
    assert "EXPTIMEN is 0 s at row(s) [0]" in caplog.text
    assert cube.meta["exposure time"][0] == 0 * u.s
    assert np.all(cube.mask[0])
    assert not np.all(cube.mask[1])
    assert abs((times[0] - cube.meta["auxiliary times"][0]).to_value(u.s)) < 1e-6


def test_read_spectrograph_reads_files_with_no_data_or_no_nuv_exposure(caplog):
    # Real files of a data gap, r00066 with no data and r00067 with no NUV exposure (see data_gap/overview.txt).
    # Given in reverse, the file with no data is ordered first.
    no_data, no_nuv = (
        get_test_filepath(f"data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r0006{step}_test.fits")
        for step in (6, 7)
    )
    with caplog.at_level("WARNING", logger="sunpy"):
        raster = read_spectrograph_lvl2([no_nuv, no_data], spectral_windows=["C II 1336", "2832"])

    assert sum(str(no_data) in record.getMessage() for record in caplog.records) == 1
    auxiliary = fits.getdata(no_data, -2)[:, fits.getheader(no_data, -2)["TIME"]]
    times = Time(fits.getheader(no_data)["STARTOBS"]) + auxiliary * u.s
    for window, has_data in [("C II 1336", True), ("2832", False)]:
        empty, after = raster[window]
        assert np.all(empty.mask)
        empty_times = empty.axis_world_coords("time", wcs=empty.extra_coords)[0]
        assert_quantity_allclose((empty_times - times).to(u.s), 0 * u.s, atol=1 * u.us)
        assert empty.meta["DATE_OBS"] == times[0].isot < after.meta["DATE_OBS"]
        assert np.all(np.isnan(empty.wcs.pixel_to_world_values(0, 0, np.arange(empty.shape[0]))[1:]))
        assert np.all(np.isnan(empty.meta["exposure FOV center"].Tx))
        assert np.isnan(empty.meta.fov_center.Tx)
        assert np.isnan(empty.meta.satellite_rotation)
        assert np.all(after.mask) != has_data


def test_read_spectrograph_reads_an_unquoted_nan():
    # STEPT_DV = NAN, as files made before June 2018 write a NaN (see unparsable_card/overview.txt)
    filename = get_test_filepath("unparsable_card/iris_l2_20140917_050324_3860356063_raster_t000_r00000_test.fits")
    assert read_spectrograph_lvl2(filename)["C II 1336"][0].meta.step_time_stddev == "NAN"


def test_read_spectrograph_flips_v34_mask_uncertainty_and_meta(raster_sg_file, tmp_path):
    # STEPS_AV < -0.01 marks a V34 raster, which is read flipped along the step axis
    filename = tmp_path / "v34.fits"
    windows = ["C II 1336", "Mg II k 2796"]
    with fits.open(raster_sg_file, memmap=False) as hdulist:
        hdulist[0].header["STEPS_AV"] = -hdulist[0].header["STEPS_AV"]
        names = [hdulist[0].header[f"TDESC{i}"] for i in range(1, hdulist[0].header["NWIN"] + 1)]
        for window in windows:
            hdulist[names.index(window) + 1].data[0] = BAD_PIXEL_VALUE_SCALED
        hdulist.writeto(filename)

    flipped = read_spectrograph_lvl2(filename, spectral_windows=windows, uncertainty=True)
    original = read_spectrograph_lvl2(filename, spectral_windows=windows, uncertainty=True, revert_v34=True)
    for window in windows:
        cube, reference = flipped[window][0], original[window][0]
        np.testing.assert_array_equal(cube.data, reference.data[::-1])
        np.testing.assert_array_equal(cube.mask, cube.data == BAD_PIXEL_VALUE_SCALED)
        assert np.all(cube.mask[-1])
        assert not np.all(cube.mask[0])
        np.testing.assert_array_equal(cube.uncertainty.array, reference.uncertainty.array[::-1])
        times = cube.axis_world_coords("time", wcs=cube.extra_coords)[0]
        reference_times = reference.axis_world_coords("time", wcs=reference.extra_coords)[0]
        np.testing.assert_array_equal(times.jd, reference_times[::-1].jd)
        np.testing.assert_array_equal(cube.meta["auxiliary times"].jd, reference.meta["auxiliary times"][::-1].jd)
        for key in ("exposure time", "observer radial velocity", "orbital phase"):
            np.testing.assert_array_equal(cube.meta[key], reference.meta[key][::-1])
        center, reference_center = cube.meta["exposure FOV center"], reference.meta["exposure FOV center"][::-1]
        np.testing.assert_array_equal(center.Tx, reference_center.Tx)
        np.testing.assert_array_equal(center.Ty, reference_center.Ty)


def test_read_spectrograph_flips_a_real_v34_raster(v34_sg_file):
    # OBS 3460104433 steps the slit by -2": solar x falls along the file's steps and rises along the cube's
    windows = ["C II 1336", "Mg II k 2796"]
    with fits.open(v34_sg_file) as hdulist:
        assert hdulist[0].header["STEPS_AV"] < -0.01
        auxiliary = hdulist[-2]
        x_center = auxiliary.data[:, auxiliary.header["XCENIX"]]
        file_data = [hdulist[index].data for index in (1, 2)]
        reference_rows = [hdulist[index].header["CRPIX2"] - 1 for index in (1, 2)]
    assert np.all(np.diff(x_center) < 0)

    flipped = read_spectrograph_lvl2(v34_sg_file, spectral_windows=windows)
    reverted = read_spectrograph_lvl2(v34_sg_file, spectral_windows=windows, revert_v34=True)
    steps = np.arange(len(x_center))
    for window, data, row in zip(windows, file_data, reference_rows, strict=True):
        cube = flipped[window][0]
        np.testing.assert_array_equal(cube.data, data[::-1])
        np.testing.assert_array_equal(reverted[window][0].data, data)
        times = cube.axis_world_coords("time", wcs=cube.extra_coords)[0]
        assert np.all(np.diff(times.jd) < 0)
        assert_quantity_allclose(cube.meta["exposure FOV center"].Tx, x_center[::-1] * u.arcsec)
        _, _, longitude = cube.wcs.pixel_to_world_values(np.zeros(len(steps)), np.full(len(steps), row), steps)
        np.testing.assert_allclose(longitude, x_center[::-1] / 3600)


def test_raster_wcs_steps_have_no_index_vector(raster_sg_file):
    # wcslib searches a -TAB index vector linearly, so a 1..N step index made each lookup O(step)
    cube = read_spectrograph_lvl2(raster_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    assert "PS3_2" not in cube._fits_wcs.to_header()

    steps = np.array([0, 0.5, 1, 6.25, 7])
    world = cube.wcs.pixel_to_world_values(np.zeros(5), np.full(5, 50.0), steps)
    np.testing.assert_allclose(world[2][1], (world[2][0] + world[2][2]) / 2)
    np.testing.assert_allclose(cube.wcs.world_to_pixel_values(*world)[2], steps, atol=1e-6)


def test_read_spectrograph_memmap_has_no_uncertainty(raster_sg_file):
    # memmap data are unscaled integers, so no uncertainty is computed from them
    memmap = read_spectrograph_lvl2(raster_sg_file, spectral_windows="C II 1336", memmap=True, uncertainty=True)
    assert memmap["C II 1336"][0].uncertainty is None
    scaled = read_spectrograph_lvl2(raster_sg_file, spectral_windows="C II 1336", uncertainty=True)
    assert scaled["C II 1336"][0].uncertainty is not None


@pytest.mark.parametrize("memmap", [False, True])
def test_read_spectrograph_masks_both_fill_values(tmp_path, sns_sg_file, memmap):
    filename = tmp_path / "raster_fill.fits"
    with fits.open(sns_sg_file, memmap=False) as hdulist:
        data = np.full(hdulist[1].data.shape, 7.0)
        data.flat[:4] = [-200, -199, -198, 7]
        expected_mask = np.isin(data, [-200, -199])
        hdulist[1].data = data
        hdulist[1].scale("int16", bscale=0.25, bzero=7992)
        raw = hdulist[1].data.copy()
        hdulist.writeto(filename)

    cube = read_spectrograph_lvl2(filename, spectral_windows="C II 1336", memmap=memmap)["C II 1336"].data[0]

    np.testing.assert_array_equal(cube.mask, expected_mask)
    if memmap:
        np.testing.assert_array_equal(cube.data, raw)


def test_read_spectrograph_uncertainty_is_a_standard_deviation(raster_sg_file):
    # A bare array would be stored as an UnknownUncertainty (issue #57).
    cube = read_spectrograph_lvl2(raster_sg_file, spectral_windows="C II 1336", uncertainty=True)["C II 1336"][0]
    assert isinstance(cube.uncertainty, StdDevUncertainty)
    assert cube.uncertainty.array.shape == cube.data.shape


def test_memmap_records_the_window_scaling():
    # memmap=True keeps the FITS integers, so the window's BSCALE and BZERO go in the metadata
    filename = get_test_filepath(
        "wavelength_drift/iris_l2_20140708_114109_3824262996_raster_t000_r00000_wavelength_drift_test.fits"
    )
    cube = read_spectrograph_lvl2(filename, memmap=True, spectral_windows="Mg II k 2796")["Mg II k 2796"].data[0]
    assert np.issubdtype(cube.data.dtype, np.integer)
    with fits.open(filename) as hdulist:
        header = hdulist[3].header
    assert (cube.meta["BSCALE"], cube.meta["BZERO"]) == (header["BSCALE"], header["BZERO"])


@pytest.mark.parametrize(("window", "band"), [("O I 1356", "FUV"), ("Mg II k 2796", "NUV")])
def test_memmap_unit_is_unscaled(window, band, raster_sg_file):
    filename = get_test_filepath(
        "wavelength_drift/iris_l2_20140708_114109_3824262996_raster_t000_r00000_wavelength_drift_test.fits"
    )
    assert read_spectrograph_lvl2(filename, memmap=True)[window][0].unit == DN_UNIT[f"{band}_UNSCALED"]
    assert read_spectrograph_lvl2(filename)[window][0].unit == DN_UNIT[band]
    # Float data hold DN already
    assert read_spectrograph_lvl2(raster_sg_file, memmap=True)["C II 1336"][0].unit == DN_UNIT["FUV"]


def test_unscaled_opened_file_needs_memmap():
    filename = get_test_filepath(
        "wavelength_drift/iris_l2_20140708_114109_3824262996_raster_t000_r00000_wavelength_drift_test.fits"
    )
    with fits.open(filename, do_not_scale_image_data=True) as hdulist:
        with pytest.raises(ValueError, match="needs memmap=True"):
            read_spectrograph_lvl2(hdulist, spectral_windows="Mg II k 2796")
        cube = read_spectrograph_lvl2(hdulist, spectral_windows="Mg II k 2796", memmap=True)["Mg II k 2796"][0]
    assert cube.unit == DN_UNIT["NUV_UNSCALED"]


def test_rebin_keeps_only_metadata_for_the_remaining_samples(raster_sg_files):
    cube = _read_spectrograph_lvl2(raster_sg_files, use_gwcs=True, spectral_windows="Si IV 1403")["Si IV 1403"]
    steps = cube.rebin((1, 2, 1, 1))
    for binned in (steps, steps[1, 2]):
        assert binned.meta.exposure_mu is None
        assert binned.meta.observer_radial_velocity is None
        assert not {"auxiliary times", "exposure time", "orbital phase", "slit geometry"}.intersection(binned.meta)
    np.testing.assert_array_equal(steps.meta["EXPTIME"], cube.meta["EXPTIME"])
    rows = cube[:, :, :10].rebin((1, 1, 2, 1))
    assert "slit row" not in rows.meta
    np.testing.assert_array_equal(rows.meta.exposure_mu, cube.meta.exposure_mu)
    np.testing.assert_array_equal(rows.meta.observer_radial_velocity, cube.meta.observer_radial_velocity)


def test_rebin_drops_saturation_flags(sns_sg_file):
    with fits.open(sns_sg_file, memmap=False) as hdul:
        window = hdul[0].header["TDESC1"]
        hdul[1].data.flat[7] = SATURATION_LIMIT.value
        cube = _read_spectrograph_lvl2(hdul, use_gwcs=True, spectral_windows=window)[window]
    binned = cube.rebin((1, 1, 2, 1))
    assert "saturated" not in binned.meta
    assert cube.rebin((1, 1, 1, 1)).meta["saturated"].flat[7]
    assert cube.meta["saturated"].flat[7]


def test_read_spectrograph_masks_clipped_pixels(tmp_path, sns_sg_file):
    with fits.open(sns_sg_file) as hdul:
        window = hdul[0].header["TDESC1"]
        data = hdul[1].data.astype("float32")
        data.flat[7] = SATURATION_LIMIT.value
        hdul[1].data = data
        hdul.writeto(tmp_path / "clipped.fits")
    raster = read_spectrograph_lvl2(tmp_path / "clipped.fits", uncertainty=True)
    cube = raster[window][0]
    # The clipped pixel keeps its value, masked and marked saturated
    assert np.flatnonzero(cube.meta["saturated"]).tolist() == [7]
    assert cube.data.flat[7] == SATURATION_LIMIT.value
    assert cube.mask.flat[7]
    assert np.isfinite(cube.uncertainty.array.flat[7])
    # The sequence reader detaches the flags on rebinning. A slice must not share them.
    binned = cube.rebin((1, 2, 1))
    assert not np.shares_memory(binned[0].meta["saturated"], binned.meta["saturated"])
    # Windows without clipped pixels have no saturated meta
    assert not any("saturated" in sequence[0].meta for name, sequence in raster.items() if name != window)
