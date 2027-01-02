import copy

import numpy as np
import pooch
import pytest

import astropy.units as u
from astropy.coordinates import SkyCoord, SpectralCoord
from astropy.table import QTable, Table
from astropy.time import Time

from irispy.bright_events import find_bright_image_events, find_bright_spectral_events
from irispy.constants import DN_UNIT, SATURATION_LIMIT
from irispy.data.test import get_test_filepath
from irispy.io.sji import read_sji
from irispy.io.spectrograph import read_raster
from irispy.spectrograph import SGCube

IRISPY_DATA = "https://github.com/LM-SAL/irispy-data/releases/download/v1"
SJI_SUMMARY = get_test_filepath("bursts/iris_sji_burst_check_4000255147_summary.ecsv")


@pytest.fixture
def si_iv_cube(bursts_si_iv_raster):
    return copy.deepcopy(bursts_si_iv_raster[0])


@pytest.fixture(scope="module")
def idl_si_iv():
    return Table.read(get_test_filepath("bursts/iris_burst_check_4000005156_r00000_thr40.ecsv"))


def assert_same_events(labels, pixels, groups):
    """
    Check that the labeled pixels are ``pixels`` and form the same events as ``groups``.
    """
    assert labels[pixels].all()
    assert np.count_nonzero(labels) == len(groups)
    pairs = set(zip(groups, labels[pixels], strict=True))
    assert len(pairs) == len(set(groups)) == len(np.unique(labels[labels > 0]))


def assert_si_iv_matches_idl(labels, events, idl, y_offset):
    steps, rows = np.asarray(idl["step"]), np.asarray(idl["y"]) - y_offset
    assert_same_events(labels, (steps, rows), idl["group"])
    assert len(events) == labels.max()
    for event in events:
        at_peak = (steps == event["step"]) & (rows == event["slit_row"])
        group = idl[idl["group"] == idl["group"][at_peak][0]]
        assert event["n_pixels"] == len(group)
        assert np.isclose(event["intensity"].value, group["intensity"].max(), rtol=1e-6)


@pytest.mark.parametrize(
    ("item", "threshold"),
    [(np.s_[:], 40 * u.DN / u.s), (0, 2400 * DN_UNIT["FUV"] / u.min)],
    ids=["raster, threshold per second", "one scan, threshold per minute"],
)
def test_si_iv_matches_idl(bursts_si_iv_raster, idl_si_iv, item, threshold):
    labels, events = find_bright_spectral_events(cube=bursts_si_iv_raster[item], threshold=threshold)
    assert isinstance(labels, SGCube)
    assert events.meta["threshold"] == 40 * DN_UNIT["FUV"] / u.s
    assert labels.shape == bursts_si_iv_raster[item].shape[:-1]
    cube = bursts_si_iv_raster[0]
    assert_si_iv_matches_idl(labels.data.reshape(cube.shape[:2]), events, idl_si_iv, idl_si_iv.meta["y_offset"])
    step = events["step"]
    assert isinstance(events["time"], Time)
    assert all(events["time"] == cube.meta["FUV start time"][step] + cube.meta["exposure time"][step] / 2)
    assert isinstance(events["coordinate"], SkyCoord)
    assert all(events["coordinate"] == cube.wcs.array_index_to_world(step, events["slit_row"], 0)[1])


def test_same_events_in_dn_and_photons(raster_sg_file):
    scan = read_raster(raster_sg_file, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    threshold = 10 * u.DN / u.s
    dn, events = find_bright_spectral_events(scan, threshold=threshold)
    photons, converted = find_bright_spectral_events(scan.to(u.photon), threshold=threshold)
    np.testing.assert_array_equal(photons.data, dn.data)
    assert u.allclose(converted["intensity"], events["intensity"])
    # A pixel at the threshold is an event in photons too: 18 photons per DN round both sides of the comparison.
    pixel = read_raster(raster_sg_file, spectral_windows="Mg II k 2796")["Mg II k 2796"][0, :1, 5:6]
    _, events = find_bright_spectral_events(pixel, threshold=1 * u.DN / u.s)
    for cube in (pixel, pixel.to(u.photon)):
        labels, _ = find_bright_spectral_events(cube, threshold=events["intensity"][0])
        assert labels.data.all()


def test_bursts_missing_axis(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    for cut in (cube[:, 5], cube[:, :, 50], cube[0, 3]):
        with pytest.raises(ValueError, match="slice with a range"):
            find_bright_spectral_events(cut, threshold=80 * u.DN / u.s)


def test_bursts_one_step_of_several_scans(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    # Row 50 is bright at step 5 of each scan. The event table has the pixel indices of the cutout.
    cut = cube[:, 5:6, 40:60]
    labels, events = find_bright_spectral_events(cut, threshold=80 * u.DN / u.s)
    assert isinstance(labels, SGCube)
    assert labels.shape == (3, 1, 20)
    assert len(events) == 3
    labels.meta["note"] = "changed"
    assert "note" not in cut.meta
    for i, event in enumerate(events):
        assert event["label"] == labels.data[i, 0, 10] == i + 1
        assert (event["scan"], event["step"], event["slit_row"]) == (i, 0, 10)
        _, sky, time = cube.wcs.array_index_to_world(i, 5, 50, 0)
        label_sky, label_time = labels.wcs.array_index_to_world(i, 0, 10)
        assert event["coordinate"] == label_sky == sky
        assert event["time"] == label_time == time


def test_bursts_several_scans(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    labels, events = find_bright_spectral_events(cube, threshold=60 * u.DN / u.s)
    # Joining only pixels that share a side would give 6, 8 and 3 events
    np.testing.assert_array_equal(np.bincount(events["scan"]), [4, 5, 3])
    np.testing.assert_array_equal(events["label"], np.arange(1, 13))
    peaks = labels.data[events["scan"], events["step"], events["slit_row"]]
    np.testing.assert_array_equal(peaks, events["label"])
    np.testing.assert_array_equal(np.bincount(labels.data.ravel())[1:], events["n_pixels"])


def test_event_tables_round_trip(raster_sg_files, bursts_sjicube_1400, tmp_path):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    _, spectral_events = find_bright_spectral_events(cube, threshold=80 * u.DN / u.s)
    _, image_events = find_bright_image_events(bursts_sjicube_1400.apply_exposure_time_correction())
    for name, events in {"spectra": spectral_events, "images": image_events}.items():
        events.write(tmp_path / f"{name}.ecsv")
        assert (QTable.read(tmp_path / f"{name}.ecsv")["intensity"] == events["intensity"]).all()


def test_bursts_sliced_scans(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    labels, events = find_bright_spectral_events(cube[1:])
    _, first = find_bright_spectral_events(cube[1])
    assert events.meta["threshold"] == first.meta["threshold"]
    assert labels.shape == (2, 8, 109)
    np.testing.assert_array_equal(labels.mask, cube.mask[1:].all(axis=-1))
    assert (labels.time == cube.time[1:]).all()
    assert list(events["scan"]) == [0]
    assert events["time"][0] == first["time"][0]


def test_bursts_without_events(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    labels, events = find_bright_spectral_events(cube, threshold=1e6 * u.DN / u.s)
    assert not labels.data.any()
    assert labels.shape == cube.shape[:-1]
    assert len(events) == 0
    assert events["intensity"].unit == cube.unit / u.s
    assert events.meta["threshold"] == 1e6 * cube.unit / u.s


def test_default_threshold_other_line(si_iv_cube):
    # Pt V at 1402.769 Å is the line of the catalog closest to Si IV. Headers store wavelengths as float32.
    with pytest.raises(ValueError, match=r"Pass a threshold for the line at 1402\.769"):
        find_bright_spectral_events(si_iv_cube, rest_wavelength=1402.769 * u.AA)
    find_bright_spectral_events(si_iv_cube, rest_wavelength=np.float32(1402.77) * u.AA)


def test_si_iv_default_threshold(si_iv_cube, idl_si_iv, clipped_raster):
    labels, events = find_bright_spectral_events(si_iv_cube)
    # IDL's threshold, halved because the data are not summed in wavelength
    assert np.isclose(events.meta["threshold"].value, idl_si_iv.meta["default_threshold"] / 2, rtol=1e-6)
    assert len(events) == 0
    assert not labels.data.any()
    # The +70 degree raster is summed by two on each axis.
    _, summed = find_bright_spectral_events(clipped_raster["Si IV 1403"])
    assert summed.meta["threshold"].to_value(DN_UNIT["FUV"] / u.s) == pytest.approx(509.97708)


def test_si_iv_median_test_rejects_spikes(si_iv_cube):
    # The peak at step 50, row 3 raises the mean above ten times the median.
    threshold = 40 * u.DN / u.s
    labels, _ = find_bright_spectral_events(si_iv_cube, threshold=threshold)
    assert labels.data[50, 3] == 0
    labels, _ = find_bright_spectral_events(si_iv_cube, threshold=threshold, max_mean_to_median=None)
    assert labels.data[50, 3] > 0


def test_si_iv_missing_data():
    path = get_test_filepath("data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r00067_test.fits")
    cube = read_raster(path, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    threshold = 1 * cube.unit / u.s
    labels, _ = find_bright_spectral_events(cube, threshold=threshold)
    # Only step 2 has data. The two bins within ±50 km/s have equal mean and median.
    expected = np.zeros(cube.shape[:2], dtype=bool)
    expected[2] = cube.data[2, :, 16:18].mean(axis=-1) * cube.unit >= threshold * cube.exposure_time[2]
    np.testing.assert_array_equal(labels.data > 0, expected)


def test_si_iv_low_and_masked_pixels(si_iv_cube):
    cube = si_iv_cube[34:35, 160:161]
    # Including the -10.25 DN sample drops the mean below threshold. The other 36 bins sum to 63 DN.
    _, events = find_bright_spectral_events(cube, threshold=0.75 * u.DN / u.s)
    assert len(events) == 1
    assert u.isclose(events["intensity"][0], 63 * cube.unit / (36 * cube.exposure_time[0]))
    cube.mask[0, 0, 22] = True  # Excluding the 11.25 DN bin takes it below threshold.
    _, events = find_bright_spectral_events(cube, threshold=0.75 * u.DN / u.s)
    assert len(events) == 0


def test_si_iv_errors(bursts_si_iv_raster):
    with pytest.raises(ValueError, match=r"no wavelength bins between -50\.0 km / s and 50\.0 km / s"):
        find_bright_spectral_events(bursts_si_iv_raster[0][:, :, :3])
    with pytest.raises(ValueError, match="two increasing velocities"):
        find_bright_spectral_events(bursts_si_iv_raster[0], velocity_range=50 * u.km / u.s)
    with pytest.raises(TypeError, match="threshold"):
        find_bright_spectral_events(bursts_si_iv_raster[0], threshold=80)
    with pytest.raises(ValueError, match="must be in DN"):
        find_bright_spectral_events(bursts_si_iv_raster[0].apply_exposure_time_correction())


def test_bright_spectral_events_saturated(clipped_raster):
    scan = clipped_raster["Si IV 1403"][0]
    # The two clipped pixels are at 39.7 and 45.1 km/s.
    labels, events = find_bright_spectral_events(
        scan, threshold=40 * u.DN / u.s, velocity_range=(38, 47) * u.km / u.s, max_mean_to_median=None
    )
    assert len(events) == 1
    peak = events[0]
    assert (peak["step"], peak["slit_row"]) == (1, 2)
    assert labels.data[1, 2] == peak["label"] > 0
    assert u.isclose(peak["intensity"], SATURATION_LIMIT.value * scan.unit / scan.exposure_time[1])


def test_bright_spectral_events_mg_ii_h(raster_sg_files):
    mg = read_raster(raster_sg_files[:3], spectral_windows="Mg II k 2796")["Mg II k 2796"]
    h = mg.crop(*([SpectralCoord(w * u.AA), None, None] for w in (2802, 2805)))
    labels, events = find_bright_spectral_events(h, threshold=100 * u.DN / u.s)
    expected, _ = find_bright_spectral_events(h, threshold=100 * u.DN / u.s, rest_wavelength=2803.53 * u.AA)
    assert len(events) > 0
    assert events.meta["threshold"] == 100 * DN_UNIT["NUV"] / u.s
    assert events.meta["rest wavelength"].unit == u.AA
    assert u.allclose(events.meta["rest wavelength"], 2803.53 * u.AA)
    assert labels.meta.rest_wavelength == 2803.53 * u.AA
    np.testing.assert_array_equal(labels.data, expected.data)
    with pytest.raises(ValueError, match=r"only Si IV 1402\.77 Å has a default"):
        find_bright_spectral_events(h)
    with pytest.raises(ValueError, match="no wavelength bins"):
        find_bright_spectral_events(h, threshold=100 * u.DN / u.s, rest_wavelength=1402.77 * u.AA)


def test_bright_spectral_events_include_the_ends_of_velocity_range(si_iv_cube):
    # Each range is narrower than a pixel and starts or ends at the wavelength of one.
    cube = si_iv_cube[..., 40:60]
    wavelengths = u.Quantity(cube.spectral_axis)
    for velocity in wavelengths.to(u.km / u.s, equivalencies=u.doppler_optical(1402.77 * u.AA)):
        for velocity_range in ([-1, 0] * u.km / u.s + velocity, [0, 1] * u.km / u.s + velocity):
            _, events = find_bright_spectral_events(cube, velocity_range=velocity_range, threshold=1 * u.DN / u.s)
            assert len(events) > 0


def test_sji_matches_idl(bursts_sjicube_1400):
    idl = Table.read(get_test_filepath("bursts/iris_sji_burst_check_4000255147_pixels.ecsv"))
    summary = Table.read(SJI_SUMMARY)
    labels, events = find_bright_image_events(bursts_sjicube_1400)
    for frame in range(len(bursts_sjicube_1400.data)):
        pixels = idl[idl["frame"] == frame]
        if frame == 0:
            # IDL includes the fill value -199 in its statistics and gets a threshold of 927.1769 DN.
            # irispy gets 926.9041 DN, which adds the 927 DN pixel at (291, 93) to group 9.
            pixels.add_row({"pixel": 113001, "group": 9})
        assert_same_events(labels.data[frame].ravel(), pixels["pixel"], pixels["group"])
        idl_npix = np.unique(pixels["group"], return_counts=True)[1]
        assert sorted(events["n_pixels"][events["frame"] == frame]) == sorted(idl_npix)
    # Frame 1 (69 in the file) holds a 2100.50 DN pixel below both thresholds; IDL rejects it too.
    idl_frames = np.unique(idl["idl_frame"])
    np.testing.assert_array_equal(np.bincount(events["frame"], minlength=3), summary["nevents"][idl_frames])
    np.testing.assert_array_equal(
        events["intensity"].value, bursts_sjicube_1400.data[events["frame"], events["y"], events["x"]]
    )
    assert np.all(events["intensity"] >= events["threshold"])
    assert events.colnames == ["label", "frame", "n_pixels", "threshold", "y", "x", "time", "coordinate", "intensity"]
    assert isinstance(events["time"], Time)
    assert isinstance(events["coordinate"], SkyCoord)
    coordinate, time = bursts_sjicube_1400.wcs.pixel_to_world(events["x"], events["y"], events["frame"])
    assert all(events["coordinate"] == coordinate)
    assert all(events["time"] == time)
    assert all(labels.meta["slit x position"] == bursts_sjicube_1400.meta["slit x position"])


def test_sji_masked_bins(bursts_sjicube_1400):
    cube = bursts_sjicube_1400[:, :, 1:387].rebin((1, 1, 2))
    labels, _ = find_bright_image_events(cube)
    assert not labels.data[cube.mask].any()


def test_sji_diagonal_neighbors(bursts_sjicube_1400):
    labels, _ = find_bright_image_events(bursts_sjicube_1400, sigma_factor=8)
    # The two bright columns touch only at this corner.
    corner = labels.data[0, 38:40, 120:122]
    assert corner[0, 0] == corner[1, 1] > 0
    assert corner[0, 1] == corner[1, 0] == 0


def test_sji_edge_and_small_events(bursts_sjicube_1400):
    # Put the corner of the cutout inside a measured bright region.
    labels, _ = find_bright_image_events(bursts_sjicube_1400[:, 162:, 145:])
    assert labels.data[0, :2, :2].all()
    labels, _ = find_bright_image_events(bursts_sjicube_1400)
    assert labels.data[1, 121, 175] == 0
    labels, _ = find_bright_image_events(bursts_sjicube_1400, min_pixels=1)
    assert labels.data[1, 121, 175] > 0


def test_sji_frames_without_valid_pixels():
    filename = get_test_filepath("data_gap/iris_l2_20150622_212524_3620104038_SJI_2832_t000_test.fits")
    sji = read_sji(filename)
    labels, events = find_bright_image_events(sji, sigma_factor=2)
    assert not labels.data[2:5].any()
    assert len(events) > 0
    assert not np.isin(events["frame"], [2, 3, 4]).any()
    assert np.isfinite(events["threshold"]).all()


def test_sji_clipped_pixels_belong_to_the_same_event(bursts_sjicube_1400):
    labels, _ = find_bright_image_events(bursts_sjicube_1400)
    assert bursts_sjicube_1400.meta["saturated"][1, 162:164, 145].all()
    assert labels.data[1, 162, 145] == labels.data[1, 163, 145] > 0


def test_sji_errors(bursts_sjicube_1400):
    with pytest.raises(ValueError, match="slice with a range"):
        find_bright_image_events(bursts_sjicube_1400[0])


def test_bright_image_events_masked_pixels(bursts_sjicube_1400):
    sji = bursts_sjicube_1400[:1]
    # The 10684.5 DN peak in the first frame is bright enough to affect the threshold.
    sji.mask = sji.mask.copy()
    sji.mask[0, 162, 145] = True
    labels, events = find_bright_image_events(sji)
    assert labels.data[0, 162, 145] == 0
    valid = sji.data[~sji.mask]
    threshold = np.median(valid) + 10 * np.std(valid, dtype=float, ddof=1)
    assert events["threshold"][0].to_value(sji.unit) == pytest.approx(threshold)


def test_bright_image_events_independent_copy(sns_sjicube_1330):
    sns_sjicube_1330.global_coords.add("target", "custom:target", "AR 12345")
    labels, events = find_bright_image_events(sns_sjicube_1330)
    assert events["intensity"].dtype.isnative
    assert labels.global_coords["target"] == "AR 12345"
    labels.meta["note"] = "changed"
    labels.extra_coords.add("sequence", 0, np.arange(len(labels.data)) * u.one)
    assert "note" not in sns_sjicube_1330.meta
    assert "sequence" not in tuple(sns_sjicube_1330.extra_coords.keys())


@pytest.mark.remote_data
def test_si_iv_whole_file_matches_idl(idl_si_iv):
    # Only the Si IV 1403 window of the raster
    filename = pooch.retrieve(
        f"{IRISPY_DATA}/iris_l2_20130902_182935_4000005156_raster_t000_r00000_si_iv.fits.gz",
        known_hash="ac50a0255b73af1610702653e17d3b3b9c8fc37bc487a313e1c9fb3a2983428a",
    )
    labels, events = find_bright_spectral_events(read_raster(filename)["Si IV 1403"], threshold=40 * u.DN / u.s)
    assert_si_iv_matches_idl(labels.data[0], events, idl_si_iv, 0)


@pytest.mark.remote_data
def test_sji_first_frames_match_idl():
    # The first 50 of the 400 frames. IDL treats each frame separately.
    filename = pooch.retrieve(
        f"{IRISPY_DATA}/iris_l2_20130902_163935_4000255147_SJI_1400_t000_f050.fits.gz",
        known_hash="b9a0b8cf2d98f5e1121000a14168079b113fdb0b169668ec1213411915afdb8f",
    )
    summary = Table.read(SJI_SUMMARY)[:50]
    cube = read_sji(filename)
    labels, events = find_bright_image_events(cube)
    np.testing.assert_array_equal(np.bincount(events["frame"], minlength=50), summary["nevents"])
    # IDL includes the fill value -199 in its statistics. irispy does not, which lowers the thresholds in
    # frames 0, 37 and 49 from 927.1769, 1115.0644 and 936.1964 DN to
    # 926.9041, 1114.8519 and 935.9868 DN, adding one pixel to an existing event.
    expected_npix = summary["npix"].copy()
    expected_npix[[0, 37, 49]] += 1
    np.testing.assert_array_equal(np.count_nonzero(labels.data, axis=(1, 2)), expected_npix)
    added_pixels = ([0, 37, 49], [291, 290, 52], [93, 86, 126])
    assert labels.data[added_pixels].all()
    np.testing.assert_array_equal(cube.data[added_pixels], [927, 1115, 936])
