import numpy as np
import pooch
import pytest
from filelock import FileLock

import astropy.units as u
from astropy.nddata import VarianceUncertainty
from astropy.table import QTable

from irispy.data.test import get_test_filepath
from irispy.io.spectrograph import read_raster
from irispy.spectrograph import RasterCollection
from irispy.tests.helpers import make_test_spectrogram_cube, mark_saturated
from irispy.utils.spectrograph import mask_raster_region
from irispy.utils.wavelength_drift import (
    _LINES,
    _fit_drift,
    _line_shifts,
    _wavelengths,
    calculate_wavelength_drift,
    remove_wavelength_drift,
)

IRISPY_DATA = "https://github.com/LM-SAL/irispy-data/releases/download/v1"
LINES = ["Ni I", "Mn I", "Fe I", "O I", "Fe II"]
CROP = get_test_filepath(
    "wavelength_drift/iris_l2_20140708_114109_3824262996_raster_t000_r00000_wavelength_drift_test.fits"
)
CROP_STEPS = list(range(0, 400, 57))
SHORT = "too short for an orbital fit"


@pytest.fixture(params=["cutout", pytest.param("all-lines", marks=pytest.mark.remote_data)])
def drift_file(request):
    if request.param == "cutout":
        return CROP
    # Otherwise each pytest worker downloads the same file on a cold cache.
    with FileLock(pooch.os_cache("pooch") / ".irispy-wavelength-drift.lock"):
        return pooch.retrieve(
            f"{IRISPY_DATA}/iris_l2_20140708_114109_3824262996_raster_t000_r00000_wavelength_drift.fits.gz",
            known_hash="5f2eed807262b8a68d5b221b7bbffcd06b3b07ef4d7b4d218d04b5ffe8aef80d",
        )


def idl_reference(obsid):
    table = QTable.read(get_test_filepath(f"wavelength_drift/iris_prep_wavecorr_l2_{obsid}_r00000.ecsv"))
    table.rename_columns(["nuv", "fuv"], ["NUV", "FUV"])
    return table


def assert_shifts_match_idl(table, idl, lines=LINES):
    """
    IDL's CURVEFIT stops early, which moves its centers on these files by up to 2 mÅ.
    """
    assert all(np.abs((table["time"] - idl["time"]).to_value(u.s)) < 1e-6)
    for name in lines:
        ours, theirs = table[name].to_value(u.AA), idl[name].to_value(u.AA)
        difference = np.abs(ours - theirs)[np.isfinite(ours) & np.isfinite(theirs)]
        if name == "Fe II":
            # Fits to the weak Fe II line can land on spikes, and are kept or rejected near the range limit.
            # IDL skips more exposures as too faint, as it counts bad pixels as zero.
            assert np.mean(np.isnan(ours) == np.isnan(theirs)) >= 0.9
            assert np.mean(difference < 1e-3) >= 0.75
        else:
            np.testing.assert_array_equal(np.isnan(ours), np.isnan(theirs))
            assert difference.max() < (1e-3 if name == "O I" else 2.5e-3)


def seconds(table):
    return (table["time"] - table["time"][0]).to_value(u.s)


def synthetic_o_i_shifts(size, sign=1, pixel=0.15, slope=0, scale=1):
    """
    The O I shifts of a line 0.02 Å redward of rest and 0.8 pixels wide, on ``size``
    pixels of ``pixel`` Å from 1355.05 Å and a background sloping by ``slope`` DN/Å, all
    times ``scale``.
    """
    wavelengths = 1355.05 + pixel * np.arange(size)
    x = wavelengths - 1355.62
    profile = scale * (100 + slope * x + sign * 50 * np.exp(-0.5 * (x / (0.8 * pixel)) ** 2))
    profile[wavelengths > 1356.2] += 1000  # beyond the fit range, so it must not move the fit
    cube = make_test_spectrogram_cube(np.broadcast_to(profile, (2, 3, size)).copy(), wavelengths * u.AA)
    return _line_shifts(cube, _wavelengths(cube), *_LINES["O I"])


def test_shifts_match_idl(drift_file):
    table = calculate_wavelength_drift(read_raster(drift_file))
    assert table.colnames == ["time", "raster", "step", *LINES, "NUV", "FUV"]
    assert list(table["step"]) == list(range(len(CROP_STEPS)))
    idl = idl_reference("3824262996")[CROP_STEPS]
    if drift_file == CROP:
        assert np.isnan(table["Mn I"]).all()
        assert np.isnan(table["Fe I"]).all()
        assert_shifts_match_idl(table, idl, lines=["Ni I", "O I", "Fe II"])
    else:
        assert_shifts_match_idl(table, idl)
    # Each drift is fitted to its own line, and follows IDL's fit through all 400 steps
    for drift, atol in [("NUV", 4e-3), ("FUV", 2e-3)]:
        np.testing.assert_allclose(table[drift].to_value(u.AA), idl[drift].to_value(u.AA), atol=atol)


def test_drift_orders_reversed_steps_by_time(v34_sg_file):
    # The default orientation reverses the step axis of this raster.
    with pytest.warns(UserWarning, match=SHORT):
        flipped = calculate_wavelength_drift(read_raster(v34_sg_file))
    with pytest.warns(UserWarning, match=SHORT):
        original = calculate_wavelength_drift(read_raster(v34_sg_file, revert_v34=True))
    np.testing.assert_array_equal(flipped["step"], np.arange(7, -1, -1))
    assert np.all(np.diff(seconds(flipped)) > 0)
    assert (flipped["time"] == original["time"]).all()
    assert np.isfinite(flipped["Ni I"]).any()
    for name in [*LINES, "NUV", "FUV"]:
        np.testing.assert_array_equal(flipped[name], original[name])


def test_drift_identifies_each_exposure(raster_sg_files):
    raster = read_raster(raster_sg_files, spectral_windows="Mg II k 2796")
    # These subsampled spectra retain the times but have too few bins to fit Ni I.
    with pytest.warns(UserWarning, match="Too few shifts to fit the NUV drift"):
        table = calculate_wavelength_drift(raster)
    times = raster["Mg II k 2796"].meta["auxiliary times"]
    assert len(table) == times.size
    assert (table["time"] == times[table["raster"], table["step"]]).all()
    assert np.all(np.diff(seconds(table)) > 0)


def test_drift_fit_matches_idl():
    idl = idl_reference("3824262996")
    for drift, line, outlier in [("NUV", "Ni I", 0.08), ("FUV", "O I", 0.05)]:
        fitted = _fit_drift(seconds(idl), idl[line].to_value(u.AA), outlier, drift)
        np.testing.assert_allclose(fitted, idl[drift].to_value(u.AA), atol=1e-8)


def test_drift_fit_leaves_out_missing_shifts():
    # IDL keeps the exposure without a Ni I shift in its fit, so MPFIT returns its starting guess:
    # the IDL NUV drift is 0.1 + 0.01 sin(2πt/5856 s + 1) Å, about 0.1 Å from the shifts.
    idl = idl_reference("4000005156")
    shifts = idl["Ni I"].to_value(u.AA)
    assert np.isnan(shifts).any()  # fixture check
    with pytest.warns(UserWarning, match=f"{SHORT}, so the NUV drift is constant"):
        fitted = _fit_drift(seconds(idl), shifts, 0.08, "NUV")
    np.testing.assert_allclose(fitted, np.nanmean(shifts))


def test_drift_fit_of_a_line_hidden_by_noise():
    # The O I shifts of 3602506433 r00004, whose mean gave a drift of -82 mÅ
    times = np.arange(8) * 5.0
    shifts = np.array([np.nan, np.nan, np.nan, 1.5, np.nan, -109.4, -22.5, -115.2]) * 1e-3
    with pytest.warns(UserWarning, match="fit the FUV drift, or they are too scattered"):
        assert np.isnan(_fit_drift(times, shifts, 0.05, "FUV")).all()


# 221 or 1450 s of a raster lasting over three hours, the second just under a quarter orbit, which smoothing exceeds
@pytest.mark.parametrize("measured", [8, 47])
def test_drift_fit_of_short_measured_coverage(measured):
    idl = idl_reference("3824262996")
    shifts = idl["Ni I"].to_value(u.AA).copy()
    shifts[measured:] = np.nan
    shifts[-1] = 0.5  # a distant outlier must not extend the coverage
    with pytest.warns(UserWarning, match=f"{SHORT}, so the NUV drift is constant"):
        fitted = _fit_drift(seconds(idl), shifts, 0.08, "NUV")
    np.testing.assert_allclose(fitted, fitted[0])
    assert shifts[:measured].min() <= fitted[0] <= shifts[:measured].max()


def test_drift_fit_polynomial_order_uses_measured_coverage():
    times = np.arange(100) * 300.0
    orbits = times / 5856
    shifts = np.full(len(times), np.nan)
    measured = slice(20, 60)  # less than two measured orbits in a five-orbit observation
    shifts[measured] = 0.01 * np.sin(2 * np.pi * orbits[measured] + 0.3) + 5e-4 * orbits[measured] ** 2
    fitted = _fit_drift(times, shifts, 0.08, "NUV")
    expected = _fit_drift(times[measured], shifts[measured], 0.08, "NUV")
    np.testing.assert_allclose(fitted[measured], expected, atol=1e-12)


@pytest.mark.parametrize(
    ("steps", "cadence", "measured", "fits"),
    [
        pytest.param(200, 30.0, 1, False, id="constant-one-shift"),
        pytest.param(130, 60.0, 4, False, id="polynomial-four-shifts"),
        pytest.param(8, 210.0, 3, False, id="orbital-three-shifts"),
        pytest.param(8, 210.0, 4, True, id="orbital-four-shifts"),
    ],
)
def test_drift_fit_needs_more_shifts_than_parameters(steps, cadence, measured, fits):
    times = np.arange(steps) * cadence
    shifts = np.full(len(times), np.nan)
    bins = np.linspace(0, len(times) - 1, measured, dtype=int)
    shifts[bins] = 0.01 * np.sin(times[bins] / 900)
    if fits:
        assert np.isfinite(_fit_drift(times, shifts, 0.05, "FUV")).all()
    else:
        with pytest.warns(UserWarning, match="Too few shifts to fit the FUV drift"):
            assert np.isnan(_fit_drift(times, shifts, 0.05, "FUV")).all()


def test_drift_fit_drops_outliers_on_both_sides():
    times = np.arange(200) * 30.0
    drift = 0.01 * np.sin(2 * np.pi * times / 5856 + 0.3)
    shifts = drift.copy()
    shifts[[50, 150]] = np.median(drift) + np.array([0.1, -0.1])
    np.testing.assert_allclose(_fit_drift(times, shifts, 0.08, "NUV"), _fit_drift(times, drift, 0.08, "NUV"), atol=1e-5)


def test_drift_fit_polynomial_order_is_at_most_3():
    # 4.5 orbits at a cadence of 300 s, where the running mean is one exposure wide
    times = np.arange(88) * 300.0
    orbits = times / 5856
    shifts = 0.01 * np.sin(2 * np.pi * orbits + 0.3) + 1e-4 * orbits**3
    np.testing.assert_allclose(_fit_drift(times, shifts, 0.08, "NUV"), shifts, atol=1e-10)
    shifts += 2e-5 * orbits**4
    assert not np.allclose(_fit_drift(times, shifts, 0.08, "NUV"), shifts, atol=1e-5)


def test_drift_fit_across_a_gap():
    times = np.arange(40) * 60.0
    shifts = 0.01 * np.sin(times / 180)
    shifts[10:25] = np.nan  # longer than the 5-minute smoothing window
    assert np.isfinite(_fit_drift(times, shifts, 0.05, "NUV")).all()


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        pytest.param({"size": 12}, -0.02, id="padded-to-five-bins"),
        pytest.param({"size": 7}, -0.02, id="four-bins"),
        pytest.param({"size": 6}, np.nan, id="too-few-bins"),
        pytest.param({"size": 3}, np.nan, id="outside-window"),
        pytest.param({"size": 12, "sign": -1}, np.nan, id="wrong-sign"),
        pytest.param({"size": 12, "scale": 6e-3}, -0.02, id="just-bright-enough"),
        pytest.param({"size": 12, "scale": 1e-3}, np.nan, id="faint-line"),
        pytest.param({"size": 30, "pixel": 0.05, "slope": 20}, -0.02, id="sloping-background"),
    ],
)
def test_line_shifts_of_a_synthetic_line(parameters, expected):
    np.testing.assert_allclose(synthetic_o_i_shifts(**parameters), expected, atol=1e-9)


def test_masked_pixels_are_left_out():
    # As in the windows whose red end is masked in more rows from bin to bin
    wavelengths = 1355.40 + 0.026 * np.arange(17)
    data = np.tile(2 + 5 * np.exp(-0.5 * ((wavelengths - 1355.62) / 0.035) ** 2), (2, 11, 1))
    slanted = np.broadcast_to(np.arange(17) > np.arange(5, 16)[:, np.newaxis], data.shape)
    assert slanted[..., -1].all()  # fixture check: no row reaches the last bin
    for bad, mask in ((5000, slanted), (np.inf, None)):
        data[slanted] = bad
        cube = make_test_spectrogram_cube(data, wavelengths * u.AA, mask=mask)
        np.testing.assert_allclose(_line_shifts(cube, wavelengths, *_LINES["O I"]), -0.02, atol=1e-6)
    # Masked rows do not make the exposure too faint to measure either
    unwanted = slanted | (np.arange(11) != 10)[:, np.newaxis]
    cube = make_test_spectrogram_cube(data, wavelengths * u.AA, mask=unwanted)
    np.testing.assert_allclose(_line_shifts(cube, wavelengths, *_LINES["O I"]), -0.02, atol=1e-6)


def test_window_chosen_by_its_wavelengths():
    raster = read_raster(CROP)
    cut = raster["Mg II k 2796"][..., :5]
    assert cut.meta.spectral_range[1] > _LINES["Ni I"][0] * u.AA  # fixture check: the header still covers Ni I
    first_cut = RasterCollection([("cut", cut), *raster.items()], aligned_axes=(0, 1, 2))
    np.testing.assert_array_equal(
        calculate_wavelength_drift(first_cut)["Ni I"], calculate_wavelength_drift(raster)["Ni I"]
    )


def test_drift_in_a_masked_region():
    key = "Mg II k 2796"
    shifts = []
    for mapped in (False, True):
        cube = read_raster(CROP, spectral_windows=key, memmap=mapped)[key]
        lower = cube.wcs.pixel_to_world(0, 0, 0, 0)[1]
        upper = cube.wcs.pixel_to_world(0, cube.shape[2] - 1, 0, 0)[1]
        region = mask_raster_region(cube, lower, upper, time_range=[cube.time[0, 0]] * 2)
        raster = RasterCollection([(key, region)], aligned_axes=(0, 1, 2))
        with pytest.warns(UserWarning, match="Too few shifts to fit the NUV drift"):
            shifts.append(calculate_wavelength_drift(raster)["Ni I"])
        assert np.isfinite(shifts[-1][0])
        assert np.isnan(shifts[-1][1:]).all()
    np.testing.assert_array_equal(*shifts)


def test_drift_requires_all_axes():
    raster = read_raster(CROP, spectral_windows="Mg II k 2796")
    for selection in (raster[0], raster[:, 1], raster[:, :, 1]):
        with pytest.raises(ValueError, match=r"retain.*scan.*step.*slit.*wavelength"):
            calculate_wavelength_drift(selection)


def test_memmap_data_give_the_same_table(drift_file):
    table = calculate_wavelength_drift(read_raster(drift_file))
    memmap = calculate_wavelength_drift(read_raster(drift_file, memmap=True))
    for name in [*LINES, "NUV", "FUV"]:
        np.testing.assert_array_equal(memmap[name], table[name])


def test_missing_lines():
    nuv_only = read_raster(CROP, spectral_windows="Mg II k 2796")
    table = calculate_wavelength_drift(nuv_only)  # no warning: the FUV lines are in no window
    assert np.isnan(table["O I"]).all()
    assert np.isnan(table["FUV"]).all()
    assert np.isfinite(table["NUV"]).all()
    sns = get_test_filepath("sns/iris_l2_20210905_001833_3620258102_raster_t000_r00000_test.fits")
    with pytest.raises(ValueError, match="no window with any of the reference lines"):
        calculate_wavelength_drift(read_raster(sns, spectral_windows="C II 1336"))
    # Its O I window ends 3 pixels after the start of the fit range
    with pytest.warns(UserWarning, match="Too few shifts"):
        table = calculate_wavelength_drift(read_raster(sns))
    assert np.isnan(table["O I"]).all()


def test_remove_drift():
    raster = read_raster(CROP)
    drift = calculate_wavelength_drift(raster)
    corrected = remove_wavelength_drift(raster)
    assert corrected.aligned_axes == raster.aligned_axes
    for key, cube in raster.items():
        wavelengths, shifts = _wavelengths(cube), drift[cube.meta.detector_band]
        for step, shift in enumerate(shifts.to_value(u.AA)):
            spectrum = np.where(cube.mask[0, step, 200], np.nan, cube.data[0, step, 200])
            expected = np.interp(wavelengths, wavelengths + shift, spectrum, left=np.nan, right=np.nan)
            np.testing.assert_allclose(corrected[key].data[0, step, 200], expected, rtol=1e-5, atol=1e-3)
            np.testing.assert_array_equal(corrected[key].mask[0, step, 200], np.isnan(expected))
        np.testing.assert_array_equal(corrected[key][0].meta["wavelength drift"], shifts)
    with pytest.raises(ValueError, match="removed already"):
        remove_wavelength_drift(corrected[:, 2:4], drift)


@pytest.mark.parametrize("variance", [False, True])
def test_remove_drift_moves_bad_pixels_and_uncertainties(variance):
    key = "Mg II k 2796"
    raster = read_raster(CROP, spectral_windows=key, uncertainty=True)[0, :2, 0]
    cube = raster[key]
    size = cube.shape[-1]
    cube.data[:], cube.uncertainty.array[:] = np.arange(size), 2
    cube.mask[:] = np.arange(size) == 5
    if variance:
        cube.uncertainty = cube.uncertainty.represent_as(VarianceUncertainty)
    mark_saturated(cube, np.broadcast_to(np.arange(size) == 10, cube.shape))
    # Moved redward by a quarter of a pixel, and blueward by one and a half
    drift = QTable({"time": cube.meta["auxiliary times"], "NUV": [0.25, -1.5] * cube.spectral_dispersion})
    moved = remove_wavelength_drift(raster, drift)[key]
    for step, bad, saturated in ((0, [0, 5, 6, 10, 11], [10, 11]), (1, [3, 4, 8, 9, size - 2, size - 1], [8, 9])):
        assert np.flatnonzero(moved.mask[step]).tolist() == bad
        assert np.flatnonzero(np.isnan(moved.data[step])).tolist() == bad
        assert np.flatnonzero(moved.meta["saturated"][step]).tolist() == saturated
    np.testing.assert_allclose(moved.data[:, 15], [14.75, 16.5], rtol=1e-5)
    np.testing.assert_allclose(moved.uncertainty.array[:, 15], [np.hypot(1.5, 0.5), np.hypot(1, 1)], rtol=1e-5)


def test_remove_drift_wider_than_the_window():
    raster = read_raster(CROP, spectral_windows="Mg II k 2796")
    drift = calculate_wavelength_drift(raster)
    drift["NUV"] = [5, -5] * 4 * raster["Mg II k 2796"].spectral_dispersion
    narrow = type(raster)([("Mg II k 2796", raster["Mg II k 2796"][..., 10:13])], (0, 1, 2))
    assert remove_wavelength_drift(narrow, drift)["Mg II k 2796"].mask.all()


def test_remove_drift_leaves_a_detector_without_a_drift():
    raster = read_raster(CROP, spectral_windows=["Mg II k 2796", "Si IV 1394"])  # O I is in neither window
    with pytest.warns(UserWarning, match="FUV drift is not known"):
        corrected = remove_wavelength_drift(raster)
    np.testing.assert_array_equal(corrected["Si IV 1394"].data, raster["Si IV 1394"].data)
    assert not np.shares_memory(corrected["Si IV 1394"].data, raster["Si IV 1394"].data)
    assert "wavelength drift" not in corrected["Si IV 1394"].meta
    assert "wavelength drift" in corrected["Mg II k 2796"].meta


def test_remove_drift_finds_exposures_by_time(v34_sg_file):
    # The steps of the slice are numbered from 0 and run backward in time
    key = "Mg II k 2796"
    forward, backward = (read_raster(v34_sg_file, spectral_windows=key, revert_v34=revert) for revert in (True, False))
    times = forward[key].meta["auxiliary times"][0]
    drift = QTable({"time": times, "NUV": np.arange(times.size) * 3 * u.mAA})
    whole = remove_wavelength_drift(forward, drift)[key].data
    part = remove_wavelength_drift(backward[:, 1:4, 3:5], drift)[key].data
    np.testing.assert_array_equal(part, whole[:, -2:-5:-1, 3:5])
    spectrum = remove_wavelength_drift(forward[0, 2, 3], drift[::-1])[key].data
    np.testing.assert_array_equal(spectrum, whole[0, 2, 3])
    with pytest.raises(ValueError, match="every exposure"):
        remove_wavelength_drift(backward, drift[:3])


@pytest.mark.remote_data
@pytest.mark.filterwarnings(f"ignore:.*{SHORT}")  # it spans 184 s
def test_whole_file_matches_idl():
    # Every step of the windows with the reference lines, cut to their fit ranges (see overview.txt)
    filename = pooch.retrieve(
        f"{IRISPY_DATA}/iris_l2_20130902_182935_4000005156_raster_t000_r00000_wavelength_drift.fits.gz",
        known_hash="c9f1166b18acae244c1ad9d015d04b2390e81adf8dd00edf5c012b0a5d726141",
    )
    assert_shifts_match_idl(calculate_wavelength_drift(read_raster(filename)), idl_reference("4000005156"))
