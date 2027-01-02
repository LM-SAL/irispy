import numpy as np
import pooch
import pytest
from filelock import FileLock

import astropy.units as u
from astropy.nddata import VarianceUncertainty
from astropy.table import QTable

from ndcube import NDCollection

from irispy.data.test import get_test_filepath
from irispy.io.spectrograph import read_raster
from irispy.region import mask_outside_region
from irispy.tests.helpers import make_test_spectrogram_cube
from irispy.wavelength_drift import (
    _LINES,
    _fit_drift,
    _line_shifts,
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
    # Without the lock, parallel pytest workers would all download the file.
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
    Compare the shifts with those of IDL, whose CURVEFIT stops early and moves the line
    centers in these files by up to 2 mÅ.
    """
    assert all(np.abs((table["time"] - idl["time"]).to_value(u.s)) < 1e-6)
    for name in lines:
        ours, theirs = table[name].to_value(u.AA), idl[name].to_value(u.AA)
        difference = np.abs(ours - theirs)[np.isfinite(ours) & np.isfinite(theirs)]
        if name == "Fe II":
            # Fits to the weak Fe II line can find spikes, and some are close to the limit for rejection.
            # IDL counts bad pixels as zero, so it skips more exposures as too faint.
            assert np.mean(np.isnan(ours) == np.isnan(theirs)) >= 0.9
            assert np.mean(difference < 1e-3) >= 0.75
        else:
            np.testing.assert_array_equal(np.isnan(ours), np.isnan(theirs))
            assert difference.max() < (1e-3 if name == "O I" else 2.5e-3)


def seconds(table):
    return (table["time"] - table["time"][0]).to_value(u.s)


def synthetic_o_i_shifts(size, sign=1, pixel=0.15, slope=0, scale=1):
    """
    Return the shifts of synthetic O I lines 0.02 Å redward of rest and 0.8 pixels wide.

    The spectra have ``size`` pixels of ``pixel`` Å from 1355.05 Å and a background with
    a slope of ``slope`` DN/Å. ``scale`` multiplies the intensities.
    """
    wavelengths = 1355.05 + pixel * np.arange(size)
    x = wavelengths - 1355.62
    profile = scale * (100 + slope * x + sign * 50 * np.exp(-0.5 * (x / (0.8 * pixel)) ** 2))
    profile[wavelengths > 1356.2] += 1000  # beyond the fit range
    cube = make_test_spectrogram_cube(np.broadcast_to(profile, (2, 3, size)).copy(), wavelengths * u.AA)
    return _line_shifts(cube, cube.spectral_axis.value, *_LINES["O I"])


def test_shifts_match_idl(drift_file):
    table = calculate_wavelength_drift(read_raster(drift_file))
    assert table.colnames == ["time", "scan", "step", *LINES, "NUV", "FUV"]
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


def test_drift_v34(v34_sg_file):
    # The default orientation reverses the step axis of this raster.
    with pytest.warns(UserWarning, match=SHORT):
        flipped = calculate_wavelength_drift(read_raster(v34_sg_file))
    with pytest.warns(UserWarning, match=SHORT):
        original = calculate_wavelength_drift(read_raster(v34_sg_file, keep_v34_order=True))
    np.testing.assert_array_equal(flipped["step"], np.arange(7, -1, -1))
    assert np.all(np.diff(seconds(flipped)) > 0)
    assert (flipped["time"] == original["time"]).all()
    assert np.isfinite(flipped["Ni I"]).any()
    for name in [*LINES, "NUV", "FUV"]:
        np.testing.assert_array_equal(flipped[name], original[name])


def test_drift_several_scans(raster_sg_files):
    raster = read_raster(raster_sg_files, spectral_windows="Mg II k 2796")
    # These subsampled spectra retain the times but have too few bins to fit Ni I.
    with pytest.warns(UserWarning, match="Too few shifts to fit the NUV drift"):
        table = calculate_wavelength_drift(raster)
    times = raster["Mg II k 2796"].meta["FUV start time"]
    assert len(table) == times.size
    assert (table["time"] == times[table["scan"], table["step"]]).all()
    assert np.all(np.diff(seconds(table)) > 0)


def test_drift_fit_matches_idl():
    idl = idl_reference("3824262996")
    for drift, line, outlier in [("NUV", "Ni I", 0.08), ("FUV", "O I", 0.05)]:
        fitted = _fit_drift(seconds(idl), idl[line].to_value(u.AA), outlier, drift)
        np.testing.assert_allclose(fitted, idl[drift].to_value(u.AA), atol=1e-8)


def test_drift_fit_missing_shifts():
    # IDL keeps the exposure without a Ni I shift in its fit, so MPFIT returns its starting guess:
    # the IDL NUV drift is 0.1 + 0.01 sin(2πt/5856 s + 1) Å, about 0.1 Å from the shifts.
    idl = idl_reference("4000005156")
    shifts = idl["Ni I"].to_value(u.AA)
    assert np.isnan(shifts).any()  # fixture check
    with pytest.warns(UserWarning, match=f"{SHORT}, so the NUV drift is constant"):
        fitted = _fit_drift(seconds(idl), shifts, 0.08, "NUV")
    np.testing.assert_allclose(fitted, np.nanmean(shifts))


def test_drift_fit_noise():
    # The O I shifts of 3602506433 r00004, where noise hides the line
    times = np.arange(8) * 5.0
    shifts = np.array([np.nan, np.nan, np.nan, 1.5, np.nan, -109.4, -22.5, -115.2]) * 1e-3
    with pytest.warns(UserWarning, match="fit the FUV drift, or they are too scattered"):
        assert np.isnan(_fit_drift(times, shifts, 0.05, "FUV")).all()


# The shifts cover 221 or 1450 s of a raster of over three hours. A quarter of an orbit is 1464 s.
@pytest.mark.parametrize("measured", [8, 47])
def test_drift_fit_short_coverage(measured):
    idl = idl_reference("3824262996")
    shifts = idl["Ni I"].to_value(u.AA).copy()
    shifts[measured:] = np.nan
    shifts[-1] = 0.5  # a distant outlier must not extend the coverage
    with pytest.warns(UserWarning, match=f"{SHORT}, so the NUV drift is constant"):
        fitted = _fit_drift(seconds(idl), shifts, 0.08, "NUV")
    np.testing.assert_allclose(fitted, fitted[0])
    assert shifts[:measured].min() <= fitted[0] <= shifts[:measured].max()


def test_drift_fit_partial_coverage():
    times = np.arange(100) * 300.0
    orbits = times / 5856
    shifts = np.full(len(times), np.nan)
    measured = slice(20, 60)  # less than two measured orbits in a five-orbit observation
    shifts[measured] = 0.01 * np.sin(2 * np.pi * orbits[measured] + 0.3) + 5e-4 * orbits[measured] ** 2
    fitted = _fit_drift(times, shifts, 0.08, "NUV")
    expected = _fit_drift(times[measured], shifts[measured], 0.08, "NUV")
    np.testing.assert_allclose(fitted[measured], expected, atol=1e-12)


# The fit of a sine and a constant needs four shifts. If the shifts cover an orbit, it adds a slope and needs five.
@pytest.mark.parametrize(
    ("steps", "cadence", "measured", "fits"),
    [(8, 210.0, 4, True), (8, 210.0, 3, False), (130, 60.0, 5, True), (130, 60.0, 4, False)],
)
def test_drift_fit_few_shifts(steps, cadence, measured, fits):
    times = np.arange(steps) * cadence
    shifts = np.full(len(times), np.nan)
    bins = np.linspace(0, len(times) - 1, measured, dtype=int)
    shifts[bins] = 0.01 * np.sin(times[bins] / 900)
    if fits:
        assert np.isfinite(_fit_drift(times, shifts, 0.05, "FUV")).all()
    else:
        with pytest.warns(UserWarning, match="Too few shifts to fit the FUV drift"):
            assert np.isnan(_fit_drift(times, shifts, 0.05, "FUV")).all()


def test_drift_fit_outliers():
    times = np.arange(200) * 30.0
    drift = 0.01 * np.sin(2 * np.pi * times / 5856 + 0.3)
    shifts = drift.copy()
    shifts[[50, 150]] = np.median(drift) + np.array([0.1, -0.1])
    np.testing.assert_allclose(_fit_drift(times, shifts, 0.08, "NUV"), _fit_drift(times, drift, 0.08, "NUV"), atol=1e-5)


def test_drift_fit_polynomial_order():
    # 4.5 orbits at a cadence of 300 s, where the running mean is one exposure wide
    times = np.arange(88) * 300.0
    orbits = times / 5856
    shifts = 0.01 * np.sin(2 * np.pi * orbits + 0.3) + 1e-4 * orbits**3
    np.testing.assert_allclose(_fit_drift(times, shifts, 0.08, "NUV"), shifts, atol=1e-10)
    shifts += 2e-5 * orbits**4
    assert not np.allclose(_fit_drift(times, shifts, 0.08, "NUV"), shifts, atol=1e-5)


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
def test_line_shifts(parameters, expected):
    np.testing.assert_allclose(synthetic_o_i_shifts(**parameters), expected, atol=1e-9)


def test_line_shifts_masked_pixels():
    # In some windows, more rows are masked at each wavelength toward the red end
    wavelengths = 1355.40 + 0.026 * np.arange(17)
    data = np.tile(2 + 5 * np.exp(-0.5 * ((wavelengths - 1355.62) / 0.035) ** 2), (2, 11, 1))
    slanted = np.broadcast_to(np.arange(17) > np.arange(5, 16)[:, np.newaxis], data.shape)
    assert slanted[..., -1].all()  # fixture check: no row reaches the last bin
    for bad, mask in ((5000, slanted), (np.inf, None)):
        data[slanted] = bad
        cube = make_test_spectrogram_cube(data, wavelengths * u.AA, mask=mask)
        np.testing.assert_allclose(_line_shifts(cube, wavelengths, *_LINES["O I"]), -0.02, atol=1e-6)
    # Masked rows must not make the exposure count as too faint
    unwanted = slanted | (np.arange(11) != 10)[:, np.newaxis]
    cube = make_test_spectrogram_cube(data, wavelengths * u.AA, mask=unwanted)
    np.testing.assert_allclose(_line_shifts(cube, wavelengths, *_LINES["O I"]), -0.02, atol=1e-6)


def test_drift_cropped_window():
    raster = read_raster(CROP)
    cut = raster["Mg II k 2796"][..., :5]
    assert cut.meta.wavelength_range[1] > _LINES["Ni I"][0] * u.AA  # fixture check: the header still covers Ni I
    first_cut = NDCollection([("cut", cut), *raster.items()], aligned_axes=(0, 1, 2))
    np.testing.assert_array_equal(
        calculate_wavelength_drift(first_cut)["Ni I"], calculate_wavelength_drift(raster)["Ni I"]
    )


@pytest.mark.parametrize("lazy", [False, True])
def test_drift_masked_region(lazy):
    key = "Mg II k 2796"
    cube = read_raster(CROP, spectral_windows=key, lazy=lazy)[key]
    lower, upper = cube.wcs.pixel_to_world(0, [0, cube.shape[2] - 1], 0, 0)[1]
    region = mask_outside_region(cube, lower, upper, time_range=[cube.time[0, 0]] * 2)
    with pytest.warns(UserWarning, match="Too few shifts to fit the NUV drift"):
        shifts = calculate_wavelength_drift(NDCollection([(key, region)], aligned_axes=(0, 1, 2)))["Ni I"]
    # The region covers the whole slit of the first exposure, so its shift is the same as for the whole raster.
    assert shifts[0] == calculate_wavelength_drift(read_raster(CROP))["Ni I"][0]
    assert np.isnan(shifts[1:]).all()


def test_drift_missing_axis():
    raster = read_raster(CROP, spectral_windows="Mg II k 2796")
    for selection in (raster[0], raster[:, 1], raster[:, :, 1]):
        with pytest.raises(ValueError, match=r"retain.*scan.*step.*slit.*wavelength"):
            calculate_wavelength_drift(selection)


def test_drift_lazy(drift_file):
    table = calculate_wavelength_drift(read_raster(drift_file))
    lazy = calculate_wavelength_drift(read_raster(drift_file, lazy=True))
    for name in [*LINES, "NUV", "FUV"]:
        np.testing.assert_array_equal(lazy[name], table[name])


def test_drift_missing_lines():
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
        wavelengths, shifts = cube.spectral_axis.value, drift[cube.meta.detector_band]
        for step, shift in enumerate(shifts.to_value(u.AA)):
            spectrum = np.where(cube.mask[0, step, 200], np.nan, cube.data[0, step, 200])
            expected = np.interp(wavelengths, wavelengths + shift, spectrum, left=np.nan, right=np.nan)
            np.testing.assert_allclose(corrected[key].data[0, step, 200], expected, rtol=1e-5, atol=1e-3)
            np.testing.assert_array_equal(corrected[key].mask[0, step, 200], np.isnan(expected))
        np.testing.assert_array_equal(corrected[key][0].meta["wavelength drift"], shifts)
    with pytest.raises(ValueError, match="removed already"):
        remove_wavelength_drift(corrected[:, 2:4], drift)


@pytest.mark.parametrize("variance", [False, True])
def test_remove_drift_mask_and_uncertainty(clipped_raster, variance):
    key = "Si IV 1403"
    cube = clipped_raster[key][0, :, 2, 160:181]
    raster = NDCollection([(key, cube)], aligned_axes=(0,))
    sigma = cube.uncertainty.array
    if variance:
        cube.uncertainty = cube.uncertainty.represent_as(VarianceUncertainty)
    # Step 1 has gaps at 8 and 14 and clipped pixels at 11 and 12.
    drift = QTable({"time": cube.meta["FUV start time"], "FUV": [0.25, -1.5] * cube.spectral_dispersion})
    moved = remove_wavelength_drift(raster, drift)[key]
    for step, bad in enumerate(([0], [6, 7, 9, 10, 11, 12, 13, 19, 20])):
        assert np.flatnonzero(moved.mask[step]).tolist() == bad
        assert np.flatnonzero(np.isnan(moved.data[step])).tolist() == bad
    np.testing.assert_array_equal(np.argwhere(moved.meta["saturated"]), [[1, 9], [1, 10], [1, 11]])
    for step, left, weight in ((0, 3, 0.75), (1, 5, 0.5)):
        value = (1 - weight) * cube.data[step, left] + weight * cube.data[step, left + 1]
        error = np.hypot((1 - weight) * sigma[step, left], weight * sigma[step, left + 1])
        assert moved.data[step, 4] == pytest.approx(value)
        assert moved.uncertainty.array[step, 4] == pytest.approx(error)


@pytest.mark.parametrize(
    ("pixels", "unit", "original", "target"),
    [
        (-7, u.nm, np.s_[7:], np.s_[:-7]),
        (-1, u.AA, np.s_[1:], np.s_[:-1]),
        (0, u.AA, np.s_[:], np.s_[:]),
        (1, u.AA, np.s_[:-1], np.s_[1:]),
        (7, u.nm, np.s_[:-7], np.s_[7:]),
    ],
)
def test_integer_drift_keeps_measured_samples(clipped_raster, pixels, unit, original, target):
    key = "Si IV 1403"
    cube = clipped_raster[key][0]
    dispersion = cube.spectral_dispersion
    # The conversion to another unit rounds, and differently for each order of the two operations.
    for shift in ((pixels * dispersion).to(unit), pixels * dispersion.to(unit)):
        drift = QTable({"time": cube.meta["FUV start time"], "FUV": [shift, shift]})
        moved = remove_wavelength_drift(clipped_raster[0], drift)[key]
        for before, after in (
            (cube.data, moved.data),
            (cube.mask, moved.mask),
            (cube.uncertainty.array, moved.uncertainty.array),
            (cube.meta["saturated"], moved.meta["saturated"]),
        ):
            np.testing.assert_array_equal(after[..., target], before[..., original])
        if pixels:
            edge = np.s_[:pixels] if pixels > 0 else np.s_[pixels:]
            assert moved.mask[..., edge].all()
            assert np.isnan(moved.data[..., edge]).all()


def test_remove_drift_larger_than_window():
    raster = read_raster(CROP, spectral_windows="Mg II k 2796")
    drift = calculate_wavelength_drift(raster)
    drift["NUV"] = [5, -5] * 4 * raster["Mg II k 2796"].spectral_dispersion
    narrow = type(raster)([("Mg II k 2796", raster["Mg II k 2796"][..., 10:13])], (0, 1, 2))
    assert remove_wavelength_drift(narrow, drift)["Mg II k 2796"].mask.all()


def test_remove_drift_unknown_drift():
    raster = read_raster(CROP, spectral_windows=["Mg II k 2796", "Si IV 1394"])  # O I is in neither window
    with pytest.warns(UserWarning, match="FUV drift is not known"):
        corrected = remove_wavelength_drift(raster)
    np.testing.assert_array_equal(corrected["Si IV 1394"].data, raster["Si IV 1394"].data)
    assert not np.shares_memory(corrected["Si IV 1394"].data, raster["Si IV 1394"].data)
    assert "wavelength drift" not in corrected["Si IV 1394"].meta
    assert "wavelength drift" in corrected["Mg II k 2796"].meta


def test_remove_drift_sliced_raster(v34_sg_file):
    # The steps of the slice are numbered from 0 and run backward in time
    key = "Mg II k 2796"
    forward, backward = (read_raster(v34_sg_file, spectral_windows=key, keep_v34_order=keep) for keep in (True, False))
    times = forward[key].meta["FUV start time"][0]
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
