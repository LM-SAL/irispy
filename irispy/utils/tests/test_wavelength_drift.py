import dask.array as da
import numpy as np
import pooch
import pytest
from filelock import FileLock

import astropy.units as u
from astropy.table import QTable

from irispy.data.test import get_test_filepath
from irispy.io import _mask
from irispy.io.spectrograph import read_raster
from irispy.spectrograph import RasterCollection
from irispy.tests.helpers import make_test_spectrogram_cube
from irispy.utils.spectrograph import mask_raster_region
from irispy.utils.wavelength_drift import _LINES, _fit_drift, _line_shifts, _wavelengths, calculate_wavelength_drift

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
            assert np.mean(np.isnan(ours) == np.isnan(theirs)) >= 0.95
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


def test_drift_fit_of_a_short_observation():
    # The O I shifts of 3602506433 r00004, which span 36 s: a sine through the three that are not
    # outliers reached -3.3 Å
    times = np.arange(8) * 5.0
    shifts = np.array([np.nan, np.nan, np.nan, 1.5, np.nan, -109.4, -22.5, -115.2]) * 1e-3
    with pytest.warns(UserWarning, match=f"{SHORT}, so the FUV drift is constant"):
        fitted = _fit_drift(times, shifts, 0.05, "FUV")
    np.testing.assert_allclose(fitted, np.mean(shifts[5:]))


def test_drift_fit_just_under_a_quarter_orbit():
    times = np.arange(8) * 209.0  # 1463 s
    with pytest.warns(UserWarning, match=f"{SHORT}, so the FUV drift is constant"):
        fitted = _fit_drift(times, 0.01 * np.sin(times / 900), 0.05, "FUV")
    np.testing.assert_allclose(fitted, fitted[0])


@pytest.mark.parametrize(
    ("measured", "last_shift"),
    [
        pytest.param(8, np.nan, id="missing-tail"),
        pytest.param(8, 0.5, id="distant-outlier"),
        pytest.param(47, np.nan, id="smoothing-extends-coverage"),
    ],
)
def test_drift_fit_of_short_measured_coverage(measured, last_shift):
    idl = idl_reference("3824262996")
    times = seconds(idl)
    shifts = idl["Ni I"].to_value(u.AA).copy()
    shifts[measured:] = np.nan  # 221 or 1450 s measured in a raster lasting over three hours
    shifts[-1] = last_shift  # a distant outlier must not extend the coverage either
    with pytest.warns(UserWarning, match=f"{SHORT}, so the NUV drift is constant"):
        fitted = _fit_drift(times, shifts, 0.08, "NUV")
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
        pytest.param(200, 30.0, 0, False, id="constant-no-shifts"),
        pytest.param(200, 30.0, 1, False, id="constant-one-shift"),
        pytest.param(8, 210.0, 3, False, id="orbital-three-shifts"),
        pytest.param(8, 210.0, 4, True, id="orbital-four-shifts"),
        pytest.param(130, 60.0, 4, False, id="polynomial-smoothed-shifts"),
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
        pytest.param({"size": 12, "scale": 1e-3}, np.nan, id="faint-line"),
        pytest.param({"size": 30, "pixel": 0.05, "slope": 20}, -0.02, id="sloping-background"),
    ],
)
def test_line_shifts_of_a_synthetic_line(parameters, expected):
    np.testing.assert_allclose(synthetic_o_i_shifts(**parameters), expected, atol=1e-9)


def test_masked_pixels_count_as_zero():
    cube = read_raster(CROP, spectral_windows="Mg II k 2796")["Mg II k 2796"][0]
    wavelength = _wavelengths(cube)
    cube.data[:, :300] = 0
    zeroed = _line_shifts(cube, wavelength, *_LINES["Ni I"])
    cube.data[:, :300] = 5000
    cube.mask[:, :300] = True
    np.testing.assert_array_equal(_line_shifts(cube, wavelength, *_LINES["Ni I"]), zeroed)
    cube.data[:, :300] = np.inf  # zero too
    cube.mask[:, :300] = False
    np.testing.assert_array_equal(_line_shifts(cube, wavelength, *_LINES["Ni I"]), zeroed)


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


def test_drift_requires_individual_exposures():
    key = "Mg II k 2796"
    cube = read_raster(CROP, spectral_windows=key)[key]
    binned = RasterCollection([(key, cube.rebin((1, 2, 1, 1)))], aligned_axes=(0, 1, 2))
    with pytest.raises(ValueError, match="before binning raster steps"):
        calculate_wavelength_drift(binned)


def test_drift_requires_all_axes():
    raster = read_raster(CROP, spectral_windows="Mg II k 2796")
    for selection in (raster[0], raster[:, 1], raster[:, :, 1]):
        with pytest.raises(ValueError, match=r"retain.*scan.*step.*slit.*wavelength"):
            calculate_wavelength_drift(selection)


def test_memmap_drift_reads_only_selected_steps(monkeypatch):
    reads = []
    getitem = _mask._MappedArray.__getitem__

    def logged(self, item):
        reads.append(item[0])
        return getitem(self, item)

    monkeypatch.setattr(_mask._MappedArray, "__getitem__", logged)
    cube = read_raster(CROP, memmap=True)["Mg II k 2796"][0, :2]
    cube.mask = cube.mask | (np.arange(2)[:, None, None] == 1)
    assert not reads
    shifts = _line_shifts(cube, _wavelengths(cube), *_LINES["Ni I"])
    assert np.isfinite(shifts[0])
    assert np.isnan(shifts[1])
    assert sorted((s.start, s.stop) for s in reads) == [(0, 1), (1, 2)]


def test_memmap_drift_shares_data_and_mask_reads(raster_sg_files, raster_step_reads):
    key = "Mg II k 2796"
    window = read_raster(raster_sg_files, memmap=True, spectral_windows=key)[key]
    scan = window[1, 3:5]
    _line_shifts(scan, _wavelengths(scan), *_LINES["Ni I"])
    assert sorted(step for _, step in raster_step_reads) == [3, 4]


def test_dask_mask_on_scaled_data_is_applied():
    wavelengths = 1355.05 + 0.05 * np.arange(30)
    data = np.broadcast_to(50 * np.exp(-0.5 * ((wavelengths - 1355.62) / 0.04) ** 2), (2, 3, 30)).copy()
    data[..., 17] += 20  # a positive spike at the end of the fit range
    mask = np.zeros(data.shape, dtype=bool)
    mask[..., 17] = True
    cube = make_test_spectrogram_cube(data, wavelengths * u.AA)
    wavelength = _wavelengths(cube)
    unmasked = _line_shifts(cube, wavelength, *_LINES["O I"])
    cube.mask = da.from_array(mask)
    masked = _line_shifts(cube, wavelength, *_LINES["O I"])
    np.testing.assert_allclose(masked, -0.02, atol=1e-6)
    assert np.abs(masked - unmasked).min() > 1e-3
    cube.mask = mask
    np.testing.assert_array_equal(_line_shifts(cube, wavelength, *_LINES["O I"]), masked)


def test_memmap_data_give_the_same_table(drift_file):
    # memmap=True leaves the FITS integers, which are scaled to DN for the fit ranges only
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


@pytest.mark.remote_data
@pytest.mark.filterwarnings(f"ignore:.*{SHORT}")  # it spans 184 s
def test_whole_file_matches_idl():
    # Every step of the windows with the reference lines, cut to their fit ranges (see overview.txt)
    filename = pooch.retrieve(
        f"{IRISPY_DATA}/iris_l2_20130902_182935_4000005156_raster_t000_r00000_wavelength_drift.fits.gz",
        known_hash="c9f1166b18acae244c1ad9d015d04b2390e81adf8dd00edf5c012b0a5d726141",
    )
    assert_shifts_match_idl(calculate_wavelength_drift(read_raster(filename)), idl_reference("4000005156"))
