import copy

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.io import readsav

import astropy.units as u
from astropy.tests.helper import assert_quantity_allclose

from irispy.constants import SATURATION_LIMIT
from irispy.data.test import get_test_filepath
from irispy.io.spectrograph import read_raster
from irispy.mg_features import _center_vertex, _maxima, _peak_vertex, _peaks, _spline, calculate_mg_features
from irispy.tests.helpers import make_test_spectrogram_cube, mark_saturated

TEST_FILE = "mg_features/iris_l2_20130902_182935_4000005156_raster_t000_r00000_mg_features_test.fits"
WINDOWS = {"k": "Mg II k 2796", "h": "Mg II h 2803"}
# The values in iris_get_mg_features.pro
IDL_REST_WAVELENGTH = {"k": 2796.3509493 * u.AA, "h": 2803.5297192 * u.AA}


@pytest.fixture(scope="module")
def raster():
    # Steps 13, 32 and 57 of the file, with its Mg II window split into one window per line.
    return read_raster(get_test_filepath(TEST_FILE))


@pytest.mark.parametrize(("index", "line"), list(enumerate(WINDOWS)))
def test_matches_idl(raster, index, line):
    idl = readsav(get_test_filepath("mg_features/iris_get_mg_features_lev2_4000005156_r00000.sav"))
    expected = {key: idl[key][..., index].copy() for key in ("lc", "bp", "rp")}
    if line == "h":
        # IDL 9.2 interpolates through fill values. Use the results of irispy (km/s, DN) where this matters.
        expected["lc"][0, 112] = -1.136019, 61.182734
        expected["lc"][2, 8] = 3.083510, 10.615381
        expected["lc"][2, 727] = -5.455099, 38.453334
    _assert_features(raster[WINDOWS[line]][0], line, expected)


@pytest.mark.parametrize(("index", "line"), list(enumerate(WINDOWS)))
@pytest.mark.timeout(180)
def test_matches_live_idl(raster, idl_environment, index, line):
    cube = raster[WINDOWS[line]][0]
    # Use the same rows for both splines, from the first to the last measured row.
    rows = np.flatnonzero(~cube.mask.any(axis=(0, 2)))
    first, last = rows[0], rows[-1]
    cube = cube[:, first : last + 1]
    assert cube.shape[1] == 721
    assert not cube.mask.any()
    idl = idl_environment.run(
        """
        spec = readfits('{{ file }}', hdr, exten_no={{ index }} + 1)
        wave = (fxpar(hdr, 'CRVAL1') + (findgen(fxpar(hdr, 'NAXIS1')) + 1.0 - fxpar(hdr, 'CRPIX1')) $
          * fxpar(hdr, 'CDELT1')) / 10.
        lc = fltarr(2, {{ count }}, {{ steps }})
        bp = lc
        rp = lc
        for step = 0, {{ steps }} - 1 do begin
          iris_get_mg_features, spec[*, {{ first }}:{{ last }}, step], wave, [-40, 40], center, red, blue
          lc[*, *, step] = center[{{ index }}, *, *]
          bp[*, *, step] = blue[{{ index }}, *, *]
          rp[*, *, step] = red[{{ index }}, *, *]
        endfor
        """,
        args={
            "file": get_test_filepath(TEST_FILE),
            "index": index,
            "first": first,
            "last": last,
            "count": cube.shape[1],
            "steps": cube.shape[0],
        },
        save_vars=["lc", "bp", "rp"],
    )
    _assert_features(cube, line, idl)


def _assert_features(cube, line, expected):
    features = calculate_mg_features(cube, lines=(line,), rest_wavelength=IDL_REST_WAVELENGTH)
    missing = np.isnan(cube.data).any(axis=-1)  # IDL interpolates through fill values
    # Tolerances of the velocity in km/s and of the relative intensity. The line centers agree within 1.1e-4 km/s
    # and 1.0e-6. The peaks differ by up to 0.682 km/s and 0.049, because IDL extrapolates its spline at the peaks.
    # In up to a fifth of these faint spectra, IDL picks other peaks.
    for feature, key, velocity, intensity, share in [
        ("3", "lc", 1e-3, 1e-5, 1),
        ("2v", "bp", 0.7, 0.05, 0.75),
        ("2r", "rp", 0.7, 0.05, 0.75),
    ]:
        reference = np.where(missing[..., None], np.nan, expected[key])
        for i, (kind, rtol, atol) in enumerate([("velocity", 0, velocity), ("intensity", intensity, 0)]):
            name = f"{line}{feature}_{kind}"
            close = np.isclose(features[name].data, reference[..., i], rtol=rtol, atol=atol, equal_nan=True)
            assert close.mean() >= share, name


def test_output(raster):
    features = calculate_mg_features(raster["Mg II k 2796"][0], lines=("k",))
    assert features["k3_velocity"].unit == u.km / u.s
    assert features["k3_intensity"].unit == raster["Mg II k 2796"][0].unit
    assert set(features.aligned_axes.values()) == {(0, 1)}


def test_one_step_of_several_scans(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Mg II k 2796")["Mg II k 2796"]
    series = calculate_mg_features(cube[:, 3], lines=("k",))["k3_velocity"]
    assert (series.time == cube.time[:, 3]).all()
    for i in range(cube.shape[0]):
        scan = calculate_mg_features(cube[i], lines=("k",))["k3_velocity"]
        np.testing.assert_array_equal(series.data[i], scan.data[3])


@pytest.fixture
def both_lines(v34_sg_file):
    return read_raster(v34_sg_file, spectral_windows="Mg II k 2796")["Mg II k 2796"][0]


def test_both_lines(both_lines):
    features = calculate_mg_features(both_lines)
    separate = {key: value for line in "kh" for key, value in calculate_mg_features(both_lines, lines=(line,)).items()}
    assert list(features) == list(separate)
    for line in "kh":
        assert np.isfinite(features[f"{line}3_velocity"].data).any()
    for key, value in features.items():
        assert value.meta.rest_wavelength == {"k": 2796.352, "h": 2803.53}[key[0]] * u.AA
    for key, value in separate.items():
        np.testing.assert_array_equal(features[key].data, value.data)
    features = calculate_mg_features(both_lines, rest_wavelength={"k": 279.6354 * u.nm})
    assert features["k3_velocity"].meta.rest_wavelength.unit == u.AA
    assert_quantity_allclose(features["k3_velocity"].meta.rest_wavelength, 2796.354 * u.AA)
    assert features["h3_velocity"].meta.rest_wavelength == 2803.53 * u.AA
    for wrong in ({"Mg II k": 2796.354 * u.AA}, 2796.354 * u.AA):
        with pytest.raises(ValueError, match="must be a dictionary with the keys 'k' and/or 'h'"):
            calculate_mg_features(both_lines, rest_wavelength=wrong)


def test_saturated(both_lines):
    cube = both_lines
    plain = calculate_mg_features(cube)
    saturated = np.zeros(cube.data.shape, dtype=bool)
    saturated[1, 30, 111] = True  # Near the Mg II k line center.
    saturated[1, 31, 100] = True  # Outside the velocity range.
    cube.data[saturated] = SATURATION_LIMIT.value
    mark_saturated(cube, saturated)
    cube.data[1, 32, 111], cube.mask[1, 32, 111] = SATURATION_LIMIT.value, True  # Masked, but not marked.
    features = calculate_mg_features(cube)
    assert list(zip(*np.nonzero(features["k_saturated"].data), strict=True)) == [(1, 30)]
    assert not features["h_saturated"].data.any()
    assert np.isfinite(features["k3_velocity"].data[1, 31])
    for key, value in plain.items():
        if key.endswith("_saturated"):
            continue
        expected = value.data.copy()
        if key.startswith("k"):
            expected[1, [30, 32]] = np.nan
        np.testing.assert_array_equal(features[key].data, expected, err_msg=key)
        np.testing.assert_array_equal(features[key].mask, np.isnan(expected), err_msg=key)


def test_velocity_range(raster):
    cube = raster["Mg II k 2796"][0]
    features = calculate_mg_features(cube, lines=("k",), velocity_range=(-30_000, 30_000) * u.m / u.s)
    assert np.nanmax(np.abs(calculate_mg_features(cube, lines=("k",))["k2r_velocity"].data)) > 33
    for key in ("k2v_velocity", "k3_velocity", "k2r_velocity"):
        assert np.nanmax(np.abs(features[key].data)) <= 33  # the grid reaches 3 km/s beyond the range


def test_uncovered_line(raster):
    features = calculate_mg_features(raster["Mg II k 2796"][0])
    assert {key[0] for key in features} == {"k"}
    with pytest.raises(ValueError, match="does not cover Mg II h"):
        calculate_mg_features(raster["Mg II k 2796"][0], lines=("h",))


def test_missing_data(raster):
    cube = copy.deepcopy(raster["Mg II k 2796"][0])
    cube.data[1, 100, 10] = np.nan
    cube.mask[1, 200, 10] = True  # a finite pixel
    velocity = calculate_mg_features(cube, lines=("k",))["k3_velocity"].data
    assert np.isnan(velocity[1, [100, 200]]).all()
    assert np.isfinite(velocity[1, [99, 199]]).all()


def test_valid_centers_far_from_slit_end(raster):
    # Extrapolated far beyond the good line centers, the spline through them would overflow.
    cube = copy.deepcopy(raster["Mg II k 2796"][0])
    cube.data[:, 20:] = np.linspace(50, 100, cube.data.shape[-1])  # featureless
    cube.mask[:, 20:] = False
    velocity = calculate_mg_features(cube, lines=("k",))["k3_velocity"].data  # warnings are errors
    assert np.isfinite(velocity[:, :20]).any()
    assert np.isnan(velocity[:, 20:]).all()


def test_short_slit(raster):
    # As in IDL, the line centers are not smoothed along a slit shorter than the 17-pixel kernel.
    cube = copy.deepcopy(raster["Mg II k 2796"][0][:, 100:116])
    cube.data[:, 8, 2:] = cube.data[:, 8, :-2]  # its line center moves 5.5 km/s redward
    velocity = calculate_mg_features(cube, lines=("k",))["k3_velocity"].data
    alone = calculate_mg_features(cube[:, 8:9], lines=("k",))["k3_velocity"].data
    np.testing.assert_array_equal(velocity[:, 8:9], alone)


def test_unsupported_cube(raster):
    cube = raster["Mg II k 2796"]
    with pytest.raises(ValueError, match="step, slit, wavelength"):
        calculate_mg_features(cube)
    for row in (cube[:, :, 450], cube[0, :, 450]):
        with pytest.raises(ValueError, match="slit axis"):
            calculate_mg_features(row, lines=("k",))
    reversed_cube = make_test_spectrogram_cube(cube[0].data[..., ::-1], cube.spectral_axis[::-1], unit=cube.unit)
    with pytest.raises(ValueError, match="wavelengths must increase"):
        calculate_mg_features(reversed_cube, lines=("k",))


@pytest.mark.parametrize(
    ("velocity_range", "match"),
    [
        ((40, -40), "two increasing velocities"),
        (40, "two increasing velocities"),
        ((-0.1, 0.1), "Too few wavelength points of Mg II k"),
    ],
)
def test_invalid_velocity_range(raster, velocity_range, match):
    with pytest.raises(ValueError, match=match):
        calculate_mg_features(raster["Mg II k 2796"][0], velocity_range=velocity_range * u.km / u.s)


def test_invalid_line_name(raster):
    with pytest.raises(ValueError, match="lines must be 'k', 'h' or both, not 'Mg II k'"):
        calculate_mg_features(raster["Mg II k 2796"][0], lines="Mg II k")


def test_maxima():
    # As in lclxtrem.pro, a maximum is dropped only near a kept one of larger absolute value.
    x = np.arange(40)
    bumps = 3 * np.exp(-((x - 5) ** 2) / 2), 2 * np.exp(-((x - 13) ** 2) / 2), np.exp(-((x - 21) ** 2) / 2)
    np.testing.assert_array_equal(np.flatnonzero(_maxima(sum(bumps)[np.newaxis])), [5, 21])
    # With no turning point, the highest value counts.
    np.testing.assert_array_equal(np.flatnonzero(_maxima(x[np.newaxis] * 1.0)), [39])


def test_parabola_vertices():
    grid = np.linspace(-10, 10, 201)
    # Both vertices are between grid points. The second is near the start of the grid, where only 5 points
    # can be fitted. The asymmetric term makes the fit depend on which points are used.
    vertices = np.array([0.237, -9.863])
    offset = grid - vertices[:, np.newaxis]
    spectra = 2 + 3 * offset**2 + offset**3 * np.exp(-(offset**2))
    minimum = _center_vertex(grid, spectra, vertices, np.array([15, 15]))
    lowest = np.argmin(spectra, axis=-1)
    for row, points in enumerate([np.arange(lowest[0] - 3, lowest[0] + 4), np.arange(lowest[1] + 4)]):
        a2, a1, a0 = np.polyfit(grid[points] - grid[lowest[row]], spectra[row, points], 2)
        vertex = -a1 / (2 * a2)
        np.testing.assert_allclose(minimum[row], [grid[lowest[row]] + vertex, a0 - a2 * vertex**2], atol=1e-10)
    spectra = np.tile(5 - 2 * (grid - 0.237) ** 2, (2, 1))
    maximum = _peak_vertex(grid, spectra, (spectra == spectra.max()) & [[True], [False]])
    np.testing.assert_allclose(maximum, [[0.237, 5], [np.nan, np.nan]], atol=1e-10)


def test_peaks():
    grid = np.linspace(-40, 40, 161)
    spectra = np.zeros((4, grid.size))
    maxima = np.zeros(spectra.shape, dtype=bool)
    # Row 0 has five maxima, as in a faint spectrum, where IDL takes -15 and -10 km/s. Row 1 has two maxima redward
    # of its center at -25 km/s, row 2 has one redward of its center at 0 km/s, and row 3 has none.
    for row, velocities, heights in [
        (0, [-38, -15, -10, 2, 15], [1, 5, 4, 2, 3]),
        (1, [-20, 10], [2, 1]),
        (2, [10], [1]),
    ]:
        index = np.searchsorted(grid, velocities)
        spectra[row, index], maxima[row, index] = heights, True
    blue, red = _peaks(grid, spectra, maxima, np.array([4.5, -25.0, 0.0, 0.0]))
    np.testing.assert_array_equal(blue, [[-15, 5], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]])
    np.testing.assert_array_equal(red, [[15, 3], [-20, 2], [10, 1], [np.nan, np.nan]])


@pytest.fixture(scope="module")
def idl_spline():
    return readsav(get_test_filepath("mg_features/idl_spline.sav"))


def test_spline_matches_idl(idl_spline):
    for tension in (0, 1):
        spline = _spline(idl_spline["x"], idl_spline["y"], idl_spline["t"], tension=tension)
        np.testing.assert_allclose(spline, idl_spline[f"tension_{tension}"], atol=1e-8)


def test_spline_uneven_knots(idl_spline):
    # At tension 0, this is a cubic spline whose end slopes are those of parabolas through the three knots at
    # each end. IDL's SPLINE uses the diagonal of the first interval in the last row of its system. That is
    # correct only for evenly spaced knots, and here its values are off by up to 2.3.
    x, y, t = (idl_spline[f"uneven_{name}"] for name in "xyt")
    spline = _spline(x, y, t, tension=0)
    np.testing.assert_allclose(spline, CubicSpline(x, y, bc_type=((1, 2), (1, 7 / 6)))(t), atol=1e-6)
    assert np.abs(spline - idl_spline["uneven_tension_0"]).max() > 2
    assert np.abs(_spline(x, y, t, tension=1) - idl_spline["uneven_tension_1"]).max() > 1
