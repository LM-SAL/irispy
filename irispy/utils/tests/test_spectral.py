import numpy as np
import pytest

import astropy.units as u
from astropy.nddata import InverseVariance, StdDevUncertainty, VarianceUncertainty
from astropy.time import Time

from irispy.tests.helpers import make_test_spectrogram_cube, mark_saturated
from irispy.utils._spectral import _to_unit, in_windows, make_map_cube, standard_deviation
from irispy.utils.constants import DN_UNIT
from irispy.utils.moments import average_window, calculate_moments
from irispy.utils.red_blue import RBAQualityFlag, calculate_red_blue_asymmetry
from irispy.utils.spectrograph import radiometric_calibration, subtract_background
from irispy.utils.utils import _boolean_mask

# Each takes the Si IV 1403 window and returns its cubes by name
ANALYSES = {
    "moments": lambda cube: calculate_moments(cube, velocity_range=(-300, 300) * u.km / u.s, min_intensity=1 * u.DN),
    "average": lambda cube: {"average": average_window(cube, [1402, 1404] * u.AA)},
    "red_blue": calculate_red_blue_asymmetry,
    "background": lambda cube: {"background": subtract_background(cube, [[1401.5, 1402.2], [1403.4, 1405]] * u.AA)},
    "calibration": lambda cube: {"calibration": radiometric_calibration(cube)},
}
every_analysis = pytest.mark.parametrize("analyze", ANALYSES.values(), ids=ANALYSES)


def assert_same_results(results, expected, item=...):
    assert list(results) == list(expected)
    for name, result in results.items():
        whole = expected[name]
        assert result.unit == whole.unit
        np.testing.assert_allclose(result.data, whole.data[item], rtol=1e-6, err_msg=name)
        np.testing.assert_array_equal(_boolean_mask(result), _boolean_mask(whole)[item], err_msg=name)
        if whole.uncertainty is None:
            assert result.uncertainty is None
        else:
            sigma = standard_deviation(result)
            np.testing.assert_allclose(sigma, whole.uncertainty.array[item], rtol=1e-6, err_msg=name)


@every_analysis
@pytest.mark.parametrize(
    "item", [np.s_[:], np.s_[1], np.s_[1, 1], np.s_[:, 1]], ids=["all scans", "one scan", "one exposure", "one step"]
)
def test_analyses_treat_scans_and_exposures_alone(si_iv_scans, analyze, item):
    results = analyze(si_iv_scans[item])
    assert_same_results(results, analyze(si_iv_scans), item)
    for result in results.values():
        assert np.all(result.time == si_iv_scans.time[item])


@every_analysis
@pytest.mark.parametrize("form", ["trailing axis", "integers"])
def test_analyses_take_any_form_of_mask(si_iv_scans, analyze, form):
    trailing = np.arange(si_iv_scans.shape[-1]) % 6 == 1
    si_iv_scans.mask = np.broadcast_to(trailing, si_iv_scans.shape).copy()
    data = si_iv_scans.data.copy()
    expected = analyze(si_iv_scans)
    # `~` complements integers bitwise
    mask = trailing if form == "trailing axis" else si_iv_scans.mask.astype(np.uint8)
    si_iv_scans.mask = mask
    assert_same_results(analyze(si_iv_scans), expected)
    assert si_iv_scans.mask is mask
    np.testing.assert_array_equal(si_iv_scans.data, data)


@every_analysis
def test_analyses_take_a_variance(si_iv_scans, analyze):
    expected = analyze(si_iv_scans)
    si_iv_scans.uncertainty = si_iv_scans.uncertainty.represent_as(VarianceUncertainty)
    assert_same_results(analyze(si_iv_scans), expected)


@pytest.mark.parametrize("name", ["moments", "average", "red_blue"])
def test_analyses_blank_saturated_spectra(si_iv_scans, name):
    saturated = np.zeros(si_iv_scans.shape, dtype=bool)
    saturated[1, 0, 1, np.argmin(np.abs(si_iv_scans.spectral_axis - 1402.77 * u.AA))] = True
    others = ~saturated.any(axis=-1)
    expected = ANALYSES[name](si_iv_scans)
    mark_saturated(si_iv_scans, saturated)
    results = ANALYSES[name](si_iv_scans)
    assert si_iv_scans.meta["saturated"].sum() == 1
    for key, result in results.items():
        assert "saturated" not in result.meta
        assert result.meta.spectral_window == "Si IV 1403"
        np.testing.assert_array_equal(result.data[others], expected[key].data[others], err_msg=key)
        if key in {"saturated", "quality"}:
            assert result.data[1, 0, 1] == {"saturated": True, "quality": RBAQualityFlag.SATURATED}[key]
        else:
            assert np.isnan(result.data[1, 0, 1]), key
            assert result.mask[1, 0, 1], key


@pytest.mark.parametrize(
    ("dn", "unit"),
    [(u.DN, DN_UNIT["FUV"]), (u.DN / u.s, DN_UNIT["NUV"] / u.s), (u.DN * u.AA, DN_UNIT["FUV"] * u.AA)],
)
def test_to_unit_reads_dn_as_the_dn_of_the_data(dn, unit):
    assert _to_unit(75 * dn, unit, "threshold") == 75 * unit


def test_to_unit_names_the_argument():
    with pytest.raises(TypeError, match="threshold must be an astropy Quantity"):
        _to_unit(75, DN_UNIT["FUV"], "threshold")
    with pytest.raises(u.UnitConversionError, match="threshold must be in units convertible to erg"):
        _to_unit(75 * u.DN, u.erg, "threshold")


@pytest.mark.parametrize("windows", [[[1, 2], [10, 11]], [[10, 11], [1, 2]]])
def test_in_windows_ignores_unavailable_windows(windows):
    wavelengths = np.arange(5) * u.nm
    np.testing.assert_array_equal(in_windows(wavelengths, u.Quantity(windows, u.nm)), [False, True, True, False, False])


def test_in_windows_rejects_empty_union():
    with pytest.raises(ValueError, match="No wavelengths"):
        in_windows(np.arange(5) * u.nm, [[10, 11], [20, 21]] * u.nm)


@pytest.mark.parametrize(
    "uncertainty",
    [
        None,
        StdDevUncertainty(2.0),
        InverseVariance(np.full((1, 1, 3), 0.25)),
        StdDevUncertainty(np.full((1, 1, 3), 2000.0), unit=u.DN / 1000),
    ],
)
def test_standard_deviation(uncertainty):
    cube = make_test_spectrogram_cube(np.ones((1, 1, 3)), np.arange(3) * u.nm, uncertainty=uncertainty)
    sigma = standard_deviation(cube)
    if uncertainty is None:
        assert sigma is None
    else:
        np.testing.assert_allclose(sigma, np.full((1, 1, 3), 2.0))


def test_standard_deviation_of_a_plain_array():
    # NDCube keeps an array without a type as an UnknownUncertainty, which could be a variance.
    cube = make_test_spectrogram_cube(np.ones((1, 1, 3)), np.arange(3) * u.nm, uncertainty=np.ones((1, 1, 3)))
    with pytest.raises(TypeError, match="UnknownUncertainty"):
        standard_deviation(cube)


def test_make_map_cube_preserves_independent_coordinates():
    cube = make_test_spectrogram_cube(np.ones((3, 4, 2)), [1402.77, 1402.80] * u.AA)
    times = Time("2026-10-07") + np.arange(3) * u.s
    cube.extra_coords.add("time", 0, times, physical_types="time")
    template = cube[..., 0]
    template.global_coords.add("reference_time", "time", times[0])
    values = np.ones(template.shape)
    maps = [make_map_cube(template, values, u.km / u.s) for _ in range(2)]
    for output in maps:
        assert output.wcs is template.wcs
        assert output.global_coords["reference_time"] == times[0]
        output_times = output.axis_world_coords("time", wcs=output.extra_coords)[0]
        np.testing.assert_allclose(output_times.unix, times.unix, rtol=0, atol=1e-6)
        sliced = output[1:, :]
        sliced_times = sliced.axis_world_coords("time", wcs=sliced.extra_coords)[0]
        np.testing.assert_allclose(sliced_times.unix, times[1:].unix, rtol=0, atol=1e-6)

    maps[0].extra_coords.add("exposure", 0, np.ones(3) * u.s, physical_types="time.duration")
    maps[0].global_coords.remove("reference_time")
    for unchanged in (template, maps[1]):
        assert unchanged.extra_coords.keys() == ("time",)
        assert unchanged.global_coords["reference_time"] == times[0]
