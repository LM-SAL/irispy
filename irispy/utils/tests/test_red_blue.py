import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.stats import norm

import astropy.units as u
from astropy import constants
from astropy.coordinates import SpectralCoord
from astropy.tests.helper import assert_quantity_allclose

from irispy.data.test import get_test_filepath
from irispy.io import read_raster
from irispy.spectrograph import RasterCollection, SpectrogramCube
from irispy.tests.helpers import figure_test, make_test_spectrogram_cube, mark_saturated
from irispy.utils.constants import SATURATION_LIMIT
from irispy.utils.red_blue import RBAQualityFlag, calculate_red_blue_asymmetry
from irispy.utils.spectrograph import radiometric_calibration, subtract_background

REST_WAVELENGTH = 140.277 * u.nm


def _wavelengths_from_velocity(velocity):
    return REST_WAVELENGTH * (1 + velocity / constants.c.to(u.km / u.s))


def _flat_wing_profile(velocity, *, red_excess=0, blue_excess=0):
    profile = np.ones(velocity.shape, dtype=float)
    profile[np.isclose(velocity.to_value(u.km / u.s), 0)] = 10
    red = (velocity >= 50 * u.km / u.s) & (velocity <= 150 * u.km / u.s)
    blue = (velocity >= -150 * u.km / u.s) & (velocity <= -50 * u.km / u.s)
    profile[red] += red_excess
    profile[blue] += blue_excess
    return profile


def test_calculate_red_blue_asymmetry_red_and_blue_signs():
    velocity = np.arange(-200, 201, 10) * u.km / u.s
    wavelengths = _wavelengths_from_velocity(velocity)
    red_profile = _flat_wing_profile(velocity, red_excess=2)
    blue_profile = _flat_wing_profile(velocity, blue_excess=3)
    data = np.stack([red_profile, blue_profile]).reshape(1, 2, -1)
    cube = make_test_spectrogram_cube(data, wavelengths)

    result = calculate_red_blue_asymmetry(cube, rest_wavelength=REST_WAVELENGTH)

    assert isinstance(result, RasterCollection)
    assert set(result.keys()) == {"red_blue_asymmetry", "quality"}
    assert_quantity_allclose(result["red_blue_asymmetry"].data[0, 0] * u.one, 0.2 * u.one)
    assert_quantity_allclose(result["red_blue_asymmetry"].data[0, 1] * u.one, -0.3 * u.one)
    assert result["quality"].unit == u.dimensionless_unscaled
    assert RBAQualityFlag(result["quality"].data[0, 0]) is RBAQualityFlag.OK
    assert RBAQualityFlag(result["quality"].data[0, 0]).description == "ok"


def test_calculate_red_blue_asymmetry_flags_a_masked_wing():
    velocity = np.arange(-200, 201, 10) * u.km / u.s
    wavelengths = _wavelengths_from_velocity(velocity)
    profile = _flat_wing_profile(velocity, red_excess=1000)
    data = profile.reshape(1, 1, -1)
    cube = make_test_spectrogram_cube(data, wavelengths)
    cube.mask = np.zeros(cube.shape, dtype=bool)
    red = (velocity >= 50 * u.km / u.s) & (velocity <= 150 * u.km / u.s)
    cube.mask[..., red] = True

    result = calculate_red_blue_asymmetry(cube, rest_wavelength=REST_WAVELENGTH)
    assert result["quality"].data[0, 0] == RBAQualityFlag.INCOMPLETE_WINGS


def test_calculate_red_blue_asymmetry_output_does_not_inherit_first_wavelength_mask():
    velocity = np.arange(-200, 201, 10) * u.km / u.s
    wavelengths = _wavelengths_from_velocity(velocity)
    profile = _flat_wing_profile(velocity, red_excess=2)
    data = np.stack([profile, profile]).reshape(1, 2, -1)
    cube = make_test_spectrogram_cube(data, wavelengths)
    cube.mask = np.zeros(cube.shape, dtype=bool)
    cube.mask[0, 0, 0] = True
    cube.mask[0, 1, :] = True

    result = calculate_red_blue_asymmetry(cube, rest_wavelength=REST_WAVELENGTH)
    assert np.isfinite(result["red_blue_asymmetry"].data[0, 0])
    assert not result["red_blue_asymmetry"].mask[0, 0]
    assert result["quality"].data[0, 0] == 0
    assert result["quality"].mask[0, 1]
    assert RBAQualityFlag(result["quality"].data[0, 1]) is RBAQualityFlag.NO_FINITE_DATA


def test_calculate_red_blue_asymmetry_requires_wavelength_axis(bursts_si_iv_raster):
    cube = bursts_si_iv_raster[..., 3]
    with pytest.raises(ValueError, match="Could not identify a spectral wavelength axis"):
        calculate_red_blue_asymmetry(cube, rest_wavelength=REST_WAVELENGTH)


def test_red_blue_asymmetry_omits_uncertainties(v34_sg_file):
    line = "Mg II k 2796"
    cube = read_raster(v34_sg_file, spectral_windows=line, uncertainty=True)[line][0, 0]
    result = calculate_red_blue_asymmetry(cube)
    assert cube.uncertainty is not None
    cube.uncertainty = None
    reference = calculate_red_blue_asymmetry(cube)
    for name in result:
        assert result[name].uncertainty is None
        np.testing.assert_array_equal(result[name].data, reference[name].data, err_msg=name)
        np.testing.assert_array_equal(result[name].mask, reference[name].mask, err_msg=name)


def test_calculate_red_blue_asymmetry_centers_profiles_on_peak():
    velocity = np.arange(-200, 201, 10) * u.km / u.s
    wavelengths = _wavelengths_from_velocity(velocity)
    profile = np.ones(velocity.shape, dtype=float)
    peak_wvl = _wavelengths_from_velocity(30 * u.km / u.s)
    sigma_wvl = abs(_wavelengths_from_velocity(10 * u.km / u.s) - peak_wvl).value
    profile += 9 * np.exp(-0.5 * ((wavelengths.value - peak_wvl.value) / sigma_wvl) ** 2)
    profile[(velocity >= 50 * u.km / u.s) & (velocity <= 150 * u.km / u.s)] += 2
    data = profile.reshape(1, 1, -1)
    cube = make_test_spectrogram_cube(data, wavelengths)

    result = calculate_red_blue_asymmetry(
        cube,
        rest_wavelength=REST_WAVELENGTH,
        velocity_range=(50, 150) * u.km / u.s,
    )
    assert result["red_blue_asymmetry"].data[0, 0] > 0
    assert np.isfinite(result["red_blue_asymmetry"].data[0, 0])


@pytest.mark.parametrize("velocity_range", [(25, 75), (50, 150)])
def test_calculate_red_blue_asymmetry_symmetric_line_between_pixels(velocity_range):
    # The 5.44 km/s pixels of the Si IV gallery cutout, and lines shifted across one pixel
    velocity = np.arange(-80, 81) * 5.44
    shift = 30 + 5.44 * np.linspace(0, 1, 5)[:, None, None]
    width = np.array([20, 30, 40])[:, None]
    data = 100 * np.exp(-(((velocity - shift) / width) ** 2))
    cube = make_test_spectrogram_cube(data, _wavelengths_from_velocity(velocity * u.km / u.s))

    result = calculate_red_blue_asymmetry(
        cube, rest_wavelength=REST_WAVELENGTH, velocity_range=velocity_range * u.km / u.s
    )
    assert np.abs(result["red_blue_asymmetry"].data).max() < 0.002


def test_raster_gwcs_red_blue_profile_times(sns_sg_file):
    raster = read_raster(sns_sg_file, spectral_windows="Si IV 1403")
    cube = raster["Si IV 1403"][0][2:6, 10:12]
    for spectra in (cube, cube[1]):
        result = calculate_red_blue_asymmetry(spectra)
        for product in result.values():
            assert product.time.shape == spectra.time.shape
            assert_quantity_allclose((product.time - spectra.time).to(u.s), 0 * u.s, atol=1 * u.ns)


def test_calculate_red_blue_asymmetry_continuum_subtraction():
    velocity = np.arange(-200, 201, 10) * u.km / u.s
    wavelengths = _wavelengths_from_velocity(velocity)
    profile = _flat_wing_profile(velocity, red_excess=2)
    data = (profile + 5).reshape(1, 1, -1)
    cube = make_test_spectrogram_cube(data, wavelengths)

    result_without = calculate_red_blue_asymmetry(cube, rest_wavelength=REST_WAVELENGTH)

    continuum_wavelengths = (
        u.Quantity([[wavelengths[0].value, wavelengths[2].value], [wavelengths[-3].value, wavelengths[-1].value]])
        * wavelengths.unit
    )
    result_with = calculate_red_blue_asymmetry(
        subtract_background(cube, continuum_wavelengths, degree=0),
        rest_wavelength=REST_WAVELENGTH,
    )
    rba_without = result_without["red_blue_asymmetry"].data[0, 0]
    rba_with = result_with["red_blue_asymmetry"].data[0, 0]
    assert np.isfinite(rba_with)
    assert_quantity_allclose(rba_with * u.one, (2 / 9) * u.one)
    assert not np.isclose(rba_without, rba_with)


@figure_test
def test_calculate_red_blue_asymmetry_continuum_figure():
    velocity = np.arange(-200, 201, 10) * u.km / u.s
    wavelengths = _wavelengths_from_velocity(velocity)
    profile = _flat_wing_profile(velocity, red_excess=2)
    cube = make_test_spectrogram_cube((profile + 5).reshape(1, 1, -1), wavelengths)
    continuum_wavelengths = (
        u.Quantity([[wavelengths[0].value, wavelengths[2].value], [wavelengths[-3].value, wavelengths[-1].value]])
        * wavelengths.unit
    )

    subtracted = subtract_background(cube, continuum_wavelengths, degree=0)

    result_without = calculate_red_blue_asymmetry(cube, rest_wavelength=REST_WAVELENGTH)
    result_with = calculate_red_blue_asymmetry(subtracted, rest_wavelength=REST_WAVELENGTH)
    rba_without = float(result_without["red_blue_asymmetry"].data[0, 0])
    rba_with = float(result_with["red_blue_asymmetry"].data[0, 0])
    assert_quantity_allclose(rba_without * u.one, (2 / 15) * u.one)
    assert_quantity_allclose(rba_with * u.one, (2 / 9) * u.one)

    velocities = velocity.to_value(u.km / u.s)
    v_low, v_high = 50, 150

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    axes[0].plot(velocities, cube.data[0, 0], "o-", color="0.2", markersize=3, label="Input + continuum")
    axes[0].plot(velocities, subtracted.data[0, 0], "o-", color="C3", markersize=3, label="Continuum subtracted")
    axes[0].axvspan(-v_high, -v_low, color="C0", alpha=0.12)
    axes[0].axvspan(v_low, v_high, color="C3", alpha=0.12)
    axes[0].set(xlabel="Velocity [km/s]", ylabel="Intensity [DN]", title="Profiles")
    axes[0].legend(fontsize=8)

    axes[1].bar(["Raw", "Subtracted"], [rba_without, rba_with], color=["0.5", "C3"])
    axes[1].axhline(0, color="0.2", linewidth=0.8)
    axes[1].set(ylabel="Red-Blue Asymmetry", title="Continuum correction")
    axes[1].set_ylim(0, 0.26)

    return fig


def test_calculate_red_blue_asymmetry_flags_incomplete_wings():
    velocity = np.arange(-200, 201, 10) * u.km / u.s
    wavelengths = _wavelengths_from_velocity(velocity)
    profile = np.ones(velocity.shape, dtype=float)
    profile += 9 * np.exp(-0.5 * ((velocity.to_value(u.km / u.s) - 80) / 10) ** 2)
    data = profile.reshape(1, 1, -1)
    cube = make_test_spectrogram_cube(data, wavelengths)

    result = calculate_red_blue_asymmetry(
        cube,
        rest_wavelength=REST_WAVELENGTH,
        velocity_range=(50, 150) * u.km / u.s,
    )
    assert RBAQualityFlag(result["quality"].data[0, 0]) is RBAQualityFlag.INCOMPLETE_WINGS
    assert np.isnan(result["red_blue_asymmetry"].data[0, 0])


def test_calculate_red_blue_asymmetry_flags_low_signal():
    velocity = np.arange(-200, 201, 10) * u.km / u.s
    wavelengths = _wavelengths_from_velocity(velocity)
    cube = make_test_spectrogram_cube(_flat_wing_profile(velocity, red_excess=2).reshape(1, 1, -1), wavelengths)
    result = calculate_red_blue_asymmetry(cube, rest_wavelength=REST_WAVELENGTH, min_intensity=15 * u.DN)
    assert RBAQualityFlag(result["quality"].data[0, 0]) is RBAQualityFlag.LOW_SIGNAL
    assert np.isnan(result["red_blue_asymmetry"].data[0, 0])


def test_calculate_red_blue_asymmetry_min_intensity_in_dn(sns_sg_file):
    cube = read_raster(sns_sg_file, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    with pytest.raises(TypeError, match="min_intensity"):
        calculate_red_blue_asymmetry(cube, min_intensity=75)
    for data, threshold in ((cube, 75 * u.DN), (cube.apply_exposure_time_correction(), 75 * u.DN / u.s)):
        quality = calculate_red_blue_asymmetry(data, min_intensity=threshold)["quality"]
        expected = calculate_red_blue_asymmetry(data, min_intensity=75 * data.unit)
        assert 0 < np.count_nonzero(quality.data == RBAQualityFlag.LOW_SIGNAL) < quality.data.size
        np.testing.assert_array_equal(quality.data, expected["quality"].data)


def test_calculate_red_blue_asymmetry_flags_saturated():
    velocity = np.arange(-200, 201, 10) * u.km / u.s
    wavelengths = _wavelengths_from_velocity(velocity)
    data = np.tile(_flat_wing_profile(velocity, red_excess=2), (1, 2, 1))
    mask = np.zeros(data.shape, dtype=bool)
    data[0, 0, 20] = data[0, 1, 5] = SATURATION_LIMIT.value
    mask[0, 1, 5] = True  # masked, but not marked, so not saturated
    cube = make_test_spectrogram_cube(data, wavelengths, mask=mask)
    saturated = np.zeros(data.shape, dtype=bool)
    saturated[0, 0, 20] = True  # the peak, marked as the readers mark clipped pixels
    mark_saturated(cube, saturated)
    result = calculate_red_blue_asymmetry(cube, rest_wavelength=REST_WAVELENGTH)
    assert RBAQualityFlag(result["quality"].data[0, 0]) is RBAQualityFlag.SATURATED
    assert np.isnan(result["red_blue_asymmetry"].data[0, 0])
    assert RBAQualityFlag(result["quality"].data[0, 1]) is RBAQualityFlag.INCOMPLETE_WINGS


def _varied_cube():
    """
    Six noisy Gaussians at different velocities with gaps and a masked pixel.
    """
    velocity = np.arange(-200, 201, 10) * u.km / u.s
    rng = np.random.default_rng(1)
    centers = rng.normal(0, 30, (2, 3, 1))
    data = 100 * np.exp(-(((velocity.to_value(u.km / u.s) - centers) / 25) ** 2)) + rng.normal(0, 1, (2, 3, 41))
    data[0, 1, 3] = np.nan  # a gap
    data[1, 2, 30] = np.nan
    mask = np.zeros(data.shape, dtype=bool)
    mask[1, 1, 7] = True
    return make_test_spectrogram_cube(data, _wavelengths_from_velocity(velocity), mask=mask)


def test_calculate_red_blue_asymmetry_pixels_are_independent(monkeypatch):
    # Split the six profiles between two chunks
    monkeypatch.setattr("irispy.utils.red_blue._CHUNK_ROWS", 4)
    cube = _varied_cube()
    saturated = np.zeros(cube.shape, dtype=bool)
    saturated[1, 1, cube.shape[-1] // 2] = True
    mark_saturated(cube, saturated)
    result = calculate_red_blue_asymmetry(cube, rest_wavelength=REST_WAVELENGTH)
    flags = {RBAQualityFlag.OK, RBAQualityFlag.INCOMPLETE_WINGS, RBAQualityFlag.SATURATED}
    assert set(np.unique(result["quality"].data)) == flags
    for i, j in np.ndindex(2, 3):
        alone = calculate_red_blue_asymmetry(cube[i : i + 1, j : j + 1], rest_wavelength=REST_WAVELENGTH)
        for name in result:
            np.testing.assert_allclose(result[name].data[i, j], alone[name].data[0, 0], rtol=1e-12, err_msg=name)


def test_calculate_red_blue_asymmetry_real_cube_shape_and_coords(sns_sg_file):
    raster = read_raster(sns_sg_file, spectral_windows="C II 1336")
    cube = raster["C II 1336"][0]
    result = calculate_red_blue_asymmetry(cube)
    assert set(result) == {"red_blue_asymmetry", "quality"}
    assert result["red_blue_asymmetry"].shape == cube.shape[:-1]
    assert (result["red_blue_asymmetry"].time == cube.time).all()
    for item in (np.s_[0:3], np.s_[:, 10:20]):
        for name, sliced in result[item].items():
            np.testing.assert_array_equal(sliced.data, result[name].data[item], err_msg=name)


def _crop(cube, limits):
    return cube.crop(*([SpectralCoord(wavelength * u.AA), None, None] for wavelength in limits))


def test_calculate_red_blue_asymmetry_of_a_cube_built_by_hand(sns_sg_file):
    # As glue-solar builds one: the coordinates of a raster without the metadata of the reader
    cube = read_raster(sns_sg_file, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    by_hand = SpectrogramCube(cube.data, cube.wcs, unit=cube.unit, mask=cube.mask)
    expected, result = (
        calculate_red_blue_asymmetry(each, rest_wavelength=1402.77 * u.AA, velocity_range=(25, 75) * u.km / u.s)
        for each in (cube, by_hand)
    )
    assert (expected["quality"].data == RBAQualityFlag.OK).any()
    np.testing.assert_array_equal(result["quality"].data, expected["quality"].data)
    np.testing.assert_array_equal(result["red_blue_asymmetry"].data, expected["red_blue_asymmetry"].data)


def test_calculate_red_blue_asymmetry_default_rest_wavelength(raster_sg_file):
    """
    A crop of the Mg II k window to Mg II h is measured from Mg II h.
    """
    mg = read_raster(raster_sg_file, spectral_windows="Mg II k 2796")["Mg II k 2796"][0]
    with pytest.raises(ValueError, match="Pass rest_wavelength"):
        calculate_red_blue_asymmetry(_crop(mg, (2798.6, 2805)))
    cube = _crop(mg, (2802, 2805))
    result = calculate_red_blue_asymmetry(cube)["red_blue_asymmetry"]
    expected = calculate_red_blue_asymmetry(cube, rest_wavelength=2803.53 * u.AA)
    assert_quantity_allclose(result.meta["rba_rest_wavelength"] * u.nm, 2803.53 * u.AA)
    np.testing.assert_allclose(result.data, expected["red_blue_asymmetry"].data, rtol=1e-12)


def test_calculate_red_blue_asymmetry_rejects_rest_wavelength_outside_cube(raster_sg_file):
    """
    A wing crop of the Mg II k window, which defaults to Mg II k, has no pixel to take
    the peak from.
    """
    cube = _crop(read_raster(raster_sg_file)["Mg II k 2796"][0], (2800, 2802))
    with pytest.raises(
        ValueError,
        match=r"No wavelength of the cube \(2799.91 to 2801.95 Å\) lies within velocity_range\[1\]=150.0 km/s "
        r"of rest_wavelength=2796.352 Å",
    ):
        calculate_red_blue_asymmetry(cube)


def test_red_blue_asymmetry_at_a_measured_zero_peak():
    path = get_test_filepath("data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r00067_test.fits")
    line = "Si IV 1403"
    spectrum = read_raster(path, spectral_windows=line)[line][0, 2, 86:87]
    # The brightest pixel in the search range is zero, with positive samples outside it.
    result = calculate_red_blue_asymmetry(spectrum)
    assert result["quality"].data[0] == RBAQualityFlag.NO_POSITIVE_PEAK
    assert np.isnan(result["red_blue_asymmetry"].data[0])


def test_red_blue_asymmetry_is_independent_of_radiance_units(v34_sg_file):
    cube = read_raster(v34_sg_file, spectral_windows="Mg II k 2796")["Mg II k 2796"]
    # Most peaks in this observation are below 1e-8 in SI units.
    radiance = radiometric_calibration(cube).to(
        u.W / u.m**2 / u.Hz / u.sr, equivalencies=u.spectral_density(cube.spectral_axis)
    )
    si = calculate_red_blue_asymmetry(radiance)
    jy = calculate_red_blue_asymmetry(radiance.to(u.Jy / u.sr))

    assert np.all(si["quality"].data == RBAQualityFlag.OK)
    np.testing.assert_array_equal(si["quality"].data, jy["quality"].data)
    a, b = si["red_blue_asymmetry"], jy["red_blue_asymmetry"]
    np.testing.assert_allclose(a.data, b.data, equal_nan=False)


def test_calculate_red_blue_asymmetry_peak_within_velocity_range(v34_sg_file):
    """
    Mg II h measured in the Mg II k window, where Mg II k is brighter, gives what a crop
    to Mg II h gives, min_intensity included.
    """
    cube = read_raster(v34_sg_file)["Mg II k 2796"][0]
    kwargs = {
        "rest_wavelength": 2803.53 * u.AA,
        "velocity_range": (25, 75) * u.km / u.s,
        "min_intensity": 300 * u.DN,
    }
    result = calculate_red_blue_asymmetry(cube, **kwargs)
    expected = calculate_red_blue_asymmetry(_crop(cube, (2800, 2806)), **kwargs)
    assert set(np.unique(result["quality"].data)) == {RBAQualityFlag.OK, RBAQualityFlag.LOW_SIGNAL}
    np.testing.assert_array_equal(result["quality"].data, expected["quality"].data)
    np.testing.assert_allclose(result["red_blue_asymmetry"].data, expected["red_blue_asymmetry"].data, rtol=1e-10)


def test_calculate_red_blue_asymmetry_flags_saturated_near_peak(v34_sg_file):
    """
    A saturated pixel flags a profile within velocity_range[1] of rest_wavelength, where
    the peak is looked for, or within velocity_range[1] of the peak: one at Mg II h does
    not flag the Mg II k measurement.
    """
    cube = read_raster(v34_sg_file)["Mg II k 2796"][0]
    velocity = cube.axis_world_coords("em.wl")[0].to_value(
        u.km / u.s, doppler_rest=cube.meta.rest_wavelength, doppler_convention="optical"
    )
    kwargs = {"velocity_range": (10, 30) * u.km / u.s}
    saturated = np.zeros(cube.shape, dtype=bool)
    saturated[0, 10, np.argmin(np.abs(velocity - 766))] = True  # Mg II h
    saturated[0, 20, np.argmin(np.abs(velocity))] = True  # Mg II k
    # Profile 30 peaks at -15.8 km/s, more than 30 + 10 km/s from its last pixel within 30 km/s of rest
    saturated[0, 30, np.flatnonzero(velocity <= 30)[-1]] = True
    # Profile 40 peaks at -15.8 km/s: its pixel at -32 km/s, beyond the search range, is within 30 + 10 km/s of the peak
    saturated[0, 40, np.flatnonzero(velocity >= -30)[0] - 1] = True
    expected = calculate_red_blue_asymmetry(cube, **kwargs)["quality"].data
    assert np.all(expected[0, [10, 20, 30, 40]] == RBAQualityFlag.OK)
    expected[0, [20, 30, 40]] = RBAQualityFlag.SATURATED
    mark_saturated(cube, saturated)
    quality = calculate_red_blue_asymmetry(cube, **kwargs)["quality"].data
    np.testing.assert_array_equal(quality, expected)


def test_calculate_red_blue_asymmetry_peak_at_edge_of_velocity_range(v34_sg_file):
    """
    A peak pixel at the first or last pixel within velocity_range[1] of rest_wavelength is
    measured where the next pixel beyond it is lower and flagged where the profile still rises:
    within 10 km/s of Mg II k, profiles have either. A crop to those pixels flags them all, as
    the window ends there.
    """
    cube = read_raster(v34_sg_file)["Mg II k 2796"][0]
    kwargs = {"velocity_range": (5, 10) * u.km / u.s}
    velocity = cube.axis_world_coords("em.wl")[0].to_value(
        u.km / u.s, doppler_rest=cube.meta.rest_wavelength, doppler_convention="optical"
    )
    first, last = np.flatnonzero(np.abs(velocity) <= 10)[[0, -1]]
    quality = calculate_red_blue_asymmetry(cube, **kwargs)["quality"].data
    at_edge = calculate_red_blue_asymmetry(cube[..., first : last + 1], **kwargs)["quality"].data
    at_edge = at_edge == RBAQualityFlag.PEAK_AT_EDGE
    at_first = np.argmax(cube.data[..., first : last + 1], axis=-1) == 0
    edge = np.where(at_first, cube.data[..., first], cube.data[..., last])
    beyond = np.where(at_first, cube.data[..., first - 1], cube.data[..., last + 1])
    rising = at_edge & (beyond >= edge)
    assert 0 < np.count_nonzero(rising) < np.count_nonzero(at_edge)
    np.testing.assert_array_equal(quality == RBAQualityFlag.PEAK_AT_EDGE, rising)
    assert np.all(quality[at_edge & ~rising] == RBAQualityFlag.OK)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"rest_wavelength": [140, 141] * u.nm}, "rest_wavelength must be a positive finite scalar"),
        ({"rest_wavelength": np.nan * u.nm}, "rest_wavelength must be a positive finite scalar"),
        ({"rest_wavelength": -140 * u.nm}, "rest_wavelength must be a positive finite scalar"),
        ({"velocity_range": [50] * u.km / u.s}, "velocity_range must be two increasing velocities"),
        ({"velocity_range": [-50, 150] * u.km / u.s}, "velocity_range must be positive"),
        ({"velocity_range": [150, 50] * u.km / u.s}, "velocity_range must be two increasing velocities"),
    ],
    ids=["rest-vector", "rest-nan", "rest-negative", "range-one", "range-negative", "range-decreasing"],
)
def test_calculate_red_blue_asymmetry_rejects_bad_arguments(bursts_si_iv_raster, kwargs, message):
    with pytest.raises(ValueError, match=message):
        calculate_red_blue_asymmetry(bursts_si_iv_raster[0], **kwargs)


def test_calculate_red_blue_asymmetry_keeps_negative_pixels():
    """
    Noise about zero in empty wings averages to zero, and a spectrum with no positive
    pixel has no peak.
    """
    velocity = np.arange(-200, 201, 5.0)
    noise = np.random.default_rng(1).normal(0, 3, (1, 2000, velocity.size))
    line = 30 * np.exp(-0.5 * (velocity / 18) ** 2)
    line[(velocity >= 50) & (velocity <= 150)] += 3
    data = line + noise
    data[0, 0] = line - 40
    result = calculate_red_blue_asymmetry(
        make_test_spectrogram_cube(data, _wavelengths_from_velocity(velocity * u.km / u.s)),
        rest_wavelength=REST_WAVELENGTH,
    )
    assert result["quality"].data[0, 0] == RBAQualityFlag.NO_POSITIVE_PEAK
    # 3 of 30 DN. The brightest of a few noisy pixels is taken as the peak, which lowers it by a tenth
    np.testing.assert_allclose(np.nanmedian(result["red_blue_asymmetry"].data), 0.1, atol=0.015)


def test_calculate_red_blue_asymmetry_wings_that_cut_a_pixel():
    """
    On pixels of 10.9 km/s, taking a cut pixel as flat gave a symmetric line an
    asymmetry of up to 0.017.
    """
    edges = 10.9 * (np.arange(-20, 22) - 0.5)
    shift = np.linspace(-5, 5, 41)[:, None]
    total = norm.cdf(edges, loc=shift, scale=18)
    cube = make_test_spectrogram_cube(
        1000 * np.diff(total)[None], _wavelengths_from_velocity((edges[:-1] + edges[1:]) / 2 * u.km / u.s)
    )
    result = calculate_red_blue_asymmetry(cube, rest_wavelength=REST_WAVELENGTH, velocity_range=(30, 55) * u.km / u.s)
    assert np.all(result["quality"].data == RBAQualityFlag.OK)
    assert np.abs(result["red_blue_asymmetry"].data).max() < 0.005


def test_calculate_red_blue_asymmetry_dip_beside_the_peak():
    """
    The parabola through a dip such as a cosmic ray leaves is far higher than the peak
    pixel.
    """
    velocity = np.arange(-200, 201, 10)
    profile = np.where(velocity > 30, 3.0, 1.0)
    profile[19:21] = -200, 10
    cube = make_test_spectrogram_cube(profile.reshape(1, 1, -1), _wavelengths_from_velocity(velocity * u.km / u.s))
    result = calculate_red_blue_asymmetry(cube, rest_wavelength=REST_WAVELENGTH)
    np.testing.assert_allclose(result["red_blue_asymmetry"].data, (3 - 1) / 11.25)


def test_calculate_red_blue_asymmetry_does_not_depend_on_the_line_shift():
    """
    A line near either end of the search range has a wing that ends in the last pixels
    used.
    """
    velocity = 10.9 * np.arange(-25, 26)
    profile = 100 * np.exp(-0.5 * (velocity / 18) ** 2)
    cube = make_test_spectrogram_cube(profile.reshape(1, 1, -1), _wavelengths_from_velocity(velocity * u.km / u.s))
    centered, *shifted = (
        calculate_red_blue_asymmetry(
            cube,
            rest_wavelength=_wavelengths_from_velocity(shift * u.km / u.s),
            velocity_range=(30, 50) * u.km / u.s,
        )["red_blue_asymmetry"].data[0, 0]
        for shift in (0, -48, 48)
    )
    assert np.isfinite(centered)
    np.testing.assert_allclose(shifted, centered, atol=1e-4)
