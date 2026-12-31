import numpy as np
import pytest
from scipy.io import readsav

import astropy.units as u
from astropy import constants
from astropy.modeling.physical_models import BlackBody
from astropy.nddata import StdDevUncertainty, VarianceUncertainty
from astropy.tests.helper import assert_quantity_allclose

from irispy.calibration import (
    _in_ranges,
    apply_radiometric_calibration,
    calculate_dn_to_radiance_factor,
    calculate_radiation_temperature,
    calculate_uncertainty,
    subtract_background,
)
from irispy.constants import DN_UNIT, RADIANCE_UNIT, RADIANCE_UNIT_PER_HZ, READOUT_NOISE, SLIT_WIDTH
from irispy.data.test import get_test_filepath
from irispy.io import read_raster, read_sji
from irispy.response import get_response
from irispy.sji import SJICube
from irispy.spectrograph import SpectrogramCube
from irispy.tests.helpers import make_test_spectrogram_cube


@pytest.mark.parametrize("name", ["spectral_dispersion", "solid_angle"])
def test_radiance_factor_invalid_pixel_size(si_iv_scans, name):
    cube = si_iv_scans[0]
    inputs = {
        "iris_response": get_response(cube.meta.date_reference),
        "wavelength": cube.spectral_axis,
        "detector_band": cube.meta.detector_band,
        "spectral_dispersion": cube.spectral_dispersion,
        "solid_angle": cube.solid_angle,
    }
    size = inputs[name]
    for invalid in (0 * size, -size, np.inf * size, np.nan * size, size[None]):
        with pytest.raises(ValueError, match=name):
            calculate_dn_to_radiance_factor(**(inputs | {name: invalid}))
    with pytest.raises(u.UnitsError, match=name):
        calculate_dn_to_radiance_factor(**(inputs | {name: 1 * u.arcsec}))


def test_radiance_factor_against_solarsoft():
    wavelength = readsav(get_test_filepath("input_calibration.sav"))["wavelength"] * u.AA
    expected = readsav(get_test_filepath("output_calibration.sav"))["factor"]

    # get_cali_test_data.pro ran on 2025-08-25 with the unbinned FUV1 defaults in iris_calib_spectrum.pro.
    factor = calculate_dn_to_radiance_factor(
        iris_response=get_response("2025-08-25"),
        wavelength=wavelength,
        detector_band="FUV1",
        spectral_dispersion=0.0129 * u.AA,
        solid_angle=(u.arcsec / 3) * (u.arcsec / 6),
    )
    assert factor.unit == RADIANCE_UNIT / (DN_UNIT["FUV"] / u.s)
    np.testing.assert_allclose(factor.value, expected, rtol=1e-5)


@pytest.mark.parametrize("raster", ["r00066", "r00067"])
def test_apply_radiometric_calibration_data_gap(raster):
    filename = get_test_filepath(f"data_gap/iris_l2_20140329_140938_3860258481_raster_t000_{raster}_test.fits")
    cube = read_raster(filename, uncertainty=True)["C II 1336"][0]
    missing = cube.exposure_time == 0 * u.s
    calibrated = apply_radiometric_calibration(cube)
    assert calibrated.data.dtype == calibrated.uncertainty.array.dtype == np.float32
    np.testing.assert_array_equal(calibrated.mask, cube.mask)
    assert np.isnan(calibrated.data[missing]).all()
    assert np.isnan(calibrated.uncertainty.array[missing]).all()
    for step in np.flatnonzero(~missing):
        np.testing.assert_array_equal(calibrated.data[step], apply_radiometric_calibration(cube[step]).data)


def test_apply_radiometric_calibration_after_slit_binning(sns_sg_file):
    cube = read_raster(sns_sg_file, spectral_windows="C II 1336", uncertainty=True)["C II 1336"][0]
    cube.mask = cube.mask.astype(np.uint8)
    cube.uncertainty = cube.uncertainty.represent_as(VarianceUncertainty)
    binned = cube.rebin((1, 2, 1) * u.pix)
    assert_quantity_allclose(binned.solid_angle, 2 * cube.solid_angle)
    actual = apply_radiometric_calibration(binned[0])
    calibrated = apply_radiometric_calibration(cube[0])
    pairs = calibrated.data.reshape(actual.shape[0], 2, -1)
    expected_mask = calibrated.mask.reshape(pairs.shape).any(axis=1)
    assert expected_mask.any()
    assert np.isnan(actual.data[expected_mask]).all()
    assert np.isnan(actual.uncertainty.array[expected_mask]).all()
    np.testing.assert_array_equal(actual.mask, expected_mask)
    valid = ~expected_mask
    np.testing.assert_allclose(actual.data[valid], pairs.mean(axis=1)[valid], rtol=1e-5)
    sigma = calibrated.uncertainty.array
    expected_sigma = np.hypot(sigma[::2], sigma[1::2]) / 2
    np.testing.assert_allclose(actual.uncertainty.array[valid], expected_sigma[valid], rtol=1e-6)


def test_apply_radiometric_calibration_wavelength_binning(raster_sg_files):
    window = "Si IV 1403"
    cube = read_raster(raster_sg_files, spectral_windows=window)[window][..., :28]
    bins = (1, 1, 1, 2)
    binned = cube.rebin(bins)
    for spectra in (binned, cube[0, 1].rebin((1, 2)), binned[0, 1].rebin((1, 2))):
        with pytest.raises(ValueError, match="Calibrate spectra before binning"):
            apply_radiometric_calibration(spectra)
    calibrated = apply_radiometric_calibration(cube)
    averaged = calibrated.rebin(bins)
    expected = calibrated.data.reshape(*binned.shape, 2).mean(axis=-1)
    np.testing.assert_array_equal(averaged.mask, calibrated.mask.reshape(*binned.shape, 2).any(axis=-1))
    np.testing.assert_allclose(averaged.data[~averaged.mask], expected[~averaged.mask])


def test_apply_radiometric_calibration_several_scans(si_iv_scans):
    calibrated = apply_radiometric_calibration(si_iv_scans)
    assert calibrated.meta is not si_iv_scans.meta
    assert not np.shares_memory(calibrated.mask, si_iv_scans.mask)
    temperature = calculate_radiation_temperature(calibrated)
    for i, scan in enumerate(si_iv_scans):
        expected = apply_radiometric_calibration(scan)
        assert expected.meta is not scan.meta
        assert expected.extra_coords is not scan.extra_coords
        np.testing.assert_array_equal(expected.mask, scan.mask)
        assert not np.shares_memory(expected.mask, scan.mask)
        np.testing.assert_array_equal(calibrated.data[i], expected.data)
        np.testing.assert_allclose(temperature.data[i], calculate_radiation_temperature(expected).data, rtol=1e-12)


def test_calculate_dn_to_radiance_factor_iris_calib():
    # iris_calib, changed to print all digits, gives this for 1 DN in an exposure of 1 s:
    # IDL> iris_calib, 1, 1402.77, '10-sep-2014'
    # % IRIS_CALIB: instrument response version is 009
    # Eff. area:       1.0060300 cm^2
    # Y-binning:        1.0000000000000000
    # Intensity:          43.6270027 erg cm^-2 s^-1 sr^-1
    dispersion = 0.0254 * u.AA  # does not change the result, as it cancels below
    factor = calculate_dn_to_radiance_factor(
        iris_response=get_response("2014-09-10"),
        wavelength=1402.77 * u.AA,
        detector_band="FUV2",
        spectral_dispersion=dispersion,
        solid_angle=SLIT_WIDTH * 0.16635 * u.arcsec,
    )
    # iris_calib gives the intensity of the whole line, so it does not divide by the spectral dispersion.
    intensity = factor * dispersion * DN_UNIT["FUV"] / u.s
    assert_quantity_allclose(intensity, 43.6270027 * u.erg / (u.cm**2 * u.s * u.sr), rtol=0.0003)


WAVELENGTHS = (2796 + np.arange(4)) * u.AA


def make_radiance_cube(radiance, *, unit=RADIANCE_UNIT, uncertainty=None, mask=None):
    equivalencies = u.spectral_density(WAVELENGTHS)
    if uncertainty is not None:
        uncertainty = StdDevUncertainty(uncertainty.to_value(unit, equivalencies=equivalencies))
    return make_test_spectrogram_cube(
        radiance.to_value(unit, equivalencies=equivalencies), WAVELENGTHS, uncertainty=uncertainty, unit=unit, mask=mask
    )


@pytest.mark.parametrize("unit", [RADIANCE_UNIT_PER_HZ, RADIANCE_UNIT])
def test_calculate_radiation_temperature(unit):
    radiance = BlackBody(5000 * u.K)(WAVELENGTHS)[np.newaxis, np.newaxis]
    temperature = calculate_radiation_temperature(make_radiance_cube(radiance, unit=unit))
    assert temperature.unit == u.K
    np.testing.assert_allclose(temperature.data, 5000, rtol=1e-6)


def test_calculate_radiation_temperature_uncertainty_and_mask():
    radiance = [[[1e-6, 2e-6, 0, -1e-6]], [[1e-9, 1e-9, 1e-9, 1e-9]]] * RADIANCE_UNIT_PER_HZ
    mask = np.array([[[False, True, False, False]], [[False] * 4]])
    temperature = calculate_radiation_temperature(
        make_radiance_cube(radiance, uncertainty=1e-8 * radiance.unit, mask=mask)
    )
    # A radiance fainter than its uncertainty still gives a temperature
    assert not temperature.mask[1].any()
    assert np.isfinite(temperature.data[1]).all()
    # The input mask is kept and pixels without a positive radiance are NaN and masked
    assert np.array_equal(temperature.mask[0], [[False, True, True, True]])
    assert np.isfinite(temperature.data[0, 0, :2]).all()
    assert np.isnan(temperature.data[0, 0, 2:]).all()
    # First-order uncertainty against a central difference
    step = 1e-12 * RADIANCE_UNIT_PER_HZ
    finite_difference = (
        calculate_radiation_temperature(make_radiance_cube(radiance + step)).data[:, 0, 0]
        - calculate_radiation_temperature(make_radiance_cube(radiance - step)).data[:, 0, 0]
    ) / 2e-12
    np.testing.assert_allclose(temperature.uncertainty.array[:, 0, 0], finite_difference * 1e-8, rtol=1e-6)


def test_calculate_radiation_temperature_uncalibrated_cube(si_iv_scans):
    with pytest.raises(ValueError, match="apply_radiometric_calibration"):
        calculate_radiation_temperature(si_iv_scans)


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_subtract_background(degree):
    wavelengths = np.linspace(1333, 1337, 81) * u.AA
    x = wavelengths.to_value(u.AA) - 1335
    line = 50 * np.exp(-0.5 * ((x - 0.7) / 0.05) ** 2)
    background = np.polynomial.polynomial.polyval(x, [3, 0.5, -0.2][: degree + 1])
    data = np.tile(line + background, (2, 3, 1))
    data[0, 0, 0] = 1e6  # a masked spike, which the background fit must ignore
    data[0, 1, 0] = data[0, 2, 54] = np.inf  # one in a background range, one in the line
    windows = [[1333, 1334], [1336.5, 1337]] * u.AA
    window_mask = (wavelengths <= 1334 * u.AA) | (wavelengths >= 1336.5 * u.AA)
    mask = np.zeros(data.shape, dtype=bool)
    mask[0, 0, 0] = True
    mask[1, 2, np.flatnonzero(window_mask)[degree:]] = True  # leaves too few pixels for the fit
    cube = make_test_spectrogram_cube(
        data, wavelengths, uncertainty=StdDevUncertainty(np.full(data.shape, 0.1)), mask=mask
    )
    result = subtract_background(cube, wavelength_ranges=windows, degree=degree)
    expected = np.tile(line, (2, 3, 1))
    expected[0, 0, 0] = 1e6 - background[0]
    expected[0, 1, 0] = expected[0, 2, 54] = np.inf
    expected[1, 2] = np.nan
    np.testing.assert_allclose(result.data, expected, atol=1e-9)
    np.testing.assert_array_equal(result.mask, cube.mask)
    np.testing.assert_array_equal(result.uncertainty.array, cube.uncertainty.array)
    assert result.unit == cube.unit


def test_subtract_background_cubic_narrow_window():
    # A cubic passes exactly through four pixels, so they become zero, even far from the center of the spectrum
    wavelengths = np.linspace(2793, 2807, 561) * u.AA
    data = np.random.default_rng(0).uniform(0, 100, (1, 5, 561))
    result = subtract_background(make_test_spectrogram_cube(data, wavelengths), wavelengths[[14, 17]], degree=3)
    np.testing.assert_allclose(result.data[..., 14:18], 0, atol=1e-4)


def test_subtract_background_float32(sns_sg_file):
    cube = read_raster(sns_sg_file)["Mg II k 2796"][0]
    windows = [[2793.4, 2794.5], [2799.5, 2800.5], [2805, 2806.4]] * u.AA
    as_float64 = SpectrogramCube(cube.data.astype(float), cube.wcs, unit=cube.unit, meta=cube.meta, mask=cube.mask)
    result = subtract_background(cube, windows, degree=3)
    expected = subtract_background(as_float64, windows, degree=3)
    assert result.data.dtype == np.float32
    # The background and the difference are both rounded to float32
    background = cube.data - expected.data
    # Only the fitted pixels, as np.spacing warns about NaN on Windows
    fitted = np.isfinite(expected.data)
    rounding = np.spacing(np.maximum(np.abs(background), np.abs(expected.data))[fitted].astype(np.float32))
    assert np.all(np.abs(result.data - expected.data)[fitted] <= rounding)


@pytest.mark.parametrize(
    ("wavelength_ranges", "match"),
    [
        ([1333, 1334, 1335] * u.AA, r"shape \(2,\) or \(n, 2\)"),
        ([[1340, 1341], [1350, 1351]] * u.AA, "no wavelength in any"),
        ([1333, 1334], "wavelength_ranges must be wavelengths"),
    ],
)
def test_subtract_background_invalid_ranges(wavelength_ranges, match):
    cube = make_test_spectrogram_cube(np.ones((1, 1, 5)), np.linspace(1333, 1337, 5) * u.AA)
    with pytest.raises(ValueError, match=match):
        subtract_background(cube, wavelength_ranges)


def test_apply_radiometric_calibration_binned_sji(sns_sjicube_1330):
    cube = sns_sjicube_1330[:4, :, :36]
    binned = apply_radiometric_calibration(cube.rebin((1, 2, 2)))
    expected = apply_radiometric_calibration(cube).rebin((1, 2, 2))
    assert binned.unit == expected.unit
    np.testing.assert_allclose(binned.data, expected.data, rtol=1e-5)


def test_apply_radiometric_calibration_sji(sns_sji_1330_file):
    cube = read_sji(sns_sji_1330_file, uncertainty=True)
    response = get_response(cube.meta.date_reference)
    wavelength, area = response["LAMBDA"], response["AREA_SJI"][0]
    # 12 photons per DN in the FUV slit-jaw passbands
    photon_rate = (
        cube.data
        * 12
        / cube.exposure_time[:, np.newaxis, np.newaxis]
        / (cube.meta["CDELT1"] * cube.meta["CDELT2"] * u.arcsec**2)
    )
    hc = constants.h * constants.c
    line = 1336 * u.AA
    for calibrated, expected in (
        (
            apply_radiometric_calibration(cube, line_wavelength=line),
            photon_rate * hc / line / np.interp(line, wavelength, area),
        ),
        (apply_radiometric_calibration(cube), photon_rate * hc / np.trapezoid(area * wavelength, wavelength)),
    ):
        assert isinstance(calibrated, SJICube)
        assert calibrated.data.dtype == calibrated.uncertainty.array.dtype == np.float32
        assert_quantity_allclose(calibrated.data * calibrated.unit, expected, rtol=1e-6)
        np.testing.assert_allclose(
            calibrated.uncertainty.array * cube.data, calibrated.data * cube.uncertainty.array, rtol=1e-6
        )


@pytest.mark.parametrize(
    ("line", "match"),
    [
        (1216 * u.AA, "1330 slit-jaw passband has no effective area"),
        (5000 * u.AA, "1330 slit-jaw passband has no effective area"),
        ([1335, 1336] * u.AA, "line_wavelength must be one wavelength"),
    ],
)
def test_apply_radiometric_calibration_invalid_line(sns_sjicube_1330, line, match):
    with pytest.raises(ValueError, match=match):
        apply_radiometric_calibration(sns_sjicube_1330, line_wavelength=line)


def test_apply_radiometric_calibration_unsupported_cube(sns_sg_file, aia_1700_file):
    cube = read_raster(sns_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    for done in (cube.apply_exposure_time_correction(), apply_radiometric_calibration(cube)):
        with pytest.raises(ValueError, match="must be in DN"):
            apply_radiometric_calibration(done)
    aia = read_sji(aia_1700_file)
    for cube in (aia, aia.rebin((1, 2, 2))):
        with pytest.raises(ValueError, match="no IRIS slit-jaw response for 1700"):
            apply_radiometric_calibration(cube)


def test_apply_radiometric_calibration_line_for_spectra(sns_sg_file):
    cube = read_raster(sns_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    with pytest.raises(ValueError, match="line_wavelength is only for slit-jaw cubes"):
        apply_radiometric_calibration(cube, line_wavelength=1336 * u.AA)


@pytest.mark.parametrize("wavelength_ranges", [[[1, 2], [10, 11]], [[10, 11], [1, 2]]])
def test_in_ranges_partly_outside(wavelength_ranges):
    wavelengths = np.arange(5) * u.nm
    np.testing.assert_array_equal(
        _in_ranges(wavelengths, u.Quantity(wavelength_ranges, u.nm)), [False, True, True, False, False]
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_calculate_uncertainty(dtype):
    # Negative values have only readout noise. The uncertainty keeps the dtype of the data, as Level 2 data are float32.
    data = np.array([-200.0, -3.0, 0.0, 50.0, np.nan], dtype=dtype)
    uncertainty = calculate_uncertainty(data, READOUT_NOISE["FUV"], DN_UNIT["FUV"])
    assert uncertainty.dtype == dtype
    # The FUV has 4 photons per DN
    readout = READOUT_NOISE["FUV"].to_value(u.photon)
    np.testing.assert_allclose(
        uncertainty * 4, [readout, readout, readout, np.sqrt(200 + readout**2), np.nan], rtol=1e-6
    )
