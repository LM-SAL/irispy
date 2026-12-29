import numpy as np
import pytest
from scipy.io import readsav

import astropy.units as u
from astropy import constants
from astropy.modeling.physical_models import BlackBody
from astropy.nddata import StdDevUncertainty, VarianceUncertainty
from astropy.tests.helper import assert_quantity_allclose

from sunpy.time import parse_time

from irispy.data.test import get_test_filepath
from irispy.io import read_raster, read_sji
from irispy.sji import SJICube
from irispy.spectrograph import SpectrogramCube
from irispy.tests.helpers import make_test_spectrogram_cube, mark_saturated
from irispy.utils.constants import RADIANCE_UNIT, RADIANCE_UNIT_PER_HZ
from irispy.utils.response import get_latest_response
from irispy.utils.spectrograph import (
    calculate_dn_to_radiance_factor,
    mask_raster_region,
    radiation_temperature,
    radiometric_calibration,
    subtract_background,
)


def test_raster_region_needs_two_finite_corners():
    files = [
        get_test_filepath(f"data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r000{n}_test.fits")
        for n in (66, 67)
    ]
    cube = read_raster(files, spectral_windows="C II 1336")["C II 1336"]
    missing, valid = cube.wcs.pixel_to_world(0, 23, 2, [0, 1])[1]
    with pytest.raises(ValueError, match="finite sky"):
        cube.crop([cube.spectral_axis[0], None, None], [cube.spectral_axis[5], missing, cube.time[0, 2]])
    for first, last in ((missing, valid), (valid, missing)):
        with pytest.raises(ValueError, match="finite sky coordinates"):
            cube.crop([None, first, None], [None, last, None], keepdims=True)
        with pytest.raises(ValueError, match="finite sky coordinates"):
            mask_raster_region(cube, first, last)


def test_mask_at_fuv_shutter_edges(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    for step in (5, 7):
        sky = cube.wcs.pixel_to_world(4, 24, step, 0)[1]
        opened = cube.meta["auxiliary times"][0, step]
        for edge in (opened, opened + cube.exposure_time[0, step]):
            region = mask_raster_region(cube, sky, sky, time_range=(edge, edge))
            assert not region.mask[0, step, 24].all()
            assert region.mask[0, step - 1].all()


def test_mask_raster_region_inputs(raster_sg_files):
    raster = read_raster(raster_sg_files, spectral_windows="Si IV 1403")
    cube = raster["Si IV 1403"]
    sky = cube.wcs.pixel_to_world(0, 23, 3, 1)[1]
    with pytest.raises(TypeError, match="Select a spectral window"):
        mask_raster_region(raster, sky, sky)
    for corner in ((sky.Tx, sky.Ty), sky.frame, sky.reshape(1)):
        with pytest.raises(TypeError, match="scalar SkyCoord"):
            mask_raster_region(cube, sky, corner)
    times = cube.time[1]
    for interval in (times[3], times[:1], times[:3], cube.time[:2, :2], times[:2].isot.tolist(), (times[:1], times[3])):
        with pytest.raises(TypeError, match="two scalar Time"):
            mask_raster_region(cube, sky, sky, time_range=interval)


def test_mask_raster_region_missing_coordinates(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    sky = cube.wcs.pixel_to_world(0, [23, 25], 3, 1)[1]
    sky[1] = np.ma.masked
    with pytest.raises(ValueError, match="masked"):
        mask_raster_region(cube, sky[0], sky[1])
    interval = cube.time[1, 2:4].copy()
    interval[0] = np.ma.masked
    with pytest.raises(ValueError, match="masked"):
        mask_raster_region(cube, sky[0], sky[0], time_range=interval)


def test_mask_raster_region_with_shared_wavelength_mask(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    cube = cube[..., 4:25]  # Exclude the masked edges of the window.
    cube.mask = cube.mask.any(axis=-1, keepdims=True)
    cube.mask[1, 3, 24] = True
    lower, upper = cube.wcs.pixel_to_world(0, [23, 24], 3, 1)[1]
    region = mask_raster_region(cube, lower, upper)
    assert region.mask.shape == cube.shape
    np.testing.assert_array_equal(region.data[~region.mask], cube.data[1, 3, 23])


def test_mask_raster_region(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403", uncertainty=True)["Si IV 1403"]
    lower = cube.wcs.pixel_to_world(0, 23, 2.45, 1)[1]
    upper = cube.wcs.pixel_to_world(0, 26, 3.55, 1)[1]
    time_range = cube.time[1, [2, 4]]
    cube.mask[1, 3, 24, 6] = True
    saturated = np.zeros(cube.shape, dtype=bool)
    saturated[1, 2:4, 25, 7] = True
    mark_saturated(cube, saturated)
    before = cube.mask.copy()
    result = mask_raster_region(cube, lower, upper, time_range=time_range)
    expected = np.ones(cube.shape, dtype=bool)
    expected[1, 3, 23:27] = before[1, 3, 23:27]
    np.testing.assert_array_equal(result.mask, expected)
    row = mask_raster_region(cube[:, :, 24], lower, upper, time_range=time_range)
    np.testing.assert_array_equal(row.mask, expected[:, :, 24])
    np.testing.assert_array_equal(cube.mask, before)
    np.testing.assert_array_equal(np.argwhere(result.meta["saturated"]), [[1, 3, 25, 7]])
    np.testing.assert_array_equal(cube.meta["saturated"], saturated)
    np.testing.assert_array_equal(result.uncertainty.array, cube.uncertainty.array)
    assert (result.time == cube.time).all()
    cutout = cube.crop([None, lower, time_range[0]], [None, upper, time_range[1]], keepdims=True)
    masked = mask_raster_region(cutout, lower, upper)
    np.testing.assert_array_equal(masked.mask, expected[1:2, 2:5, 23:27])
    wave = cube.spectral_axis
    window = cube.crop([wave[3], lower, None], [wave[5], upper, None], keepdims=True)
    np.testing.assert_array_equal(window.data, cube.data[:, 3:4, 23:27, 3:6])
    exposure = cube[1, 3]
    np.testing.assert_array_equal(mask_raster_region(exposure, lower, upper).mask, expected[1, 3])
    np.testing.assert_array_equal(exposure.crop([None, lower], [None, upper]).data, exposure.data[23:27])
    gap = cube.wcs.pixel_to_world(0, 26, 2.55, 1)[1]
    with pytest.raises(ValueError, match="No exposure"):
        mask_raster_region(cube[1], lower, gap)


def test_raster_region_binning(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    sub = cube[1:, 3, 20:32, 1:]
    lower = cube.wcs.pixel_to_world(0, 23, 3, 1)[1]
    upper = cube.wcs.pixel_to_world(0, 26, 3, 1)[1]
    binned = sub.rebin((1, 1, 2))[:, 2:10]
    masked = mask_raster_region(binned, lower, upper, time_range=[sub.time[0]] * 2)
    assert masked.mask[1].all()
    np.testing.assert_array_equal(np.flatnonzero(~masked.mask[0].all(axis=-1)), [1, 2, 3, 4])
    with pytest.raises(ValueError, match="before rebinning"):
        mask_raster_region(sub.rebin((1, 2, 1)), lower, upper)


@pytest.mark.parametrize("function", [radiometric_calibration, radiation_temperature])
@pytest.mark.parametrize("all_scans", [False, True])
def test_rejects_unscaled_data(function, all_scans):
    filename = get_test_filepath(
        "wavelength_drift/iris_l2_20140708_114109_3824262996_raster_t000_r00000_wavelength_drift_test.fits"
    )
    cubes = read_raster(filename, memmap=True)["Mg II k 2796"]
    with pytest.raises(ValueError, match=r"unscaled.*memmap=False"):
        function(cubes if all_scans else cubes[0])


@pytest.fixture
def idl_input_rad_cal():
    # Has 'input_spectrum' and 'wavelength' keys
    return readsav(get_test_filepath("input_calibration.sav"))


@pytest.fixture
def idl_output_rad_cal():
    # Has 'outputspectrum' and 'factor' keys
    return readsav(get_test_filepath("output_calibration.sav"))


@pytest.mark.parametrize(("name", "divisor"), [("spectral_dispersion_per_pixel", u.pix), ("solid_angle", u.arcsec)])
def test_radiance_factor_requires_one_pixel_size_with_units(si_iv_scans, name, divisor):
    cube = si_iv_scans[0]
    inputs = {
        "iris_response": get_latest_response(cube.meta.date_reference),
        "wavelength": cube.spectral_axis,
        "detector_type": cube.meta.detector_band,
        "spectral_dispersion_per_pixel": cube.spectral_dispersion,
        "solid_angle": cube.solid_angle,
    }
    size = inputs[name]
    with pytest.raises(TypeError, match=name):
        calculate_dn_to_radiance_factor(**(inputs | {name: size.value}))
    with pytest.raises(u.UnitsError, match=name):
        calculate_dn_to_radiance_factor(**(inputs | {name: size / divisor}))
    for invalid in (0 * size, -size, np.inf * size, np.nan * size, size[None]):
        with pytest.raises(ValueError, match=name):
            calculate_dn_to_radiance_factor(**(inputs | {name: invalid}))


def test_calculate_dn_to_radiance_factor(sns_sg_file, idl_input_rad_cal, idl_output_rad_cal):
    raster_collection = read_raster(sns_sg_file)
    cube = raster_collection["C II 1336"][0]
    idl_wavelength = idl_input_rad_cal["wavelength"] * u.Angstrom
    idl_factor_cgs = idl_output_rad_cal["factor"]

    spectral_dispersion_per_pixel = cube.spectral_dispersion
    # The slit width is divided by 2 in the IDL code, for an unknown reason.
    solid_angle = cube.solid_angle / 2
    iris_response = get_latest_response(parse_time("2025-01-01"))
    factor = calculate_dn_to_radiance_factor(
        iris_response=iris_response,
        wavelength=idl_wavelength,
        detector_type="FUV",
        spectral_dispersion_per_pixel=spectral_dispersion_per_pixel,
        solid_angle=solid_angle,
    )
    assert len(factor) == len(idl_wavelength)
    # IDL output is here to help check values
    # iris_l2_20210905_001833_3620258102_raster_t000_r00000_test.fits |
    # % IRIS_CALIB_SPECTRUM: Input wavelength range: 1332.68-1337.50 A
    # % IRIS_CALIB_SPECTRUM: Using FUV response
    # % IRIS_CALIB_SPECTRUM: Selected effective area statistics: (min,mean,max)=(0.106070,0.114238,0.122407)
    # % IRIS_CALIB_SPECTRUM: Spectrum converted by: (min,mean,max)=(28811.731,30982.472,33369.609)
    # IDL factor is in units: erg cm^-2 s^-1 sr^-1 Å^-1
    idl_unit = u.erg / (u.cm**2 * u.s * u.sr * u.AA)
    idl_factor = idl_factor_cgs * idl_unit
    # Convert Python factor to IDL units for comparison
    # Python factor assumes data is in photons / s
    factor = factor * 4 * (u.photon / u.s)
    factor_in_idl_units = factor.to(idl_unit)
    # The bundled test file is a 10-pixel stride of the native data along both the
    # wavelength and slit axes, so its CDELTs (dispersion and plate scale) are 10x the
    # native values the IDL calibration assumed; the per-DN factor is therefore
    # 1/100 of the IDL one.
    factor_in_idl_units = factor_in_idl_units * 100
    # It is not very accurate, hence a large absolute tolerance is used.
    assert_quantity_allclose(factor_in_idl_units, idl_factor, atol=200 * idl_unit)


def test_radiometric_calibration(sns_sg_file):
    raster_collection = read_raster(sns_sg_file)
    cube = raster_collection["C II 1336"][0]
    new_cube = radiometric_calibration(cube)
    assert isinstance(new_cube, SpectrogramCube)

    assert np.any(new_cube.data != cube.data)
    assert new_cube.unit == u.erg / (u.cm**2 * u.s * u.sr * u.AA)
    assert new_cube.data.shape == cube.data.shape


@pytest.mark.parametrize("raster", ["r00066", "r00067"])
def test_radiometric_calibration_with_a_data_gap(raster):
    filename = get_test_filepath(f"data_gap/iris_l2_20140329_140938_3860258481_raster_t000_{raster}_test.fits")
    cube = read_raster(filename, uncertainty=True)["C II 1336"][0]
    missing = cube.exposure_time == 0 * u.s
    calibrated = radiometric_calibration(cube)
    np.testing.assert_array_equal(calibrated.mask, cube.mask)
    assert np.isnan(calibrated.data[missing]).all()
    assert np.isnan(calibrated.uncertainty.array[missing]).all()
    for step in np.flatnonzero(~missing):
        np.testing.assert_array_equal(calibrated.data[step], radiometric_calibration(cube[step]).data)


def test_radiometric_calibration_after_slit_binning(sns_sg_file):
    cube = read_raster(sns_sg_file, spectral_windows="C II 1336", uncertainty=True)["C II 1336"][0]
    cube.mask = cube.mask.astype(np.uint8)
    binned = cube.rebin((1, 2, 1), propagate_uncertainties=True)
    assert_quantity_allclose(binned.solid_angle, 2 * cube.solid_angle)
    actual = radiometric_calibration(binned[0])
    calibrated = radiometric_calibration(cube[0])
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


def test_rebin_requires_standard_deviations_for_propagation(sns_sg_file):
    cube = read_raster(sns_sg_file, spectral_windows="C II 1336", uncertainty=True)["C II 1336"][0]
    cube.uncertainty = cube.uncertainty.represent_as(VarianceUncertainty)
    with pytest.raises(TypeError, match="StdDevUncertainty"):
        cube.rebin((1, 2, 1), propagate_uncertainties=True)
    assert cube.rebin((1, 2, 1)).uncertainty is None


def test_calibrate_before_wavelength_binning(raster_sg_files):
    window = "Si IV 1403"
    cube = read_raster(raster_sg_files, spectral_windows=window)[window][..., :28]
    bins = (1, 1, 1, 2)
    binned = cube.rebin(bins)
    for spectra in (binned, cube[0, 1].rebin((1, 2)), binned[0, 1].rebin((1, 2))):
        with pytest.raises(ValueError, match="Calibrate spectra before binning"):
            radiometric_calibration(spectra)
    calibrated = radiometric_calibration(cube)
    averaged = calibrated.rebin(bins)
    expected = calibrated.data.reshape(*binned.shape, 2).mean(axis=-1)
    np.testing.assert_array_equal(averaged.mask, calibrated.mask.reshape(*binned.shape, 2).any(axis=-1))
    np.testing.assert_allclose(averaged.data[~averaged.mask], expected[~averaged.mask])


def test_calibrate_a_raster_series(raster_sg_files):
    window = "Si IV 1403"
    cube = read_raster(raster_sg_files, spectral_windows=window, uncertainty=True)[window]
    calibrated = radiometric_calibration(cube)
    temperature = radiation_temperature(calibrated)
    series = radiometric_calibration(cube[:, 3])
    for i, file in enumerate(raster_sg_files):
        scan = read_raster(file, spectral_windows=window, uncertainty=True)[window][0]
        expected = radiometric_calibration(scan)
        np.testing.assert_array_equal(calibrated.data[i], expected.data)
        np.testing.assert_allclose(temperature.data[i], radiation_temperature(expected).data, rtol=1e-12)
        np.testing.assert_array_equal(series.data[i], expected.data[3])
        np.testing.assert_array_equal(series.uncertainty.array[i], expected.uncertainty.array[3])


def test_radiometric_calibration_single_sliced_raster_cube(sns_sg_file):
    raster_collection = read_raster(sns_sg_file)
    cube = raster_collection["C II 1336"][0]
    # The slicing operation returns a slicedWCS which breaks the code
    cube_slice = cube[10, :, :]
    # It also returns a wcs object which does not have the normal lower level wcs attributes
    assert not hasattr(cube_slice.wcs, "wcs")

    calibrated_full_cube = radiometric_calibration(cube)
    calibrated_slice = radiometric_calibration(cube_slice)
    expected_slice = calibrated_full_cube[10, :, :]

    assert isinstance(calibrated_slice, SpectrogramCube)
    assert calibrated_slice.unit == expected_slice.unit
    assert calibrated_slice.data.shape == cube_slice.data.shape
    np.testing.assert_allclose(calibrated_slice.data, expected_slice.data)
    assert np.array_equal(calibrated_slice.mask, expected_slice.mask)


def test_calculate_dn_to_radiance_factor_vs_peter_young(sns_sg_file):
    raster_collection = read_raster(sns_sg_file)
    cube = raster_collection["C II 1336"][0]

    solid_angle = cube.solid_angle
    spectral_dispersion_per_pixel = cube.spectral_dispersion
    iris_response = get_latest_response(parse_time("2014-09-10"))
    factor = calculate_dn_to_radiance_factor(
        iris_response=iris_response,
        wavelength=[1402.77] * u.Angstrom,
        detector_type="FUV",
        spectral_dispersion_per_pixel=spectral_dispersion_per_pixel,
        solid_angle=solid_angle,
    )
    intensity = 1 * factor * 4 * (u.photon / u.s)  # factor assumes data is in photons / s
    """
    The IDL code was changed to print out the entire number.

    IDL> iris_calib, 1, 1402.77, '10-sep-2014'
    % IRIS_CALIB: instrument response version is 009
    Eff. area:       1.0060300 cm^2
    DN:               1.0000000000000000
    Y-binning:        1.0000000000000000
    Exposure time:       1.0000000 s
    Intensity:          43.6270027 erg cm^-2 s^-1 sr^-1
    """
    # Peter Young does not take spectral_dispersion_per_pixel into account
    intensity = intensity * spectral_dispersion_per_pixel
    # so the result is changed to match.
    idl_unit = u.erg / (u.cm**2 * u.s * u.sr)
    intensity = intensity.to(idl_unit)
    # The bundled test file is a 10-pixel stride along the slit, so its slit-axis
    # plate scale (and hence solid angle) is 10x native, while the IDL run above
    # assumed Y-binning of 1; scale back to compare against the native value.
    # (The spectral dispersion cancels out because it is multiplied back in above.)
    intensity = intensity * 10
    assert_quantity_allclose(intensity, 43.6270027 * idl_unit, rtol=0.0003)


def test_radiometric_calibration_returns_a_standard_deviation(sns_sg_file, sns_sji_1330_file):
    spectrum = read_raster(sns_sg_file, uncertainty=True)["C II 1336"][0]
    sji = read_sji(sns_sji_1330_file, uncertainty=True)
    for cube in (spectrum, sji):
        calibrated = radiometric_calibration(cube)
        assert isinstance(calibrated.uncertainty, StdDevUncertainty)
        assert calibrated.uncertainty.array.shape == cube.data.shape
        assert calibrated.data.dtype == calibrated.uncertainty.array.dtype == np.float32

        cube.uncertainty = cube.uncertainty.represent_as(VarianceUncertainty)
        from_variance = radiometric_calibration(cube)
        assert_quantity_allclose(from_variance.uncertainty.quantity, calibrated.uncertainty.quantity)


def test_radiometric_calibration_does_not_share_meta_coordinates_or_mask(sns_sg_file):
    cube = read_raster(sns_sg_file)["C II 1336"][0]
    mask = cube.mask.copy()
    new_cube = radiometric_calibration(cube)
    new_cube.meta["note"] = "changed"
    new_cube.extra_coords.add("sequence", 0, np.arange(len(new_cube.data)) * u.one)
    new_cube.mask[...] = ~new_cube.mask
    assert "note" not in cube.meta
    assert "sequence" not in tuple(cube.extra_coords.keys())
    np.testing.assert_array_equal(cube.mask, mask)


WAVELENGTHS = (2796 + np.arange(4)) * u.AA


def make_radiance_cube(radiance, *, unit=RADIANCE_UNIT, uncertainty=None, mask=None):
    equivalencies = u.spectral_density(WAVELENGTHS)
    if uncertainty is not None:
        uncertainty = StdDevUncertainty(uncertainty.to_value(unit, equivalencies=equivalencies))
    return make_test_spectrogram_cube(
        radiance.to_value(unit, equivalencies=equivalencies), WAVELENGTHS, uncertainty=uncertainty, unit=unit, mask=mask
    )


@pytest.mark.parametrize("unit", [RADIANCE_UNIT_PER_HZ, RADIANCE_UNIT])
def test_radiation_temperature_inverts_planck(unit):
    radiance = BlackBody(5000 * u.K)(WAVELENGTHS)[np.newaxis, np.newaxis]
    temperature = radiation_temperature(make_radiance_cube(radiance, unit=unit))
    assert temperature.unit == u.K
    np.testing.assert_allclose(temperature.data, 5000, rtol=1e-6)


def test_radiation_temperature_uncertainty_and_mask():
    radiance = [[[1e-6, 2e-6, 0, -1e-6]]] * RADIANCE_UNIT_PER_HZ
    mask = np.array([[[False, True, False, False]]])
    temperature = radiation_temperature(make_radiance_cube(radiance, uncertainty=1e-8 * radiance.unit, mask=mask))
    # The input mask is kept and pixels without a positive radiance are NaN and masked
    assert np.array_equal(temperature.mask, [[[False, True, True, True]]])
    assert np.isfinite(temperature.data[0, 0, :2]).all()
    assert np.isnan(temperature.data[0, 0, 2:]).all()
    # First-order uncertainty against a central difference
    step = 1e-12 * RADIANCE_UNIT_PER_HZ
    finite_difference = (
        radiation_temperature(make_radiance_cube(radiance + step)).data[0, 0, 0]
        - radiation_temperature(make_radiance_cube(radiance - step)).data[0, 0, 0]
    ) / 2e-12
    np.testing.assert_allclose(temperature.uncertainty.array[0, 0, 0], finite_difference * 1e-8, rtol=1e-6)


def test_radiation_temperature_on_level_2_cube(sns_sg_file):
    cube = read_raster(sns_sg_file, uncertainty=True)["C II 1336"][0]
    with pytest.raises(ValueError, match="radiometric_calibration"):
        radiation_temperature(cube)
    temperature = radiation_temperature(radiometric_calibration(cube))
    assert np.all(temperature.mask[cube.mask])
    assert np.isfinite(temperature.data[~temperature.mask]).all()
    assert (temperature.uncertainty.array[~temperature.mask] > 0).all()


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_subtract_background(degree):
    # A line on a polynomial background, with a masked spike in a window and a spectrum
    # left with too few pixels to fit
    wavelengths = np.linspace(1333, 1337, 81) * u.AA
    x = wavelengths.to_value(u.AA) - 1335
    line = 50 * np.exp(-0.5 * ((x - 0.7) / 0.05) ** 2)
    background = np.polynomial.polynomial.polyval(x, [3, 0.5, -0.2][: degree + 1])
    data = np.tile(line + background, (2, 3, 1))
    data[0, 0, 0] = 1e6
    windows = [[1333, 1334], [1336.5, 1337]] * u.AA
    window_mask = (wavelengths <= 1334 * u.AA) | (wavelengths >= 1336.5 * u.AA)
    mask = np.zeros(data.shape, dtype=bool)
    mask[0, 0, 0] = True
    mask[1, 2, np.flatnonzero(window_mask)[degree:]] = True
    cube = make_test_spectrogram_cube(
        data, wavelengths, uncertainty=StdDevUncertainty(np.full(data.shape, 0.1)), mask=mask
    )
    result = subtract_background(cube, windows, degree=degree)
    expected = np.tile(line, (2, 3, 1))
    expected[0, 0, 0] = 1e6 - background[0]
    expected[1, 2] = np.nan
    np.testing.assert_allclose(result.data, expected, atol=1e-9)
    np.testing.assert_array_equal(result.mask, cube.mask)
    np.testing.assert_array_equal(result.uncertainty.array, cube.uncertainty.array)
    assert result.unit == cube.unit


def test_subtract_background_rounds_the_float64_fit_to_float32(sns_sg_file):
    cube = read_raster(sns_sg_file)["Mg II k 2796"][0]
    windows = [[2793.4, 2794.5], [2799.5, 2800.5], [2805, 2806.4]] * u.AA
    as_float64 = SpectrogramCube(cube.data.astype(float), cube.wcs, unit=cube.unit, meta=cube.meta, mask=cube.mask)
    result = subtract_background(cube, windows, degree=3)
    expected = subtract_background(as_float64, windows, degree=3)
    assert result.data.dtype == np.float32
    # Rounded to float32 once in the background and once in the difference
    background = cube.data - expected.data
    # Only the fitted pixels, as np.spacing warns about NaN on Windows
    fitted = np.isfinite(expected.data)
    rounding = np.spacing(np.maximum(np.abs(background), np.abs(expected.data))[fitted].astype(np.float32))
    assert np.all(np.abs(result.data - expected.data)[fitted] <= rounding)


def test_subtract_background_across_scans(si_iv_scans):
    windows = si_iv_scans.spectral_axis[[0, 4, -5, -1]].reshape(2, 2)
    corrected = subtract_background(si_iv_scans, windows)
    assert (corrected.time == si_iv_scans.time).all()
    for i, scan in enumerate(si_iv_scans):
        expected = subtract_background(scan, windows)
        np.testing.assert_allclose(corrected.data[i], expected.data, rtol=1e-6)
        np.testing.assert_array_equal(corrected.mask[i], expected.mask)
        np.testing.assert_array_equal(corrected.uncertainty.array[i], expected.uncertainty.array)


def test_subtract_background_integer_mask():
    # An integer mask, which the Mg II feature finder accepts, raised in the background fit
    wavelengths = np.linspace(1333, 1337, 5) * u.AA
    data = np.full((2, 3, 5), 3.0)
    data[0, 0, 0] = 1e6
    mask = np.zeros(data.shape, dtype=np.uint8)
    mask[0, 0, 0] = 1
    windows = [[1333, 1334], [1336, 1337]] * u.AA
    result = subtract_background(make_test_spectrogram_cube(data, wavelengths, mask=mask), windows, degree=0)
    boolean = make_test_spectrogram_cube(data, wavelengths, mask=mask.astype(bool))
    expected = subtract_background(boolean, windows, degree=0)
    np.testing.assert_array_equal(result.data, expected.data)
    np.testing.assert_array_equal(result.mask, mask.astype(bool))


@pytest.mark.parametrize(
    ("windows", "match"),
    [
        ([1333, 1334, 1335] * u.AA, r"shape \(2,\) or \(n, 2\)"),
        ([1340, 1341] * u.AA, "No wavelengths between"),
        ([1333, 1334], "windows must be wavelengths"),
    ],
)
def test_subtract_background_rejects_bad_windows(windows, match):
    cube = make_test_spectrogram_cube(np.ones((1, 1, 5)), np.linspace(1333, 1337, 5) * u.AA)
    with pytest.raises(ValueError, match=match):
        subtract_background(cube, windows)


def test_subtract_background_rejects_unscaled_data(unscaled_si_iv):
    with pytest.raises(ValueError, match="unscaled"):
        subtract_background(unscaled_si_iv, [1402, 1402.5] * u.AA)


def test_subtract_background_keeps_inf():
    wavelengths = np.linspace(1333, 1337, 81) * u.AA
    data = np.tile(3 + 0.5 * (wavelengths.to_value(u.AA) - 1335), (1, 2, 1))
    data[0, 0, 0] = np.inf  # in a window, so left out of the fit
    data[0, 1, 40] = np.inf  # in the line
    cube = make_test_spectrogram_cube(data, wavelengths)
    corrected = subtract_background(cube, [[1333, 1334], [1336, 1337]] * u.AA)
    assert np.isposinf(corrected.data[0, 0, 0])
    assert np.isposinf(corrected.data[0, 1, 40])
    corrected.data[0, 0, 0] = corrected.data[0, 1, 40] = 0
    np.testing.assert_allclose(corrected.data, 0, atol=1e-9)


def test_calibrate_slit_jaw_images_before_binning(sns_sjicube_1330):
    cube = sns_sjicube_1330[:4, :, :36]
    for binned in (cube[0].rebin((2, 2)), cube.rebin((1, 2, 2))[1]):
        with pytest.raises(ValueError, match="Calibrate slit-jaw images before"):
            radiometric_calibration(binned)


def test_radiometric_calibration_of_slit_jaw_images(sns_sji_1330_file):
    cube = read_sji(sns_sji_1330_file, uncertainty=True)
    response = get_latest_response(cube.meta.date_reference)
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
        (radiometric_calibration(cube, line=line), photon_rate * hc / line / np.interp(line, wavelength, area)),
        (radiometric_calibration(cube), photon_rate * hc / np.trapezoid(area * wavelength, wavelength)),
    ):
        assert isinstance(calibrated, SJICube)
        assert calibrated.data.dtype == calibrated.uncertainty.array.dtype == np.float32
        assert_quantity_allclose(calibrated.data * calibrated.unit, expected, rtol=1e-6)
        np.testing.assert_allclose(
            calibrated.uncertainty.array * cube.data, calibrated.data * cube.uncertainty.array, rtol=1e-6
        )


@pytest.mark.parametrize("line", [1216 * u.AA, 5000 * u.AA])
def test_radiometric_calibration_rejects_line_outside_slit_jaw_passband(sns_sji_1330_file, line):
    cube = read_sji(sns_sji_1330_file)
    with pytest.raises(ValueError, match="1330 slit-jaw passband has no effective area"):
        radiometric_calibration(cube, line=line)


def test_radiometric_calibration_needs_data_in_dn(sns_sg_file, aia_1700_file):
    cube = read_raster(sns_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    for done in (cube.apply_exposure_time_correction(), radiometric_calibration(cube)):
        with pytest.raises(ValueError, match="must be in DN"):
            radiometric_calibration(done)
    aia = read_sji(aia_1700_file)
    for cube in (aia, aia.rebin((1, 2, 2))):
        with pytest.raises(ValueError, match="no IRIS slit-jaw response for 1700"):
            radiometric_calibration(cube)


def test_radiometric_calibration_needs_one_line_wavelength(sns_sji_1330_file):
    with pytest.raises(ValueError, match="line must be one wavelength"):
        radiometric_calibration(read_sji(sns_sji_1330_file), line=[1335, 1336] * u.AA)


def test_radiometric_calibration_rejects_line_for_spectra(sns_sg_file):
    cube = read_raster(sns_sg_file, spectral_windows="C II 1336")["C II 1336"][0]
    with pytest.raises(ValueError, match="line is for slit-jaw cubes"):
        radiometric_calibration(cube, line=1336 * u.AA)
