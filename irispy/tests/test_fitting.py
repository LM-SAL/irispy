from functools import partial

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

import astropy.units as u
from astropy import constants
from astropy.coordinates import SpectralCoord
from astropy.modeling import models
from astropy.modeling.fitting import LevMarLSQFitter, LMLSQFitter, TRFLSQFitter, parallel_fit_dask
from astropy.nddata import StdDevUncertainty
from astropy.table import QTable

from ndcube.wcs.wrappers import ReorderedLowLevelWCS

from irispy.constants import DN_UNIT, INSTRUMENTAL_FWHM
from irispy.data.test import get_test_filepath
from irispy.fitting import (
    FitQualityFlag,
    calculate_non_thermal_velocity,
    estimate_starting_values,
    make_fit_maps,
    make_line_model,
)
from irispy.io.spectrograph import read_raster
from irispy.spectrograph import SGCube
from irispy.tests.helpers import make_test_spectrogram_cube

SHAPE = (20, 20)
WAVELENGTH = (1402.0 + 0.026 * np.arange(60)) * u.AA
MG_FEATURES_FILE = "mg_features/iris_l2_20130902_182935_4000005156_raster_t000_r00000_mg_features_test.fits"
V34_FILE = "v34/iris_l2_20260206_210853_3460104433_raster_t000_r00000_test.fits"
MOFFAT_FILE = "moffat/iris_l2_20130902_182935_4000005156_raster_t000_r00000_moffat_test.fits"
C_KMS = constants.c.to_value(u.km / u.s)


def _fit(
    model, data, sigma, wavelength=WAVELENGTH, unit=u.DN, *, fitter=None, fit_info=True, fitting_axes=-1, **kwargs
):
    fitter = TRFLSQFitter() if fitter is None else fitter
    fitted = parallel_fit_dask(
        model=model,
        fitter=fitter,
        data=data,
        data_unit=unit,
        weights=1 / sigma,
        world=(wavelength,),
        fitting_axes=fitting_axes % data.ndim,
        scheduler="single-threaded",
        fit_info=fit_info,
        **kwargs,
    )
    return fitted, fitter


def _errors(fitter):
    covariance = fitter.fit_info.get_property_as_array("param_cov")
    return np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))


def _observe(model, rng):
    """
    Evaluate a model with array parameters on the wavelength grid and add Poisson-like
    noise.
    """
    clean = np.moveaxis(model(WAVELENGTH[:, None, None]).to_value(u.DN), 0, -1)
    sigma = np.sqrt(clean)
    return clean + rng.normal(size=clean.shape) * sigma, sigma


def test_make_line_model():
    model = make_line_model(["Si IV 1394", "C II 1336", "Mg II k", "Mg II h"])
    assert model.submodel_names == ("background", "Si IV 1394", "C II 1336", "k2v", "k2r", "h2v", "h2r")
    k, h = 2796.352, 2803.53
    means = [1393.76, 1335.7079, k - 0.15, k + 0.15, h - 0.15, h + 0.15]
    np.testing.assert_allclose([getattr(model, f"mean_{index}").value for index in range(1, 7)], means)
    for index in range(1, 7):
        assert getattr(model, f"mean_{index}").unit == u.AA
        assert getattr(model, f"stddev_{index}").quantity == 0.05 * u.AA
    assert not any((*model.fixed.values(), *model.tied.values()))
    assert model.bounds["mean_1"] == model.bounds["mean_2"] == (None, None)
    # Only the Mg II peaks are kept in emission: other lines, such as Ni I 2799, can be absorption lines.
    assert model.bounds["amplitude_1"] == model.bounds["amplitude_2"] == (None, None)
    for index, rest in ((3, k), (4, k), (5, h), (6, h)):
        np.testing.assert_allclose(model.bounds[f"mean_{index}"], rest * (1 + np.array([-40, 40]) / C_KMS))
        assert model.bounds[f"amplitude_{index}"] == (0, None)


@pytest.mark.parametrize("line", ["Si IV", "Si IV 1500", "Xx IV 1403", "C II 1335"])
def test_make_line_model_unknown_line(line):
    with pytest.raises(ValueError, match="No single published line"):
        make_line_model([line])


@pytest.fixture
def si_iv_line(clipped_raster):
    # The first step has six complete spectra around Si IV 1402.77 Å.
    return clipped_raster["Si IV 1403"][0, :1, :, 146:182]


@pytest.fixture
def mg_ii_k():
    window = "Mg II k 2796"
    cube = read_raster(get_test_filepath(MG_FEATURES_FILE), spectral_windows=window, uncertainty=True)[window][0]
    return cube, cube.axis_world_coords("em.wl")[0].to(u.AA)


@pytest.fixture
def mg_ii_edge(mg_ii_k):
    cube, wavelength = mg_ii_k
    return cube[:, 700:740], wavelength  # Rows 731 to 739 are masked in full.


def test_make_line_model_on_level_2_data(mg_ii_k):
    cube, wavelength = mg_ii_k
    model = estimate_starting_values(make_line_model(["Mg II k"]), cube)
    fitted, _ = _fit(model, np.nan_to_num(cube.data.clip(min=0)), cube.uncertainty.array, wavelength, cube.unit)
    # IRIS k2 peak separations spread about a mean of 33 km/s (Ondratschek et al. 2024, Fig. 5b), so the median
    # of this disk-center raster should fall well inside 20-50 km/s.
    separation = (fitted.mean_2.quantity - fitted.mean_1.quantity) / (2796.352 * u.AA) * C_KMS * u.km / u.s
    assert 20 < np.nanmedian(separation.value) < 50


def _line_cube(rng, *, amplitudes=(100, 300), background_level=5, profile=models.Gaussian1D):
    """
    Return the model and the cube of a line on a constant background, without noise.

    The line center, amplitude and width differ in every spectrum.
    """
    center = (1402.77 + rng.normal(0, 0.02, SHAPE)) * u.AA
    amplitude = rng.uniform(*amplitudes, SHAPE) * u.DN
    width = rng.uniform(0.05, 0.09, SHAPE) * u.AA
    level = rng.uniform(background_level, 2 * background_level, SHAPE) * u.DN
    truth = models.Const1D(level) + profile(amplitude, center, width)
    data = np.moveaxis(truth(WAVELENGTH[:, np.newaxis, np.newaxis]).to_value(u.DN), 0, -1)
    return truth, make_test_spectrogram_cube(data, WAVELENGTH)


@pytest.mark.parametrize(
    "background",
    [
        models.Const1D(5),
        # This slope moves the peaks and lowers the 10th percentile unless it is subtracted.
        models.Linear1D(slope=1000),
        # A domain centered on the window keeps the coefficients small.
        models.Polynomial1D(2, c1=1000, c2=-400, domain=(1401.77, 1403.77)),
    ],
)
@pytest.mark.parametrize(
    ("profile", "width"),
    [
        (models.Gaussian1D, 0.06),
        # A Lorentzian fit can give a negative fwhm, which must also work as a starting value.
        (models.Lorentz1D, -0.06),
        (partial(models.Moffat1D, alpha=2.5), 0.06),
    ],
)
def test_estimate_starting_values(background, profile, width):
    truth, cube = _line_cube(np.random.default_rng(12), profile=profile)
    level, peak = np.percentile(cube.data, 10, axis=-1), cube.data.max(axis=-1)
    cube.data += background(WAVELENGTH.value) - background(WAVELENGTH.mean().value)
    model = background + profile(150, 1402.75, width)
    starts = estimate_starting_values(model, cube)
    assert starts.param_names == model.param_names
    assert all(getattr(starts, name).shape == SHAPE for name in starts.param_names)
    # In the middle of the window, the background is the 10th percentile of each spectrum.
    np.testing.assert_allclose(starts[0](WAVELENGTH.mean().value), level)
    # The brightest pixel sets the center and amplitude. The model sets the line shape.
    _, center, *shape = truth[1].param_names
    offset = getattr(starts, f"{center}_1").value - getattr(truth, f"{center}_1").value
    assert np.all(np.abs(offset) < np.diff(WAVELENGTH.value)[0] / 2)
    np.testing.assert_allclose(starts.amplitude_1.value, peak - level)
    for name in shape:
        np.testing.assert_array_equal(getattr(starts, f"{name}_1").value, getattr(model, f"{name}_1").value)


def test_estimate_starting_values_two_absorption_lines():
    truth = models.Const1D(100) + models.Gaussian1D(-80, 1402.4, 0.1) + models.Gaussian1D(-10, 1403.2, 0.06)
    cube = make_test_spectrogram_cube(np.tile(truth(WAVELENGTH.value), (2, 3, 1)), WAVELENGTH)
    model = truth.copy()
    model.amplitude_1, model.amplitude_2 = -30, -30
    starts = estimate_starting_values(model, cube)
    np.testing.assert_allclose(starts.amplitude_1.value, -80, rtol=0.05)
    np.testing.assert_allclose(starts.amplitude_2.value, -10, rtol=0.05)


def test_estimate_starting_values_line_without_peak():
    # No pixel of a flat spectrum lies below its background, so the line keeps its start.
    model = models.Const1D(100) + models.Gaussian1D(-10, 1403.2, 0.06)
    starts = estimate_starting_values(
        model, make_test_spectrogram_cube(np.full((2, 3, WAVELENGTH.size), 100.0), WAVELENGTH)
    )
    np.testing.assert_array_equal(starts.amplitude_1.value, -10)
    np.testing.assert_array_equal(starts.mean_1.value, 1403.2)


@pytest.mark.parametrize(
    ("model", "error", "message"),
    [
        (models.Const1D(5) * models.Gaussian1D(150, 1402.77, 0.06), ValueError, r"'\*'; pass a sum"),
        (
            models.Const1D(5) + (models.Shift(0.1) | models.Gaussian1D(1, 1402.77, 0.06)),
            ValueError,
            r"'\|'; pass a sum",
        ),
        (models.Const1D(5) + models.Exponential1D(150, 0.1), TypeError, "Exponential1D is not supported"),
        (models.PowerLaw1D(5, 1402, 1), TypeError, "PowerLaw1D is not supported"),
        (models.Const1D(5) + models.Moffat1D(150, 1402.77, 0, 1), ValueError, "Moffat1D has no peak"),
        (models.Const1D(5) + models.Moffat1D(150, 1402.77, 0.08, 0), ValueError, "Moffat1D has no peak"),
        (models.Const1D(5) + models.Moffat1D(150, 1402.77, 0.08, -2), ValueError, "Moffat1D has no peak"),
        (
            models.Const1D(0) + models.Gaussian1D(1, 1402.77, 0.05) + models.Gaussian1D(1, 1401.16, 0.05),
            ValueError,
            r"lines at 1401\.16 Å, but the cube covers 1402\.32-1403\.21 Å",
        ),
        # Bounds have no unit. Read in Å, these are a tenth of the intended values.
        (
            models.Const1D(5 * DN_UNIT["FUV"])
            + models.Gaussian1D(150 * DN_UNIT["FUV"], 140.277 * u.nm, 0.006 * u.nm, bounds={"stddev": (0.002, 0.02)}),
            ValueError,
            "stddev_1 is in nm, but its bounds",
        ),
    ],
)
def test_estimate_starting_values_invalid_model(si_iv_line, model, error, message):
    with pytest.raises(error, match=message):
        estimate_starting_values(model, si_iv_line)


@pytest.mark.parametrize(("amplitude", "upper"), [(-40, None), (40, 0), (40, -1)])
def test_estimate_starting_values_absorption_line(amplitude, upper):
    truth, cube = _line_cube(np.random.default_rng(6), amplitudes=(-60, -20), background_level=100)
    cube.data[..., 0] = 200  # one bright pixel does not set the background
    model = models.Const1D(100 * u.DN) + models.Gaussian1D(amplitude * u.DN, 1402.75 * u.AA, 0.06 * u.AA)
    model.amplitude_1.bounds = (None, upper)
    starts = estimate_starting_values(model, cube)
    assert np.all(np.abs(starts.mean_1.value - truth.mean_1.value) < np.diff(WAVELENGTH.value)[0] / 2)
    background = np.percentile(cube.data, 90, axis=-1)
    np.testing.assert_allclose(starts.amplitude_0.value, background)
    np.testing.assert_allclose(starts.amplitude_1.value, cube.data.min(axis=-1) - background)
    assert np.all(starts.amplitude_1.value < 0)


def test_estimate_starting_values_constraints(si_iv_line):
    cube = si_iv_line
    bounds = {"amplitude": (0, 60), "mean": (1402.76, 1402.78), "stddev": (0.08, None)}
    model = (
        models.Linear1D(1, 5, bounds={"slope": (None, 0.1)})
        + models.Gaussian1D(150, 1402.77, 0.06, bounds=bounds)
        + models.Gaussian1D(
            20, 1403.2, 0.2, fixed={"stddev": True}, bounds={"mean": (1403.3, None), "stddev": (0, 0.1)}
        )
    )
    model.mean_2.tied = lambda model: model.mean_1 + 0.43
    starts = estimate_starting_values(model, cube)
    assert model.slope_0.value == 1
    assert starts.fixed == model.fixed
    assert starts.tied == model.tied
    assert starts.bounds == model.bounds
    # Free parameters are clipped to their bounds, and the background is estimated with the clipped slope.
    np.testing.assert_array_equal(starts.slope_0.value, 0.1)
    np.testing.assert_array_equal(starts.stddev_1.value, 0.08)
    np.testing.assert_allclose(
        starts.intercept_0.value, np.percentile(cube.data - 0.1 * cube.spectral_axis.value, 10, axis=-1)
    )
    assert (starts.mean_1.value.min(), starts.mean_1.value.max()) == (1402.76, 1402.78)
    assert starts.amplitude_1.value.max() == 60
    # Fixed and tied parameters keep their values, even outside their bounds.
    np.testing.assert_array_equal(starts.stddev_2.value, 0.2)
    np.testing.assert_array_equal(starts.mean_2.value, 1403.2)


@pytest.mark.parametrize(
    ("background", "slope", "intercept"),
    [
        (models.Const1D(0, fixed={"amplitude": True}), 0, 0),
        (models.Linear1D(0.001, 0, fixed={"intercept": True}), 0.001, 0),
        (models.Polynomial1D(1, c0=0, c1=0.001, fixed={"c0": True}), 0.001, 0),
        (models.Const1D(0, bounds={"amplitude": (None, -2)}), 0, -2),
        (models.Linear1D(0.001, 0, tied={"intercept": lambda model: -1402.77 * model.slope_0}), 0.001, -1.40277),
    ],
)
def test_estimate_starting_values_constrained_background(si_iv_line, background, slope, intercept):
    line = models.Gaussian1D(150, 1402.77, 0.06)
    starts = estimate_starting_values(background + line, si_iv_line)
    level = slope * si_iv_line.spectral_axis.value + intercept
    np.testing.assert_allclose(starts.amplitude_1.value, (si_iv_line.data - level).max(axis=-1))


def test_estimate_starting_values_fixed_and_free_background(si_iv_line):
    cube = si_iv_line
    background = models.Const1D(3, fixed={"amplitude": True}) + models.Const1D(2)
    starts = estimate_starting_values(background + models.Gaussian1D(150, 1402.77, 0.06), cube)
    level = np.percentile(cube.data, 10, axis=-1)
    np.testing.assert_allclose(starts.amplitude_1.value, level - 3)
    np.testing.assert_allclose(starts.amplitude_2.value, cube.data.max(axis=-1) - level)


def test_estimate_starting_values_missing_pixels(clipped_raster):
    cube = clipped_raster["Si IV 1403"][0]
    model = models.Const1D(5) + models.Gaussian1D(150, 1402.77, 0.06)
    expected = estimate_starting_values(model, cube)
    cube.mask[0, 0] = True
    cube.mask[0, 1, 164] = True  # The next brightest sample is one pixel blueward.
    cube.mask[0, 2, 159:169] = True
    starts = estimate_starting_values(model, cube)
    assert starts.amplitude_0.unit is None
    assert np.isnan(starts.amplitude_0.value[0, 0])
    assert np.isfinite(starts.amplitude_0.value[0, 2])
    # Both the fully masked spectrum and the one missing only the peak region keep the model line.
    for row in (0, 2):
        assert (starts.mean_1.value[0, row], starts.amplitude_1.value[0, row]) == (1402.77, 150)
    assert expected.mean_1.value[0, 1] == cube.spectral_axis.value[164]
    assert starts.mean_1.value[0, 1] == cube.spectral_axis.value[163]
    for name in model.param_names:
        np.testing.assert_array_equal(getattr(starts, name).value[1], getattr(expected, name).value[1])


def test_estimate_starting_values_unmasked_gap(clipped_raster):
    # The second step has a four-pixel gap on the red side of the line.
    cube = clipped_raster["Si IV 1403"][0, 1:2, 1:2, 146:182]
    assert np.isnan(cube.data[..., 24:28]).all()
    cube.mask = None
    model = models.Const1D(5) + models.Gaussian1D(150, 1402.77, 0.12)
    starts = estimate_starting_values(model, cube)
    assert starts.mean_1.value.item() == cube.spectral_axis.value[18]
    assert starts.amplitude_0.value.item() == pytest.approx(np.nanpercentile(cube.data, 10))


def test_estimate_starting_values_bounded_width(si_iv_line):
    cube = si_iv_line
    # The peak lies outside the initial search window but inside the one set by the lower bound.
    line = models.Gaussian1D(150, 1402.65, 0.01, bounds={"stddev": (0.15, None)})
    starts = estimate_starting_values(models.Const1D(5) + line, cube)
    np.testing.assert_array_equal(starts.stddev_1.value, 0.15)
    np.testing.assert_allclose(starts.mean_1.value, cube.spectral_axis.value[cube.data.argmax(axis=-1)])


def test_estimate_starting_values_units(si_iv_line):
    cube = si_iv_line
    in_angstrom = models.Const1D(5 * cube.unit) + models.Gaussian1D(150 * cube.unit, 1402.75 * u.AA, 0.06 * u.AA)
    in_nm = models.Const1D(5 * cube.unit) + models.Gaussian1D(150 * cube.unit, 140.275 * u.nm, 0.006 * u.nm)
    expected, starts = estimate_starting_values(in_angstrom, cube), estimate_starting_values(in_nm, cube)
    assert starts.mean_1.unit == u.AA
    for name in in_nm.param_names:
        assert u.allclose(getattr(starts, name).quantity, getattr(expected, name).quantity), name
    # A model without units is in Å and the unit of the cube, even if it does not support units.
    bell = models.custom_model(
        lambda x, amplitude=150, mean=1402.75, stddev=0.06: models.Gaussian1D.evaluate(x, amplitude, mean, stddev)
    )
    starts = estimate_starting_values(models.Const1D(5) + bell(), cube)
    assert starts.mean_1.unit is None
    np.testing.assert_allclose(starts.amplitude_0.value, expected.amplitude_0.value)
    with pytest.raises(ValueError, match="not an array"):
        estimate_starting_values(expected, cube)


def _k2_peaks(unit):
    """
    Gaussians for the Mg II k2v and k2r peaks on a quadratic background, to fit to one
    spectrum.
    """
    return (
        models.Polynomial1D(2, c0=10 * unit, c1=0 * unit / u.AA, c2=0 * unit / u.AA**2)
        + models.Gaussian1D(100 * unit, 2796.20 * u.AA, 0.08 * u.AA, name="k2v")
        + models.Gaussian1D(100 * unit, 2796.50 * u.AA, 0.08 * u.AA, name="k2r")
    )


def test_estimate_starting_values_tied_centers(bursts_si_iv_raster):
    cube = bursts_si_iv_raster[0]
    one_line = estimate_starting_values(models.Const1D(0) + models.Gaussian1D(1, 1402.77, 0.1), cube)
    # The center of the broad line is tied to that of the core, but starts 3 pixels off.
    core, broad = models.Gaussian1D(3, 1402.77, 0.03), models.Gaussian1D(1, 1402.77 + 3 * 0.01272, 0.1)
    model = models.Const1D(0) + core + broad
    model.mean_2.tied = lambda model: model.mean_1
    starts = estimate_starting_values(model, cube)
    # Both lines share the peak that the broad line finds alone, in the ratio of their amplitudes.
    np.testing.assert_array_equal(starts.mean_1.value, one_line.mean_1.value)
    np.testing.assert_allclose(starts.amplitude_1.value, 0.75 * one_line.amplitude_1.value)
    np.testing.assert_allclose(starts.amplitude_2.value, 0.25 * one_line.amplitude_1.value)
    # If the broad amplitude is fixed, the core gets the rest of the peak, or keeps its amplitude if nothing is left.
    model.amplitude_2.fixed = True
    starts = estimate_starting_values(model, cube)
    left = one_line.amplitude_1.value - 1
    np.testing.assert_allclose(starts.amplitude_1.value, np.where(left > 0, left, 3))
    np.testing.assert_array_equal(starts.amplitude_2.value, 1)


def test_estimate_starting_values_nearby_centers(bursts_si_iv_raster):
    cube = bursts_si_iv_raster[0]
    # The second and third lines are 0.75 and 1.5 pixels from the first. Only lines within one pixel share a peak.
    model = models.Const1D(0 * cube.unit)
    for offset in (0, 0.75, 1.5):
        model += models.Gaussian1D(1 * cube.unit, (1402.77 + offset * 0.01272) * u.AA, 0.05 * u.AA)
    starts = estimate_starting_values(model, cube)
    np.testing.assert_array_equal(starts.mean_1.value, starts.mean_2.value)
    assert np.all(starts.mean_3.value != starts.mean_1.value)


def test_estimate_starting_values_on_level_2_data(mg_ii_edge):
    cube, wavelength = mg_ii_edge
    data = np.where(cube.mask, np.nan, cube.data)
    # Fit the model to one spectrum first, and then to all spectra without their masked pixels.
    model = TRFLSQFitter()(_k2_peaks(cube.unit), wavelength, data[1, 0] * cube.unit)
    starts = estimate_starting_values(model, cube)
    # k2v and k2r are within two widths of each other, but must not start at the same peak.
    assert np.all(starts.mean_1.value < starts.mean_2.value)
    fitted, fitter = _fit(
        starts,
        data,
        cube.uncertainty.array,
        wavelength,
        cube.unit,
        fit_info=("param_cov", "success", "active_mask"),
        fitter_kwargs={"filter_non_finite": True},
    )
    maps = make_fit_maps(fitted, cube, fitter=fitter)
    quality = maps["quality"].data
    masked = np.all(cube.mask, axis=-1)
    assert np.all(quality[masked] == FitQualityFlag.NO_FIT)
    assert np.mean(quality[~masked] == FitQualityFlag.OK) > 0.8
    assert np.isfinite(maps["mean_1"].uncertainty.array[quality == FitQualityFlag.OK]).all()


def _si_iv_cube(rng):
    center = (1402.77 + rng.normal(0, 0.02, SHAPE)) * u.AA
    amplitude = rng.uniform(100, 300, SHAPE) * u.DN
    width = rng.uniform(0.05, 0.09, SHAPE) * u.AA
    truth = models.Const1D(5 * u.DN) + models.Gaussian1D(amplitude, center, width)
    data, sigma = _observe(truth, rng)
    return truth, make_test_spectrogram_cube(data, WAVELENGTH, uncertainty=StdDevUncertainty(sigma))


def _fit_si_iv(cube, **kwargs):
    model = estimate_starting_values(make_line_model(["Si IV 1403"]), cube)
    return _fit(model, cube.data, cube.uncertainty.array, cube.spectral_axis, cube.unit, **kwargs)


def test_make_fit_maps_si_iv():
    truth, cube = _si_iv_cube(np.random.default_rng(7))
    fitted, fitter = _fit_si_iv(cube)
    maps = make_fit_maps(fitted, cube, fitter=fitter)
    derived = ["velocity_1", "fwhm_1", "fwhm_velocity_1", "integrated_intensity_1"]
    assert list(maps.keys()) == [*fitted.param_names, *derived, "quality", "residual"]
    for index, name in enumerate(fitted.param_names):
        np.testing.assert_allclose(maps[name].data, getattr(fitted, name).value)
        np.testing.assert_allclose(maps[name].uncertainty.array, _errors(fitter)[..., index])
    speed = C_KMS * u.km / u.s / (1402.77 * u.AA)
    expected = {
        **{name: (getattr(truth, name).quantity, getattr(truth, name).unit) for name in truth.param_names},
        "velocity_1": ((truth.mean_1.quantity - 1402.77 * u.AA) * speed, u.km / u.s),
        "fwhm_1": (2 * np.sqrt(2 * np.log(2)) * truth.stddev_1.quantity, u.AA),
        "fwhm_velocity_1": (2 * np.sqrt(2 * np.log(2)) * truth.stddev_1.quantity * speed, u.km / u.s),
        "integrated_intensity_1": (
            np.sqrt(2 * np.pi) * truth.amplitude_1.quantity * truth.stddev_1.quantity,
            u.DN * u.AA,
        ),
    }
    for name, (value, unit) in expected.items():
        assert maps[name].unit == unit
        z = (maps[name].data - value.to_value(unit)) / maps[name].uncertainty.array
        # The true value should lie within 1 sigma in about 68% of the 400 spectra.
        assert 0.6 < np.mean(np.abs(z) < 1) < 0.76, name
        assert np.mean(np.abs(z) < 3) > 0.98, name
    assert np.all(maps["quality"].data == FitQualityFlag.OK)
    without = make_fit_maps(fitted, cube, fitter=fitter, residual=False)
    assert [*without.keys(), "residual"] == list(maps.keys())


@pytest.mark.parametrize(
    ("profile", "width", "fwhm", "area"),
    [
        (models.Gaussian1D, 0.1, 0.1 * 2.3548200450309493, 0.1 * 2.5066282746310002 * 50),
        # A Lorentzian does not depend on the sign of its width, so a fit can end at a negative width.
        (models.Lorentz1D, -0.2, 0.2, np.pi * 0.2 * 50 / 2),
    ],
)
def test_make_fit_maps_formulas(profile, width, fwhm, area):
    model = models.Const1D(0 * u.DN) + profile(
        np.full((2, 3), 50) * u.DN, np.full((2, 3), 1402.77) * u.AA, np.full((2, 3), width) * u.AA
    )
    data = np.moveaxis(model(WAVELENGTH[:, None, None]).to_value(u.DN), 0, -1)
    fitted, fitter = _fit(model, data, np.ones_like(data), unit=u.DN)
    maps = make_fit_maps(
        fitted, make_test_spectrogram_cube(data, WAVELENGTH), fitter=fitter, rest_wavelength=1402.77 * u.AA
    )
    np.testing.assert_allclose(maps["velocity_1"].data, 0, atol=1e-9)
    np.testing.assert_allclose(maps["fwhm_1"].data, fwhm)
    np.testing.assert_allclose(maps["integrated_intensity_1"].data, area)
    # The area is proportional to the amplitude and to the absolute value of the width.
    gradient = area * np.array([0, 1 / 50, 0, 1 / width])
    variance = fitter.fit_info.get_property_as_array("param_cov") @ gradient @ gradient
    np.testing.assert_allclose(maps["integrated_intensity_1"].uncertainty.array, np.sqrt(variance))


def test_make_fit_maps_moffat():
    alpha = np.array([[0.4, 1, 1.5], [2.5, 4, 8]])
    gamma = [[0.3, -0.1, 0.1], [0.1, -0.15, 0.2]] * u.AA
    truth = models.Const1D(5 * u.DN) + models.Moffat1D(
        np.full((2, 3), 300) * u.DN, np.full((2, 3), 1402.77) * u.AA, gamma, alpha
    )
    data, sigma = _observe(truth, np.random.default_rng(11))
    fitted, fitter = _fit(truth, data, sigma, unit=u.DN)
    maps = make_fit_maps(
        fitted, make_test_spectrogram_cube(data, WAVELENGTH), fitter=fitter, rest_wavelength=1402.77 * u.AA
    )
    assert maps["alpha_1"].unit == u.dimensionless_unscaled
    derived = ["fwhm_1", "integrated_intensity_1"]

    def measure(amplitude, gamma, alpha):
        """
        Calculate the full width at half maximum and the integral of a profile
        numerically.
        """
        profile = models.Moffat1D(amplitude, 0, gamma, alpha)
        half = brentq(lambda x: profile(x) - amplitude / 2, 0, 100 * abs(gamma), xtol=1e-14)
        area = quad(profile, -np.inf, np.inf, epsabs=0, epsrel=1e-11)[0] if alpha > 0.5 else np.nan
        return np.array([2 * half, area])

    names = ["amplitude_1", "gamma_1", "alpha_1"]
    columns = [fitted.param_names.index(name) for name in names]
    covariance = fitter.fit_info.get_property_as_array("param_cov")
    for spectrum in np.ndindex(alpha.shape):
        point = np.array([getattr(fitted, name).value[spectrum] for name in names])
        np.testing.assert_allclose([maps[name].data[spectrum] for name in derived], measure(*point), rtol=1e-9)
        # Check the propagated uncertainties using numerical derivatives.
        steps = np.diag(1e-5 * point)
        gradient = np.array(
            [(measure(*(point + step)) - measure(*(point - step))) / (2 * step.sum()) for step in steps]
        )
        variance = np.einsum("ik,ij,jk->k", gradient, covariance[spectrum][np.ix_(columns, columns)], gradient)
        np.testing.assert_allclose(
            [maps[name].uncertainty.array[spectrum] for name in derived], np.sqrt(variance), rtol=1e-5
        )
    speed = C_KMS / 1402.77
    np.testing.assert_allclose(maps["fwhm_velocity_1"].data, maps["fwhm_1"].data * speed)
    np.testing.assert_allclose(maps["fwhm_velocity_1"].uncertainty.array, maps["fwhm_1"].uncertainty.array * speed)


def test_moffat_fit_matches_iris_mpfitpeak():
    idl = QTable.read(get_test_filepath("moffat/iris_mpfitpeak_moffat.ecsv"))
    cube = read_raster(get_test_filepath(MOFFAT_FILE))["Si IV 1403"][0]
    wavelength = cube.axis_world_coords("em.wl")[0].to(u.AA)
    # Check the parameter order by reproducing IDL's sum of squared residuals.
    profile = models.Const1D(idl["background"]) + models.Moffat1D(*(idl[name].value for name in idl.colnames[1:5]))
    residual = cube.data[0] - profile(wavelength.value[:, np.newaxis]).T
    np.testing.assert_allclose(np.sum(residual**2, axis=-1), idl["chisq"], rtol=1e-9)
    start = estimate_starting_values(
        models.Const1D(0 * cube.unit) + models.Moffat1D(50 * cube.unit, 1402.77 * u.AA, 0.08 * u.AA, 1), cube
    )
    # iris_mpfitpeak uses equal weights by default.
    fitted, fitter = _fit(start, cube.data, np.ones(cube.data.shape), wavelength, cube.unit)
    maps = make_fit_maps(fitted, cube, fitter=fitter, rest_wavelength=1402.77 * u.AA)
    assert np.all(maps["quality"].data == FitQualityFlag.OK)
    # A relative tolerance on the wavelength would accept any center in the window.
    np.testing.assert_allclose(maps["x_0_1"].data[0], idl["center"].value, rtol=0, atol=1e-5)
    for name in ("amplitude", "gamma", "alpha"):
        np.testing.assert_allclose(maps[f"{name}_1"].data[0], idl[name].value, rtol=1e-3, err_msg=name)
    np.testing.assert_allclose(maps["amplitude_0"].data[0], idl["background"].value, rtol=1e-3)


@pytest.mark.parametrize("amplitude", [0, 1])
def test_estimate_starting_values_and_make_fit_maps_voigt(amplitude):
    cube = read_raster(get_test_filepath(MOFFAT_FILE))["Si IV 1403"][0]
    wavelength = cube.axis_world_coords("em.wl")[0].to(u.AA)
    bounds = {"fwhm_L": (1e-4, None), "fwhm_G": (1e-4, None)}
    voigt = models.Voigt1D(1402.77 * u.AA, amplitude * cube.unit, 0.08 * u.AA, 0.08 * u.AA, bounds=bounds)
    start = estimate_starting_values(models.Const1D(0 * cube.unit) + voigt, cube)
    # The peak of a Voigt profile differs from its amplitude.
    np.testing.assert_allclose(start(start.x_0_1.quantity).value, cube.data.max(axis=-1))
    fitted, fitter = _fit(start, cube.data, np.ones(cube.data.shape), wavelength, cube.unit)
    maps = make_fit_maps(fitted, cube, fitter=fitter, rest_wavelength=1402.77 * u.AA)
    # Without a Gaussian part, the width of that part ends at its bound.
    assert np.all(np.isin(maps["quality"].data, [FitQualityFlag.OK, FitQualityFlag.AT_BOUND]))
    center = QTable.read(get_test_filepath("moffat/iris_mpfitpeak_moffat.ecsv"))["center"]
    velocity = center.to_value(u.km / u.s, equivalencies=u.doppler_optical(cube.meta.rest_wavelength))
    np.testing.assert_allclose(maps["velocity_1"].data[0], velocity, atol=0.5)
    assert "fwhm_1" not in maps
    # A spectrum without a fit has NaN parameters, which must not cause a warning
    fitted.fwhm_G_1.value[0, 0] = np.nan
    make_fit_maps(fitted, cube, fitter=fitter, rest_wavelength=1402.77 * u.AA)


def test_estimate_starting_values_fixed_voigt():
    cube = read_raster(get_test_filepath(MOFFAT_FILE))["Si IV 1403"][0]
    fixed = models.Voigt1D(1402.77, 20, 0.08, 0.08, fixed={"amplitude_L": True})
    start = estimate_starting_values(models.Const1D(0) + models.Gaussian1D(1, 1402.77, 0.05) + fixed, cube)
    np.testing.assert_allclose(start(start.x_0_2.value), cube.data.max(axis=-1))


def test_make_fit_maps_moffat_without_width(si_iv_line):
    cube = si_iv_line
    start = estimate_starting_values(models.Moffat1D(100, 1402.77, 0.1, 2), cube)
    fitted, fitter = _fit(start, cube.data, cube.uncertainty.array, cube.spectral_axis, cube.unit)
    fitted.alpha.value[0, :3] = [-0.1, 0, 1e-4]  # Fits to faint spectra can give such values.
    maps = make_fit_maps(fitted, cube, fitter=fitter, rest_wavelength=1402.77 * u.AA)
    assert np.isnan(maps["fwhm_0"].data[0, :3]).all()
    # A model of one component keeps its own parameter names, such as x_0
    assert maps["x_0"].meta["rest wavelength"] == 1402.77 * u.AA


@pytest.mark.parametrize(
    "continuum",
    [
        models.Exponential1D(5 * DN_UNIT["FUV"], 1e4 * u.AA),
        models.PowerLaw1D(5 * DN_UNIT["FUV"], 1402 * u.AA, 1, fixed={"x_0": True}),
    ],
)
def test_make_fit_maps_other_backgrounds(si_iv_line, continuum):
    cube = si_iv_line
    line = models.Gaussian1D(150 * cube.unit, 1402.77 * u.AA, 0.06 * u.AA, name="Si IV 1403")
    fitted, fitter = _fit(continuum + line, cube.data, cube.uncertainty.array, cube.spectral_axis, cube.unit)
    maps = make_fit_maps(fitted, cube, fitter=fitter)
    assert "velocity_1" in maps
    assert "velocity_0" not in maps


def test_make_fit_maps_not_converged(si_iv_line):
    cube = si_iv_line
    fitted, fitter = _fit_si_iv(cube, fitter_kwargs={"maxiter": 1})
    assert np.all(make_fit_maps(fitted, cube, fitter=fitter)["quality"].data == FitQualityFlag.NOT_CONVERGED)


def test_make_fit_maps_bound_tolerance(si_iv_line):
    # In meters the centers lie within 1e-11 of a bound. Only a relative tolerance distinguishes them.
    cube = si_iv_line
    model = models.Const1D(5 * cube.unit) + models.Gaussian1D(
        50 * cube.unit,
        1402.77e-10 * u.m,
        0.05e-10 * u.m,
        bounds={"amplitude": (0, 200), "mean": (1402.67e-10, 1402.87e-10), "stddev": (0.01e-10, 0.2e-10)},
    )
    fitted, fitter = _fit(
        model, cube.data, cube.uncertainty.array, cube.spectral_axis.to(u.m), cube.unit, fitter=LMLSQFitter()
    )
    maps = make_fit_maps(fitted, cube, fitter=fitter, rest_wavelength=1402.77 * u.AA)
    assert np.all(maps["quality"].data == FitQualityFlag.OK)


def test_make_fit_maps_one_failed_fit(clipped_raster):
    # Only the last slit row has a missing pixel at the blue edge of this selection.
    cube = clipped_raster["Si IV 1403"][0, :1, :, 4:182]
    fitted, fitter = _fit_si_iv(cube)
    maps = make_fit_maps(fitted, cube, fitter=fitter)
    assert maps["quality"].data[0].tolist() == [FitQualityFlag.OK] * 5 + [FitQualityFlag.NO_FIT]
    np.testing.assert_array_equal(np.isnan(maps["amplitude_1"].uncertainty.array), np.isnan(cube.data[..., 0]))


# TRFLSQFitter stops just inside a bound and LMLSQFitter beyond it.
@pytest.mark.parametrize("fitter_class", [TRFLSQFitter, LMLSQFitter])
def test_make_fit_maps_bound_tolerance_per_spectrum(fitter_class):
    truth, cube = _si_iv_cube(np.random.default_rng(3))
    background = truth.amplitude_0.value
    expected = np.full(SHAPE, FitQualityFlag.OK)
    # Dips take the amplitude to its lower bound. One very bright line takes it to its upper bound, which must not
    # widen the tolerance for the other spectra.
    expected[1::4, 1::4] = FitQualityFlag.AT_BOUND
    cube.data[1::4, 1::4] = 2 * background - cube.data[1::4, 1::4]
    expected[0, 0] = FitQualityFlag.AT_BOUND
    cube.data[0, 0] = background + 1e9 * (cube.data[0, 0] - background)
    model = estimate_starting_values(make_line_model(["Si IV 1403"]), cube)
    for name in ("mean_1", "stddev_1"):
        setattr(model, name, getattr(truth, name).quantity)
        model.fixed[name] = True
    model.amplitude_1.bounds = (0, 3e10)
    model.amplitude_1 = model.amplitude_1.quantity.clip(max=3e10 * cube.unit)
    fitted, fitter = _fit(model, cube.data, cube.uncertainty.array, unit=cube.unit, fitter=fitter_class())
    maps = make_fit_maps(fitted, cube, fitter=fitter)
    np.testing.assert_array_equal(maps["quality"].data, expected)


def test_make_fit_maps_several_scans(si_iv_scans):
    cube = si_iv_scans
    wavelength = cube.spectral_axis.to(u.AA)
    model = estimate_starting_values(make_line_model(["Si IV 1403"]), cube)
    fitted, fitter = _fit(model, cube.data, cube.uncertainty.array, wavelength, cube.unit)
    maps = make_fit_maps(fitted, cube, fitter=fitter)
    assert (maps["quality"].data == FitQualityFlag.OK).all()
    assert maps.aligned_axes["mean_1"] == maps.aligned_axes["residual"] == (0, 1, 2)
    assert (maps["mean_1"].time == cube.time).all()
    predicted = fitted(wavelength[:, None, None, None]).to_value(cube.unit)
    np.testing.assert_allclose(maps["residual"].data, cube.data - np.moveaxis(predicted, 0, -1), atol=1e-8)
    np.testing.assert_array_equal(maps["residual"].uncertainty.array, cube.uncertainty.array)


def test_make_fit_maps_model_in_nm(si_iv_line):
    cube = si_iv_line
    maps = []
    for unit in (u.AA, u.nm):
        line = models.Gaussian1D(150 * cube.unit, (1402.75 * u.AA).to(unit), (0.06 * u.AA).to(unit), name="Si IV 1403")
        start = models.Const1D(5 * cube.unit) + line
        fitted, fitter = _fit(start, cube.data, cube.uncertainty.array, cube.spectral_axis.to(unit), cube.unit)
        maps.append(make_fit_maps(fitted, cube, fitter=fitter))
    in_angstrom, in_nm = maps
    assert in_nm["mean_1"].unit == u.nm
    # The velocity, width and area do not depend on the wavelength unit of the model.
    for name in ("velocity_1", "fwhm_1", "integrated_intensity_1"):
        assert in_nm[name].unit == in_angstrom[name].unit
        np.testing.assert_allclose(in_nm[name].data, in_angstrom[name].data, rtol=1e-5, err_msg=name)
        np.testing.assert_allclose(
            in_nm[name].uncertainty.array, in_angstrom[name].uncertainty.array, rtol=1e-3, err_msg=name
        )


def test_make_fit_maps_other_wavelength_axis(si_iv_line):
    wcs = si_iv_line.wcs.low_level_wcs
    reordered = ReorderedLowLevelWCS(wcs, pixel_order=[1, 0, 2], world_order=range(wcs.world_n_dim))
    cube = SGCube(si_iv_line.data.swapaxes(1, 2), reordered, unit=si_iv_line.unit)
    fitted, fitter = _fit(
        estimate_starting_values(make_line_model(["Si IV 1403"]), cube),
        cube.data,
        si_iv_line.uncertainty.array.swapaxes(1, 2),
        si_iv_line.spectral_axis,
        cube.unit,
        fitting_axes=1,
    )
    maps = make_fit_maps(fitted, cube, fitter=fitter)
    assert maps.aligned_axes["residual"] == (0, 2)
    predicted = np.moveaxis(fitted(si_iv_line.spectral_axis[:, None, None]).value, 0, 1)
    np.testing.assert_allclose(maps["residual"].data, cube.data - predicted, atol=1e-8)


def test_make_fit_maps_extra_coords(clipped_raster):
    cube = clipped_raster["Si IV 1403"][0, :, :1, 146:182]
    times = cube.time
    cube.extra_coords.add("time", 0, times, physical_types="time")
    fitted, fitter = _fit_si_iv(cube)
    maps = make_fit_maps(fitted, cube, fitter=fitter)
    for name in ("mean_1", "residual"):
        np.testing.assert_array_equal(maps[name].axis_world_coords("time", wcs=maps[name].extra_coords)[0], times)
    for name in maps:
        assert ("rest wavelength" in maps[name].meta) == name.endswith("_1")


def test_make_fit_maps_masked_input(si_iv_line):
    cube = si_iv_line
    fitted, fitter = _fit_si_iv(cube)
    cube.mask[0, 1, 5] = True
    # This spectrum was fitted, but it is now fully masked, so it must get NO_FIT and NaN.
    cube.mask[0, 2] = True
    maps = make_fit_maps(fitted, cube, fitter=fitter)
    flags = [FitQualityFlag.OK, FitQualityFlag.MASKED_INPUT, FitQualityFlag.NO_FIT]
    assert maps["quality"].data[0, :3].tolist() == flags
    for name in ("mean_1", "integrated_intensity_1"):
        for values in (maps[name].data, maps[name].uncertainty.array):
            np.testing.assert_array_equal(np.isnan(values[0, :3]), [False, False, True], err_msg=name)
    # The mask can be one value for the whole cube.
    for mask, expected in ((False, FitQualityFlag.OK), (True, FitQualityFlag.NO_FIT)):
        cube.mask = mask
        assert np.all(make_fit_maps(fitted, cube, fitter=fitter)["quality"].data == expected)


def test_make_fit_maps_line_outside_window(si_iv_line):
    cube = si_iv_line[:, :1]
    start = models.Const1D(5 * cube.unit) + models.Gaussian1D(
        150 * cube.unit, 1450 * u.AA, 0.1 * u.AA, name="Si IV 1403"
    )
    fitted, fitter = _fit(start, cube.data, cube.uncertainty.array, cube.spectral_axis, cube.unit)
    maps = make_fit_maps(fitted, cube, fitter=fitter)
    assert maps["amplitude_0"].uncertainty.array[0, 0] > 0
    for name in maps:
        if name.endswith("_1"):
            assert np.isnan(maps[name].uncertainty.array[0, 0]), name


def test_make_fit_maps_all_fits_failed(mg_ii_edge):
    cube, wavelength = mg_ii_edge

    def fit(cube, wavelength):
        return _fit(
            estimate_starting_values(make_line_model(["Mg II k"]), cube),
            np.where(cube.mask, np.nan, cube.data),
            cube.uncertainty.array,
            wavelength,
            cube.unit,
            fitter_kwargs={"filter_non_finite": True},
        )

    # astropy converts the means to nm but not their bounds, so every fit fails.
    fitted, fitter = fit(cube, wavelength.to(u.nm))
    with pytest.raises(ValueError, match="unit of the bounds"):
        make_fit_maps(fitted, cube, fitter=fitter)
    missing = cube[:, 31:]
    fitted, fitter = fit(missing, wavelength)
    maps = make_fit_maps(fitted, missing, fitter=fitter)
    assert np.all(maps["quality"].data == FitQualityFlag.NO_FIT)
    assert maps["mean_1"].uncertainty is None


def test_make_fit_maps_fixed_parameters_and_rest_wavelength(si_iv_line):
    cube = si_iv_line
    model = estimate_starting_values(make_line_model(["Si IV 1403"]), cube)
    model.amplitude_0.fixed = True
    fitted, fitter = _fit(model, cube.data, cube.uncertainty.array, cube.spectral_axis, cube.unit)
    maps = make_fit_maps(fitted, cube, fitter=fitter, rest_wavelength=1402.0 * u.AA)
    assert np.all(np.isnan(maps["amplitude_0"].uncertainty.array))
    assert np.all(np.isfinite(maps["mean_1"].uncertainty.array))
    expected = (maps["mean_1"].data - 1402.0) / 1402.0 * C_KMS
    np.testing.assert_allclose(maps["velocity_1"].data, expected)
    with pytest.raises(ValueError, match="no unit"):
        make_fit_maps(make_line_model(["Si IV 1403"]), cube, fitter=fitter)
    with pytest.raises(TypeError, match="fit_info=True"):
        make_fit_maps(fitted, cube, fitter=TRFLSQFitter())
    fitted, fitter = _fit(
        model, cube.data, cube.uncertainty.array, cube.spectral_axis, cube.unit, fitter=LevMarLSQFitter()
    )
    with pytest.raises(TypeError, match="LevMarLSQFitter"):
        make_fit_maps(fitted, cube, fitter=fitter)


def _fit_mg_ii(model):
    """
    Fit ``model`` to a few spectra of Mg II k and h, and return the fit, the fitter and
    the cube.
    """
    window = "Mg II k 2796"
    cube = read_raster(get_test_filepath(V34_FILE), spectral_windows=window, uncertainty=True)[window][0][:, :2]
    cube = cube.crop([SpectralCoord(2795.4 * u.AA), None, None], [SpectralCoord(2804.5 * u.AA), None, None])
    good = np.isfinite(cube.data) & ~cube.mask
    wavelength = cube.axis_world_coords("em.wl")[0].to(u.AA)
    sigma = np.where(good, cube.uncertainty.array, np.inf)
    return (
        *_fit(estimate_starting_values(model, cube), np.where(good, cube.data, 0), sigma, wavelength, cube.unit),
        cube,
    )


def test_make_fit_maps_velocities_of_several_lines():
    fitted, fitter, cube = _fit_mg_ii(make_line_model(["Mg II k", "Mg II h"]))
    maps = make_fit_maps(fitted, cube, fitter=fitter, residual=False)
    for index, rest in zip((1, 2, 3, 4), (2796.352, 2796.352, 2803.53, 2803.53), strict=True):
        speed = C_KMS / rest
        np.testing.assert_allclose(maps[f"velocity_{index}"].data, speed * (maps[f"mean_{index}"].data - rest))
        np.testing.assert_allclose(maps[f"fwhm_velocity_{index}"].data, speed * maps[f"fwhm_{index}"].data)
        for name in ("mean", "velocity", "fwhm", "fwhm_velocity", "integrated_intensity"):
            assert maps[f"{name}_{index}"].meta.rest_wavelength == rest * u.AA
    # A rest wavelength for one component does not change those of the others.
    k2v = make_fit_maps(fitted, cube, fitter=fitter, rest_wavelength={"k2v": 279.6 * u.nm}, residual=False)
    assert k2v["mean_1"].meta.rest_wavelength.unit == u.AA
    assert u.isclose(k2v["mean_1"].meta.rest_wavelength, 2796 * u.AA)
    np.testing.assert_allclose(k2v["velocity_1"].data, (maps["mean_1"].data / 2796.0 - 1) * C_KMS)
    np.testing.assert_array_equal(k2v["velocity_3"].data, maps["velocity_3"].data)
    for rest in ({"k2v": 0 * u.AA}, [2796.352, 2803.53] * u.AA):
        with pytest.raises(ValueError, match="positive finite scalar"):
            make_fit_maps(fitted, cube, fitter=fitter, rest_wavelength=rest, residual=False)


def test_make_fit_maps_missing_rest_wavelength():
    # For Mg II h, one Gaussian has a name that is not in the line catalog and the other has no name.
    model = (
        make_line_model(["Mg II k"])
        + models.Gaussian1D(1, 2803.53 * u.AA, 0.1 * u.AA, name="h")
        + models.Gaussian1D(1, 2803.53 * u.AA, 0.3 * u.AA)
    )
    fitted, fitter, cube = _fit_mg_ii(model)
    # Relative to Mg II k, the line of the window, their velocities would be wrong by 770 km/s.
    for rest_wavelength, name in ((None, "'h'"), ({"h": 2803.53 * u.AA}, "None")):
        with pytest.raises(ValueError, match=f"No single published line {name}"):
            make_fit_maps(fitted, cube, fitter=fitter, rest_wavelength=rest_wavelength)
    with pytest.raises(ValueError, match="no line named 'H'"):
        make_fit_maps(fitted, cube, fitter=fitter, rest_wavelength={"H": 2803.53 * u.AA})
    with pytest.raises(TypeError, match="rest_wavelength must be an astropy Quantity"):
        make_fit_maps(fitted, cube, fitter=fitter, rest_wavelength={"h": 2803.53})


def test_make_fit_maps_one_spectrum(mg_ii_k):
    cube, wavelength = mg_ii_k
    cube = cube[1:2, 301:302]
    model = estimate_starting_values(make_line_model(["Mg II k"]), cube)
    fitted, fitter = _fit(model, cube.data, cube.uncertainty.array, wavelength, cube.unit)
    maps = make_fit_maps(fitted, cube, fitter=fitter)
    for name in fitted.param_names:
        np.testing.assert_array_equal(maps[name].data, [[getattr(fitted, name).value]], strict=True)
    assert maps["quality"].data.tolist() == [[FitQualityFlag.OK]]
    assert maps["residual"].data.shape == cube.data.shape
    np.testing.assert_allclose(maps["mean_1"].uncertainty.array, _errors(fitter)[..., 2], strict=True)


def _width_map(sigmas, *, error=None, mask=None):
    """
    Convert standard deviations in Å to a map of full widths at half maximum.
    """
    shape = np.shape(sigmas)
    template = make_test_spectrogram_cube(np.zeros((*shape, 2)), WAVELENGTH[:2])[..., 0]
    fwhm = 2 * np.sqrt(2 * np.log(2)) * np.asarray(sigmas, dtype=float)
    uncertainty = None if error is None else StdDevUncertainty(np.full(shape, error))
    return SGCube(fwhm, template.wcs, uncertainty=uncertainty, unit=u.AA, mask=mask)


def test_calculate_non_thermal_velocity_formula():
    # The third width equals the instrumental width.
    sigma = np.array([[0.05, 0.01, 0.02]])
    widths = 2 * np.sqrt(2 * np.log(2)) * sigma
    # At 0 K, there is no thermal width. The comparison with IDL covers the thermal width.
    keywords = {"ion": "Si IV", "temperature": 0 * u.K, "instrumental_fwhm": widths[0, 2] * u.AA}
    velocity = calculate_non_thermal_velocity(_width_map(sigma, error=1e-3), 1402.77 * u.AA, **keywords)
    assert velocity.unit == u.km / u.s
    assert velocity.meta["rest wavelength"] == 1402.77 * u.AA
    radicand = widths**2 - widths[0, 2] ** 2
    expected = C_KMS / (1402.77 * np.sqrt(4 * np.log(2))) * np.sqrt(np.where(radicand > 0, radicand, np.nan))
    np.testing.assert_allclose(velocity.data, expected)
    # Compare the uncertainty with a central difference dv/dW times the FWHM uncertainty of 1e-3 Å.
    step = 1e-6
    shifted = [
        calculate_non_thermal_velocity(_width_map(sigma + sign * step), 1402.77 * u.AA, **keywords).data
        for sign in (1, -1)
    ]
    # The step is in the standard deviation, so convert it to a step in FWHM.
    derivative = (shifted[0] - shifted[1]) / (2 * step * 2 * np.sqrt(2 * np.log(2)))
    np.testing.assert_allclose(velocity.uncertainty.array[0, 0], derivative[0, 0] * 1e-3, rtol=1e-5)
    np.testing.assert_array_equal(velocity.mask, [[False, True, True]])
    assert np.isnan(velocity.data[0, 1])


def test_calculate_non_thermal_velocity_defaults():
    sigma = np.array([[0.05, np.nan]])
    result = calculate_non_thermal_velocity(_width_map(sigma), 1402.77 * u.AA, ion="Si IV")
    # Si IV peaks at log T = 4.9 in CHIANTI's ionization equilibrium.
    keywords = {"ion": "Si IV", "instrumental_fwhm": INSTRUMENTAL_FWHM["FUV2"]}
    expected = calculate_non_thermal_velocity(_width_map(sigma), 1402.77 * u.AA, temperature=10**4.9 * u.K, **keywords)
    np.testing.assert_allclose(result.data, expected.data)
    assert result.mask[0, 1]
    # A hotter ion leaves less width for the non-thermal velocity.
    hotter = calculate_non_thermal_velocity(_width_map(sigma), 1402.77 * u.AA, temperature=2e5 * u.K, **keywords)
    assert hotter.data[0, 0] < result.data[0, 0]


def test_calculate_non_thermal_velocity_non_positive_widths():
    widths = _width_map(
        [[0.05, -0.05, 0, np.nan, -0.05]], error=1e-3, mask=np.array([[False, False, False, False, True]])
    )
    velocity = calculate_non_thermal_velocity(widths, 1402.77 * u.AA, ion="Si IV")
    assert np.isfinite(velocity.data[0, 0])
    assert np.isfinite(velocity.uncertainty.array[0, 0])
    assert np.all(np.isnan(velocity.data[0, 1:]))
    assert np.all(np.isnan(velocity.uncertainty.array[0, 1:]))
    np.testing.assert_array_equal(velocity.mask, [[False, True, True, True, True]])
    # The docstring gives this expression for the widths that are too narrow.
    too_narrow = velocity.mask & ~widths.mask & np.isfinite(widths.data)
    np.testing.assert_array_equal(too_narrow, [[False, True, True, False, False]])


@pytest.mark.parametrize(
    ("keywords", "error", "message"),
    [
        ({"ion": "O I"}, ValueError, "no formation temperature"),
        ({"ion": "Ne VIII"}, ValueError, "no atomic mass for 'Ne VIII', only for ions of H, He"),
        ({"rest_wavelength": 1500 * u.AA}, ValueError, "outside the IRIS passbands"),
        # A log T, which would be read as kelvin
        ({"temperature": 4.9}, TypeError, "temperature"),
        # A wavelength in nm, which would be read as Å
        ({"rest_wavelength": 140.277, "instrumental_fwhm": 0.026 * u.AA}, TypeError, "rest_wavelength"),
    ],
)
def test_calculate_non_thermal_velocity_errors(keywords, error, message):
    with pytest.raises(error, match=message):
        calculate_non_thermal_velocity(
            _width_map([[0.05]]), **{"rest_wavelength": 1402.77 * u.AA, "ion": "Si IV", **keywords}
        )


@pytest.fixture
def nonthermal_widths():
    return QTable.read(get_test_filepath("nonthermal_width/iris_nonthermalwidth_formula.ecsv"))


def test_calculate_non_thermal_velocity_matches_iris_nonthermalwidth(nonthermal_widths):
    _assert_non_thermal_velocity(nonthermal_widths, nonthermal_widths["velocity"].to_value(u.km / u.s))


@pytest.mark.timeout(180)
def test_calculate_non_thermal_velocity_matches_live_idl(idl_environment, nonthermal_widths):
    calls = [f"velocity = dblarr({len(nonthermal_widths)})"]
    for i, row in enumerate(nonthermal_widths):
        element, ion = row["ion"].split()
        # IDL takes the observed 1/e width in km/s, with its own speed of light.
        calls.append(
            f"velocity[{i}] = iris_nonthermalwidth('{element}', '{ion}', {row['wavelength'].value}d, "
            f"{row['fwhm'].value}d / (2 * sqrt(alog(2d))) / {row['wavelength'].value}d * 2.9979d5, "
            f"{row['instrumental_fwhm'].value}d, ti_use={row['log_t']}d)"
        )
    idl = idl_environment.run("\n".join(calls), save_vars=["velocity"])
    _assert_non_thermal_velocity(nonthermal_widths, idl["velocity"])


def _assert_non_thermal_velocity(widths, velocities):
    for row, velocity in zip(widths, velocities, strict=True):
        result = calculate_non_thermal_velocity(
            _width_map([[row["fwhm"].to_value(u.AA) / (2 * np.sqrt(2 * np.log(2)))]]),
            row["wavelength"],
            instrumental_fwhm=row["instrumental_fwhm"],
            temperature=10 ** row["log_t"] * u.K,
            ion=row["ion"],
        )
        # IDL returns -1 where the observed width is too narrow.
        # IDL's c of 2.9979e5 km/s and its older masses and Boltzmann constant change the velocities by about 1e-5.
        np.testing.assert_allclose(
            result.data[0, 0],
            np.nan if velocity == -1 else velocity,
            rtol=3e-5,
            err_msg=f"{row['ion']}, FWHM {row['fwhm']}",
        )
