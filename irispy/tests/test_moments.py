import matplotlib.pyplot as plt
import numpy as np
import pytest

import astropy.units as u
from astropy import constants
from astropy.coordinates import SpectralCoord
from astropy.modeling.models import Gaussian1D
from astropy.nddata import StdDevUncertainty
from astropy.tests.helper import assert_quantity_allclose

from ndcube import NDCollection

from irispy.calibration import calculate_uncertainty, subtract_background
from irispy.constants import DN_UNIT, READOUT_NOISE, SATURATION_LIMIT
from irispy.io import read_raster
from irispy.moments import calculate_intensity, calculate_moments
from irispy.tests.helpers import figure_test, make_test_spectrogram_cube, mark_saturated

SI_IV_WAVELENGTHS = np.linspace(1401, 1405, 161) * u.AA
SI_IV_WINDOWS = [[1401, 1401.8], [1404, 1405]] * u.AA
WHOLE_SPECTRUM = (-5000, 5000) * u.km / u.s
SI_IV_MOMENTS = {"rest_wavelength": 1402.77 * u.AA, "velocity_range": (-107, 107) * u.km / u.s}  # 0.5 Å


def si_iv_on_background(degree):
    x = SI_IV_WAVELENGTHS.to_value(u.AA)
    background = np.polynomial.polynomial.polyval(x - 1403, [30, 4][: degree + 1])
    return np.tile(Gaussian1D(amplitude=500, mean=1402.8, stddev=0.08)(x) + background, (2, 3, 1))


@pytest.mark.parametrize("velocity_range", [np.array([-1.1, 0.1]) / 3 * constants.c, (-110000, 10000) * u.km / u.s])
def test_calculate_moments_asymmetric_velocity_range(velocity_range):
    """
    Both ranges, in m/s and in km/s, cover 1.9 to 3.1 nm.
    """
    wvls = np.linspace(1.0, 5.0, 5) * u.nm
    cube = make_test_spectrogram_cube(np.ones((1, 1, len(wvls))), wvls)
    cube.uncertainty = StdDevUncertainty(3.0)  # one value for all pixels
    moments = calculate_moments(cube, rest_wavelength=3 * u.nm, velocity_range=velocity_range)
    np.testing.assert_allclose(moments["intensity"].uncertainty.array, 3 * np.sqrt(2))
    assert_quantity_allclose(moments["intensity"].data[0, 0] * moments["intensity"].unit, 2 * u.DN)
    assert_quantity_allclose(moments["centroid"].data[0, 0] * moments["centroid"].unit, 2.5 * u.nm)


@pytest.mark.parametrize("velocity_range", [50 * u.km / u.s, (50, -50) * u.km / u.s])
def test_calculate_moments_invalid_velocity_range(velocity_range):
    cube = make_test_spectrogram_cube(np.ones((1, 1, 5)), np.linspace(1.0, 5.0, 5) * u.nm)
    with pytest.raises(ValueError, match="two increasing velocities"):
        calculate_moments(cube, rest_wavelength=3 * u.nm, velocity_range=velocity_range)


def test_calculate_moments_required_arguments(sns_sg_file):
    cube = read_raster(sns_sg_file, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    with pytest.raises(TypeError, match="velocity_range"):
        calculate_moments(cube)
    with pytest.raises(TypeError, match="velocity_range"):
        calculate_moments(cube, velocity_range=None)
    with pytest.raises(ValueError, match="positive"):
        calculate_moments(cube, rest_wavelength=0 * u.nm, velocity_range=WHOLE_SPECTRUM)


def test_calculate_moments_invalid_cube(sns_sg_file, sns_sjicube_1400):
    cube = read_raster(sns_sg_file, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    for wrong, message in ((cube[3, 24], "single spectrum"), (sns_sjicube_1400, "no wavelength axis")):
        with pytest.raises(ValueError, match=message):
            calculate_moments(wrong, velocity_range=WHOLE_SPECTRUM)


def test_calculate_moments_several_lines(raster_sg_file):
    mg = read_raster(raster_sg_file, spectral_windows="Mg II k 2796")["Mg II k 2796"][0]
    crop = mg.crop(*([SpectralCoord(w * u.AA), None, None] for w in (2798.6, 2805)))
    with pytest.raises(ValueError, match="Pass rest_wavelength"):
        calculate_moments(crop, velocity_range=(-100, 100) * u.km / u.s)


@pytest.mark.parametrize(
    ("limits", "rest_wavelength"),
    [
        (None, 2796.352 * u.AA),  # The line of the window
        ((2793, 2796.352), 2796.352 * u.AA),  # The last pixel contains the line, but its center does not reach it
        ((2802, 2805), 2803.53 * u.AA),  # Mg II h
        ((2800, 2802), 2796.352 * u.AA),  # No published line, so the line of the window
        ((2798.6, 2799.0), 2798.823 * u.AA),  # The Mg II triplet lines at 2798.75 and 2798.82 Å count as one
    ],
)
def test_calculate_moments_default_rest_wavelength(raster_sg_file, limits, rest_wavelength):
    """
    A cube without the line of the window uses the only published line that it covers.
    """
    cube = read_raster(raster_sg_file)["Mg II k 2796"][0]
    if limits is not None:
        cube = cube.crop(*([SpectralCoord(wavelength * u.AA), None, None] for wavelength in limits))
    moments = calculate_moments(cube, velocity_range=WHOLE_SPECTRUM)
    assert moments["velocity"].meta.rest_wavelength.unit == u.AA
    assert_quantity_allclose(moments["velocity"].meta.rest_wavelength, rest_wavelength)
    expected = calculate_moments(cube, rest_wavelength=rest_wavelength, velocity_range=WHOLE_SPECTRUM)
    np.testing.assert_allclose(moments["velocity"].data, expected["velocity"].data, rtol=1e-12)


def test_calculate_moments_nan_and_masked_pixels():
    wavelengths = (500 + np.arange(5)) * u.nm
    clean_cube = make_test_spectrogram_cube(
        [[[1.0, 2.0, 0.0, 0.0, 0.0]]], wavelengths, uncertainty=StdDevUncertainty([[[0.1, 0.2, 0.0, 0.0, 0.0]]])
    )

    dirty_cube = make_test_spectrogram_cube(
        [[[1.0, 2.0, 0.0, np.nan, 10.0]]], wavelengths, uncertainty=StdDevUncertainty([[[0.1, 0.2, 0.0, 0.4, 0.5]]])
    )
    dirty_cube.mask = np.array([[[False, False, False, False, True]]])

    clean_moments = calculate_moments(clean_cube, rest_wavelength=501 * u.nm, velocity_range=WHOLE_SPECTRUM)
    dirty_moments = calculate_moments(dirty_cube, rest_wavelength=501 * u.nm, velocity_range=WHOLE_SPECTRUM)

    assert clean_moments.keys() == dirty_moments.keys()
    for key in clean_moments:
        assert clean_moments[key].unit == dirty_moments[key].unit
        assert not dirty_moments[key].mask[0, 0]
        np.testing.assert_allclose(dirty_moments[key].data, clean_moments[key].data, equal_nan=True)
        if key == "saturated":
            continue
        error = clean_moments[key].uncertainty.array
        assert np.isfinite(error).all()
        np.testing.assert_allclose(dirty_moments[key].uncertainty.array, error)


def test_calculate_moments_known_gaussians():
    wavelengths = np.linspace(1402, 1403.5, 100) * u.AA
    centers = [1402.77, 1402.80] * u.AA
    width = 0.05 * u.AA
    spectra = [Gaussian1D(10, center, width)(wavelengths) for center in centers]
    cube = make_test_spectrogram_cube(np.array([spectra]), wavelengths)
    maps = calculate_moments(cube, **SI_IV_MOMENTS)
    expected = {
        "intensity": cube.data.sum(axis=-1)[0] * u.DN,
        "centroid": centers,
        "stddev": width,
        "velocity": ((centers - centers[0]) / centers[0] * constants.c).to(u.km / u.s),
        "stddev_velocity": (width / centers[0] * constants.c).to(u.km / u.s),
    }
    assert isinstance(maps, NDCollection)
    assert maps.aligned_axes == dict.fromkeys((*expected, "saturated"), (0, 1))
    for name, value in expected.items():
        result = maps[name]
        assert result.uncertainty is None
        assert result.unit == value.unit
        actual = result.data[0] * result.unit
        assert_quantity_allclose(actual, value, atol=1 * u.m / u.s if name == "velocity" else None)


@figure_test
def test_calculate_moments_known_gaussian_figure():
    """
    Plot the moment maps of known Gaussian profiles.
    """
    wvls = np.linspace(1402.0, 1403.5, 100) * u.Angstrom
    rest_wvl = 1402.77 * u.Angstrom
    # Per-row properties: (amplitude, stddev in Å, Doppler shift in km/s)
    row_props = [
        (5.0, 0.03, -20.0),  # row 0: faint, narrow, blue
        (10.0, 0.05, 0.0),  # row 1: medium, medium, rest
        (15.0, 0.07, 20.0),  # row 2: bright, wide, red
    ]
    data = np.zeros((3, 3, len(wvls)))
    for row, (amp, std, vel) in enumerate(row_props):
        offset = (rest_wvl * vel * u.km / u.s / constants.c).to(u.Angstrom).value
        mean_wvl = rest_wvl.value + offset
        gauss = Gaussian1D(amplitude=amp, mean=mean_wvl, stddev=std)
        spectrum = gauss(wvls.value)
        data[row, :, :] = spectrum
    cube = make_test_spectrogram_cube(data, wvls)
    moments = calculate_moments(cube, rest_wavelength=rest_wvl, velocity_range=(-107, 107) * u.km / u.s)
    intensity = moments["intensity"]
    velocity = moments["velocity"]
    width = moments["stddev"]
    centroid = moments["centroid"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    # Panel 1: all three Gaussian profiles overlaid
    ax = axes[0, 0]
    row_colors = ["C0", "k", "C3"]
    row_labels = ["Row 0 (amp=5, std=0.03, v=-20)", "Row 1 (amp=10, std=0.05, v=0)", "Row 2 (amp=15, std=0.07, v=+20)"]
    for row in range(3):
        ax.step(wvls.value, data[row, 1, :], where="mid", color=row_colors[row], alpha=0.5, label=row_labels[row])
        ax.plot(wvls.value, data[row, 1, :], "o", color=row_colors[row], markersize=3, alpha=0.7)
        c = (centroid.data[row, 1] * centroid.unit).to(u.Angstrom).value
        ax.axvline(c, color=row_colors[row], linestyle="--", alpha=0.7)
    ax.set_xlabel("Wavelength [AA]")
    ax.set_ylabel("Intensity [DN]")
    ax.set_title("Input spectra: three different Gaussians")
    ax.legend(loc="upper right", fontsize=7)
    # Panel 2: intensity map (three bands: faint / medium / bright)
    ax = axes[0, 1]
    im = ax.imshow(intensity.data, origin="lower", cmap="viridis")
    ax.set_title(f"Intensity [{intensity.unit}]")
    ax.set_xlabel("x pixel")
    ax.set_ylabel("y pixel")
    plt.colorbar(im, ax=ax)
    # Panel 3: velocity map (three bands: blue / white / red)
    ax = axes[1, 0]
    im = ax.imshow(velocity.data, origin="lower", cmap="coolwarm", vmin=-25, vmax=25)
    ax.set_title(f"Velocity [{velocity.unit}]")
    ax.set_xlabel("x pixel")
    ax.set_ylabel("y pixel")
    for row in range(3):
        actual_v = velocity.data[row, 1]
        ax.text(1.0, row, f"{actual_v:.1f}", ha="center", va="center", color="black", fontsize=9, fontweight="bold")
    plt.colorbar(im, ax=ax)
    # Panel 4: width map (three bands: narrow / medium / wide)
    ax = axes[1, 1]
    im = ax.imshow(width.data, origin="lower", cmap="plasma")
    ax.set_title(f"Width [{width.unit}]")
    ax.set_xlabel("x pixel")
    ax.set_ylabel("y pixel")
    plt.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def test_calculate_moments_min_intensity():
    """
    In every moment map, only spectra below ``min_intensity`` are masked.
    """
    wvls = np.linspace(1402.0, 1403.5, 100) * u.Angstrom
    spectrum = Gaussian1D(amplitude=10.0, mean=1402.77, stddev=0.05)(wvls.value)
    # Spectra above, at and below the threshold
    data = np.stack([2 * spectrum, spectrum, 0.5 * spectrum]).reshape(1, 3, -1)
    cube = make_test_spectrogram_cube(data, wvls, uncertainty=StdDevUncertainty(np.ones(data.shape)))
    threshold = calculate_moments(cube, velocity_range=WHOLE_SPECTRUM)["intensity"].data[0, 1] * u.DN
    moments = calculate_moments(
        cube, rest_wavelength=1402.77 * u.Angstrom, min_intensity=threshold, velocity_range=WHOLE_SPECTRUM
    )
    for key in ("intensity", "centroid", "stddev", "velocity", "stddev_velocity"):
        np.testing.assert_array_equal(moments[key].mask[0], [False, False, True], err_msg=key)
        for values in (moments[key].data[0], moments[key].uncertainty.array[0]):
            np.testing.assert_array_equal(np.isnan(values), [False, False, True], err_msg=key)


def test_calculate_moments_saturated():
    wvls = (500 + np.arange(5)) * u.nm
    # Row 0 is just below the limit, rows 1 and 2 have a clipped pixel, and row 3 has -Inf and NaN.
    data = np.tile([1.0, 2.0, 16181.75, 2.0, 1.0], (4, 1))
    data[1, 2], data[2, 0], data[3, 0], data[3, 4] = SATURATION_LIMIT.value, SATURATION_LIMIT.value, -np.inf, np.nan
    cube = make_test_spectrogram_cube(data[np.newaxis], wvls)
    mark_saturated(cube, cube.data >= SATURATION_LIMIT.value)
    moments = calculate_moments(cube, rest_wavelength=502 * u.nm, velocity_range=WHOLE_SPECTRUM)
    np.testing.assert_array_equal(moments["saturated"].data, [[False, True, True, False]])
    for key, moment in moments.items():
        if key == "saturated":
            assert moment.mask is None or not moment.mask.any()
            continue
        assert np.isnan(moment.data[0, 1:3]).all(), key
        assert np.isfinite(moment.data[0, [0, 3]]).all(), key
        np.testing.assert_array_equal(moment.mask, [[False, True, True, False]], err_msg=key)
    # At 500 nm, the only pixel of row 2 is clipped and that of row 3 is -Inf
    first = calculate_moments(cube[..., :1], rest_wavelength=502 * u.nm, velocity_range=WHOLE_SPECTRUM)
    np.testing.assert_array_equal(first["saturated"].mask, [[False, False, False, True]])
    np.testing.assert_array_equal(np.isnan(first["intensity"].data), [[False, False, True, True]])
    # Only pixels within velocity_range count. 700 km/s is 1.17 nm, which leaves out the clipped pixel at 500 nm.
    inside = calculate_moments(cube, rest_wavelength=502 * u.nm, velocity_range=(-700, 700) * u.km / u.s)
    np.testing.assert_array_equal(inside["saturated"].data, [[False, True, False, False]])
    # A user can unmask a clipped pixel to use its value
    cube.mask[0, 1, 2] = False
    unmasked = calculate_moments(cube, rest_wavelength=502 * u.nm, velocity_range=WHOLE_SPECTRUM)
    assert not unmasked["saturated"].data[0, 1]


def test_calculate_moments_saturated_after_correction_or_rebin(clipped_raster):
    cube = clipped_raster["C II 1336"][0]
    for view in (cube, cube.apply_exposure_time_correction()):
        saturated = calculate_moments(view, velocity_range=WHOLE_SPECTRUM)["saturated"].data
        assert saturated[0, 20]
        assert saturated.sum() == 1
    binned = cube.rebin((1, 2, 1))
    assert binned.mask[0, 10, 12]
    assert calculate_moments(binned, velocity_range=WHOLE_SPECTRUM)["saturated"].data[0, 10]


def test_calculate_moments_saturated_after_subtract_background():
    data = si_iv_on_background(1)
    data[1, 2, 80] = SATURATION_LIMIT.value  # 1403.0 Å, within velocity_range
    data[0, 1, 1:] = SATURATION_LIMIT.value  # one unsaturated pixel in the windows, too few to fit a straight line
    cube = make_test_spectrogram_cube(data, SI_IV_WAVELENGTHS)
    mark_saturated(cube, cube.data >= SATURATION_LIMIT.value)
    corrected = subtract_background(cube, SI_IV_WINDOWS)
    assert np.isnan(corrected.data[0, 1, 0])
    np.testing.assert_array_equal(corrected.data[0, 1, 1:], SATURATION_LIMIT.value)
    moments = calculate_moments(corrected, **SI_IV_MOMENTS)
    saturated = np.zeros((2, 3), dtype=bool)
    saturated[0, 1] = saturated[1, 2] = True
    np.testing.assert_array_equal(moments["saturated"].data, saturated)
    assert not moments["saturated"].mask[0, 1]
    assert np.isnan(moments["intensity"].data[1, 2])
    assert np.isfinite(moments["intensity"].data[0, 0])


def test_calculate_moments_spectra_without_pixels():
    # One spectrum is masked within velocity_range. Another is NaN, as it has too few pixels to fit its background.
    mask = np.zeros((2, 3, SI_IV_WAVELENGTHS.size), dtype=bool)
    mask[0, 1, (SI_IV_WAVELENGTHS >= 1402.2 * u.AA) & (SI_IV_WAVELENGTHS <= 1403.4 * u.AA)] = True
    in_windows = (SI_IV_WAVELENGTHS <= 1401.8 * u.AA) | (SI_IV_WAVELENGTHS >= 1404 * u.AA)
    mask[1, 2, np.flatnonzero(in_windows)[1:]] = True  # one pixel left for a straight line
    cube = make_test_spectrogram_cube(si_iv_on_background(1), SI_IV_WAVELENGTHS, mask=mask)
    moments = calculate_moments(subtract_background(cube, SI_IV_WINDOWS), **SI_IV_MOMENTS)
    for name, moment in moments.items():
        assert moment.mask[0, 1], name
        assert moment.mask[1, 2], name
        assert not moment.mask[0, 0], name
        assert np.isfinite(moment.data[0, 0]), name
    assert np.isnan(moments["intensity"].data[0, 1])


@pytest.mark.parametrize(("background", "peak"), [(50, 1000), (0, 100)])
def test_calculate_moments_uncertainty_monte_carlo(background, peak):
    # 4000 realizations of a Si IV line with FUV photon and readout noise
    rng = np.random.default_rng(0)
    wavelengths = np.arange(1402.0, 1403.5, 0.02596) * u.AA
    truth = background + peak * np.exp(-0.5 * ((wavelengths.value - 1402.77) / 0.05) ** 2)
    photons_per_dn = DN_UNIT["FUV"].to(u.photon)
    readout = READOUT_NOISE["FUV"].to_value(DN_UNIT["FUV"])
    data = rng.poisson(np.broadcast_to(truth * photons_per_dn, (1, 4000, truth.size))) / photons_per_dn
    data += rng.normal(0, readout, data.shape)
    sigma = calculate_uncertainty(data, READOUT_NOISE["FUV"], DN_UNIT["FUV"])
    cube = make_test_spectrogram_cube(data, wavelengths, uncertainty=StdDevUncertainty(sigma))
    moments = calculate_moments(cube, rest_wavelength=1402.77 * u.AA, velocity_range=(-64, 64) * u.km / u.s)
    for key in moments.keys() - {"saturated"}:
        # A few of the faint lines have no width
        ratio = np.nanmedian(moments[key].uncertainty.array) / np.nanstd(moments[key].data)
        assert 0.95 < ratio < 1.05, key


def test_calculate_moments_uncertainty_by_hand(monkeypatch):
    # Split the six spectra between two chunks
    monkeypatch.setattr("irispy.moments._CHUNK_ROWS", 4)
    data = [
        [
            [2.0, -1.0, 3.0],  # offsets of -1.25, -0.25 and 0.75 Å from the centroid, and a variance of 1.1875 Å^2
            [-1.0, 4.0, -1.0],  # a variance of -1 Å^2
            [33.9, 0.0, 0.0],  # a width of 0, which rounding turns into 6e-14 Å
            [np.nan, np.nan, 33.9],  # a width of 0 and no uncertainty of the centroid
            [33.9, -0.9, -2.0],  # a centroid below 500 Å
            [-1.0, -2.0, np.nan],
        ]
    ]
    sigma = [[[0.1, 0.2, 0.3], *[[0.1, 0.1, 0.1]] * 5]]
    cube = make_test_spectrogram_cube(data, [500.0, 501.0, 502.0] * u.AA, uncertainty=StdDevUncertainty(sigma))
    moments = calculate_moments(cube, rest_wavelength=500.5 * u.AA, velocity_range=WHOLE_SPECTRUM)
    np.testing.assert_allclose(moments["intensity"].data[0], [4, 2, 33.9, 33.9, 31, -3])
    np.testing.assert_allclose(moments["centroid"].data[0], [501.25, 501, 500, 502, np.nan, np.nan])
    np.testing.assert_allclose(moments["stddev"].data[0], [np.sqrt(1.1875), np.nan, 0, 0, np.nan, np.nan], atol=1e-12)
    centroid_error = np.array([np.sqrt(0.06875) / 4, np.sqrt(0.02) / 2, np.sqrt(0.05) / 33.9, *[np.nan] * 3])
    width_error = np.array([np.sqrt(0.0871875 / 1.1875) / 8, *[np.nan] * 5])
    speed = constants.c.to_value(u.km / u.s) / 500.5
    expected = {
        "intensity": np.sqrt([0.14, 0.03, 0.03, 0.01, 0.03, 0.02]),
        "centroid": centroid_error,
        "stddev": width_error,
        "velocity": centroid_error * speed,
        "stddev_velocity": width_error * speed,
    }
    for key, error in expected.items():
        assert isinstance(moments[key].uncertainty, StdDevUncertainty)
        np.testing.assert_allclose(moments[key].uncertainty.array[0], error, rtol=1e-10, err_msg=key)


@pytest.mark.parametrize(
    ("method", "values", "errors"),
    [("mean", [3, 4, np.nan], [np.sqrt(0.13) / 2, 0.3, np.nan]), ("sum", [6, 4, np.nan], [np.sqrt(0.13), 0.3, np.nan])],
)
def test_calculate_intensity_by_hand(method, values, errors):
    # The window holds the pixels at 501 and 502 nm; NaN and masked pixels are left out
    mask = np.zeros((1, 3, 4), dtype=bool)
    mask[0, 2, 1:3] = True
    cube = make_test_spectrogram_cube(
        [[[1.0, 2.0, 4.0, 8.0], [1.0, np.nan, 4.0, 8.0], [1.0, 2.0, 4.0, 8.0]]],
        [500.0, 501.0, 502.0, 503.0] * u.nm,
        uncertainty=StdDevUncertainty(np.broadcast_to([0.1, 0.2, 0.3, 0.4], (1, 3, 4))),
        mask=mask,
    )
    window = calculate_intensity(cube, [5005, 5025] * u.AA, method=method)
    assert window.unit == cube.unit
    assert isinstance(window.uncertainty, StdDevUncertainty)
    np.testing.assert_allclose(window.data[0], values)
    np.testing.assert_allclose(window.uncertainty.array[0], errors)
    np.testing.assert_array_equal(window.mask[0], [False, False, True])
    np.testing.assert_array_equal(calculate_intensity(cube, [5025, 5005] * u.AA, method=method).data, window.data)


def test_calculate_intensity_global_coords(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    for spectra in (cube, cube[:, :, :10].rebin((1, 1, 2, 1)), cube[1, :, :10].rebin((1, 2, 1))):
        result = calculate_intensity(spectra, [1402, 1404] * u.AA)
        assert "wavelength" not in result.global_coords
        assert "wavelength" not in result[1].global_coords
    result = calculate_intensity(cube, [1402, 1404] * u.AA)
    assert result.uncertainty is None  # The raster was read without an uncertainty
    assert "wavelength" not in result[1, 2].global_coords
    assert result[1, 2].time == cube.time[1, 2]
    assert_quantity_allclose(cube[..., 1].global_coords["wavelength"], cube.spectral_axis[1])
    cube.global_coords.add("target", "custom:target", "AR 12345")
    cube.extra_coords.add("exposure number", 1, np.arange(cube.shape[1]) * u.one, physical_types="custom:number")
    result = calculate_intensity(cube[0, 2], [1402, 1404] * u.AA)
    assert result.global_coords["target"] == "AR 12345"
    assert result.global_coords["exposure number"] == 2


@pytest.mark.parametrize(
    ("wavelength_range", "kwargs", "match"),
    [
        ([501, 502] * u.nm, {"method": "median"}, "method must be"),
        ([501.2, 501.8] * u.nm, {}, "No wavelengths between"),
        ([501] * u.nm, {}, "two wavelengths"),
    ],
)
def test_calculate_intensity_invalid_input(wavelength_range, kwargs, match):
    cube = make_test_spectrogram_cube(np.ones((1, 1, 3)), [500.0, 501.0, 502.0] * u.nm)
    with pytest.raises(ValueError, match=match):
        calculate_intensity(cube, wavelength_range, **kwargs)
