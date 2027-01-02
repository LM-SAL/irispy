import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pytest

import astropy.units as u
from astropy.coordinates import SpectralCoord
from astropy.io import fits

from irispy._visualization import LON_AXIS_LABEL
from irispy.data.test import get_test_filepath
from irispy.io import read_raster
from irispy.rgb import calculate_rgb, plot_rgb
from irispy.tests.helpers import figure_test

colorsynth = pytest.importorskip("colorsynth")


@pytest.fixture
def si_iv_cube(sns_sg_file):
    return read_raster(sns_sg_file)["Si IV 1403"][0]


def test_calculate_rgb_spectra_without_data(si_iv_cube):
    """
    A spectrum without valid pixels in ``velocity_range`` is NaN.

    In this file, 748 spectra have no data, and the test masks one more.
    """
    no_data = np.all(si_iv_cube.mask | ~np.isfinite(si_iv_cube.data), axis=-1)
    assert no_data.sum() == 748
    lower, upper = ([-100, 100] * u.km / u.s).to(u.AA, equivalencies=u.doppler_optical(si_iv_cube.meta.rest_wavelength))
    wavelength = si_iv_cube.spectral_axis.to(u.AA)
    si_iv_cube.mask[100, 20, (wavelength >= lower) & (wavelength <= upper)] = True
    assert not no_data[100, 20]
    no_data[100, 20] = True
    rgb, (intensity, _, _) = calculate_rgb(si_iv_cube)
    np.testing.assert_allclose(intensity.max(), np.percentile(si_iv_cube.data[~si_iv_cube.mask], 99.9))
    np.testing.assert_array_equal(np.isnan(rgb), np.repeat(no_data[..., np.newaxis], 3, axis=-1))
    assert np.all(np.isfinite(calculate_rgb(si_iv_cube, velocity_range=None)[0][100, 20]))


def test_rgb_default_rest_wavelength(raster_sg_file):
    """
    The first crop covers Mg II h.

    The last pixel of the second crop contains Mg II k, but its center does not reach
    the line.
    """
    cube = read_raster(raster_sg_file)["Mg II k 2796"][0]
    for limits, rest_wavelength in (((2802, 2805), 2803.53 * u.AA), ((2793, 2796.352), 2796.352 * u.AA)):
        crop = cube.crop(*([SpectralCoord(wavelength * u.AA), None, None] for wavelength in limits))
        expected, _ = calculate_rgb(crop, rest_wavelength=rest_wavelength)
        np.testing.assert_allclose(calculate_rgb(crop)[0], expected)
        fig, ax = plt.subplots()
        plot_rgb(crop, ax=ax)
        np.testing.assert_allclose(_velocity_axis(fig).get_ylim(), (-100, 100))
        plt.close(fig)


def test_calculate_rgb_decreasing_velocity_range(si_iv_cube):
    with pytest.raises(ValueError, match="two increasing velocities"):
        calculate_rgb(si_iv_cube, velocity_range=[100, -100] * u.km / u.s)


def test_calculate_rgb_colorbar_vmin(clipped_raster):
    # These three bins measure 5.5, 13.5 and 5.5 DN. Only the middle one contributes color.
    spectrum = clipped_raster["Si IV 1403"][0, 1:2, 2:3, 239:242]
    rgb, (intensity, _, colors) = calculate_rgb(spectrum, vmin=5.5 * u.DN, vmax=13.5 * u.DN, velocity_range=None)
    np.testing.assert_allclose(intensity[[0, -1], 1], (5.5, 13.5))
    np.testing.assert_allclose(colors[-1, 1], rgb[0, 0], atol=1e-7)


def test_plot_rgb_zero_rest_wavelength(si_iv_cube):
    with pytest.raises(ValueError, match="positive finite scalar"):
        plot_rgb(si_iv_cube, rest_wavelength=0 * u.AA, velocity_range=None)


def test_calculate_rgb_stretch_below_vmin(si_iv_cube):
    """
    ``vmin`` maps fainter pixels below zero, where `numpy.sqrt` gives NaN.
    """
    rgb, _ = calculate_rgb(si_iv_cube, vmin=np.nanmedian(si_iv_cube.data) * u.DN, stretch=np.sqrt)
    np.testing.assert_array_equal(np.isnan(rgb), np.isnan(calculate_rgb(si_iv_cube)[0]))


def test_calculate_rgb_colors_the_short_wavelength_line_blue(si_iv_cube):
    # The Si IV peaks in rows 1 and 12 lie at 1402.68 and 1402.93 Å.
    rgb, _ = calculate_rgb(si_iv_cube)
    blue, red = rgb[0, 1], rgb[0, 12]
    assert blue[2] > blue[0]
    assert red[0] > red[2]


def test_calculate_rgb_sliced(raster_sg_files):
    scans = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    rgb, (_, _, colors) = calculate_rgb(scans, vmax=300 * u.DN)
    assert colors.shape[1:] == (scans.shape[-1], 3)
    assert np.nanmin(rgb) >= 0
    assert np.nanmax(rgb) <= 1
    np.testing.assert_array_equal(calculate_rgb(scans[1], vmax=300 * u.DN)[0], rgb[1])
    np.testing.assert_array_equal(calculate_rgb(scans[1, 3], vmax=300 * u.DN)[0], rgb[1, 3])


def test_calculate_rgb_entirely_masked_cube(si_iv_cube):
    # The first slit row has no valid pixels in any exposure.
    cube = si_iv_cube[:, :1]
    assert cube.mask.all()
    with pytest.raises(ValueError, match="no intensity range to map"):
        calculate_rgb(cube)
    rgb, _ = calculate_rgb(cube, vmax=1 * u.DN)
    assert np.all(np.isnan(rgb))


def test_plot_rgb_missing_pointing_at_end():
    filename = get_test_filepath("data_gap/iris_l2_20150622_212524_3620104038_raster_t000_r00049_test.fits")
    scan = read_raster(filename, spectral_windows="C II 1336")["C II 1336"][0]
    # The last nine steps have no pointing.
    mesh = plot_rgb(scan).collections[0]
    measured = plot_rgb(scan[:7]).collections[0]
    np.testing.assert_allclose(mesh.get_coordinates(), measured.get_coordinates(), rtol=1e-12)
    np.testing.assert_allclose(mesh.get_array(), measured.get_array())
    plt.close("all")


def test_plot_rgb_pointing_gap(tmp_path, raster_sg_file):
    files = [raster_sg_file]
    for scan in ("r00066", "r00067"):
        name = f"iris_l2_20140329_140938_3860258481_raster_t000_{scan}_test.fits"
        with fits.open(get_test_filepath(f"data_gap/{name}")) as hdus:
            # Match the 109 slit rows kept in the first Si IV cutout.
            hdus[5].data = hdus[5].data[:, :109]
            hdus.writeto(tmp_path / name)
        files.append(tmp_path / name)
    window = read_raster(files, spectral_windows="Si IV 1403")["Si IV 1403"]
    # The middle scan is empty. In the last scan only step 2 has pointing.
    visits = window[:, 2]
    np.testing.assert_array_equal(
        np.isfinite(visits.axis_world_coords("custom:pos.helioprojective.lon")[0].Ty).all(axis=1), [True, False, True]
    )
    for cube in (visits, window[2], window[0, :1], window[0, :, 20:21]):
        rgb, _ = calculate_rgb(cube)
        assert rgb.shape == (*cube.shape[:-1], 3)
        with pytest.raises(ValueError, match=r"continuous.*calculate_rgb"):
            plot_rgb(cube)


@pytest.mark.parametrize("item", [slice(None), (0, 3)])
def test_plot_rgb_not_one_scan(raster_sg_files, item):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"][item]
    with pytest.raises(ValueError, match=r"one scan.*cube\[0\]"):
        plot_rgb(cube)


@pytest.mark.parametrize(
    "overrides",
    [
        lambda cube: {"rest_wavelength": cube.meta.rest_wavelength + 0.3 * u.AA},
        lambda _: {"velocity_norm": lambda v: np.arcsinh(v.to_value(u.km / u.s) / 25)},
    ],
    ids=["rest_wavelength", "velocity_norm"],
)
def test_plot_rgb_options(si_iv_cube, overrides):
    kwargs = {"vmax": 100 * u.DN, **overrides(si_iv_cube)}
    rgb, (_, _, colorbar) = calculate_rgb(si_iv_cube, **kwargs)
    default_rgb, (_, _, default_colorbar) = calculate_rgb(si_iv_cube, vmax=100 * u.DN)
    assert not np.allclose(rgb, default_rgb, equal_nan=True)
    assert not np.allclose(colorbar, default_colorbar)

    ax = plot_rgb(si_iv_cube, **kwargs)
    cax = next(a for a in ax.figure.axes if a.get_ylabel().startswith("Wavelength"))
    np.testing.assert_allclose(ax.collections[0].get_array(), rgb)
    np.testing.assert_allclose(cax.collections[0].get_array(), colorbar)
    plt.close(ax.figure)


def test_rgb_several_lines(raster_sg_file):
    mg = read_raster(raster_sg_file, spectral_windows="Mg II k 2796")["Mg II k 2796"][0]
    crop = mg.crop(*([SpectralCoord(w * u.AA), None, None] for w in (2798.6, 2805)))
    for render in (calculate_rgb, plot_rgb):
        with pytest.raises(ValueError, match="Pass rest_wavelength"):
            render(crop)
    ax = plot_rgb(crop, rest_wavelength=2803.53 * u.AA)
    np.testing.assert_allclose(_velocity_axis(ax.figure).get_ylim(), (-100, 100))
    plt.close(ax.figure)
    ax = plot_rgb(crop, velocity_range=None, rest_wavelength=False)
    assert _velocity_axis(ax.figure) is None
    plt.close(ax.figure)


def test_plot_rgb_whole_window(si_iv_cube):
    """
    ``velocity_range=None`` uses the whole window, here a slice that ends 3.7 Å before
    the rest wavelength.
    """
    si_iv_cube = si_iv_cube[:, :, :3]
    wavelength = si_iv_cube.spectral_axis.to(u.AA)
    assert si_iv_cube.meta.rest_wavelength > wavelength.max()
    message = r"No wavelength of the window, .* km / s of rest_wavelength=1402\.770 Angstrom; pass"
    for render in (calculate_rgb, plot_rgb):
        with pytest.raises(ValueError, match=message):
            render(si_iv_cube)
    expected, _ = calculate_rgb(si_iv_cube, velocity_range=None)
    assert np.any(expected > 0)
    fig, ax = plt.subplots()
    plot_rgb(si_iv_cube, ax=ax, velocity_range=None)
    np.testing.assert_allclose(ax.collections[0].get_array(), expected)
    cax = next(a for a in fig.axes if a.get_ylabel().startswith("Wavelength"))
    np.testing.assert_allclose(cax.get_ylim(), (wavelength.value.min(), wavelength.value.max()))
    assert _velocity_axis(fig) is not None
    plt.close(fig)


def test_plot_rgb_xlabel(si_iv_cube, raster_sg_file):
    ax = plot_rgb(si_iv_cube)
    assert ax.get_xlabel() == "Time [UTC]"
    assert isinstance(ax.xaxis.get_major_formatter(), matplotlib.dates.ConciseDateFormatter)
    ax = plot_rgb(read_raster(raster_sg_file)["Si IV 1403"][0])
    assert ax.get_xlabel() == LON_AXIS_LABEL
    plt.close("all")


def _velocity_axis(fig):
    # matplotlib lists a secondary axis in child_axes of its parent, not in fig.axes, and sets its limits
    # when it draws the figure.
    fig.canvas.draw()
    children = [child for ax in fig.axes for child in ax.child_axes]
    return next((ax for ax in children if "Velocity" in ax.get_ylabel()), None)


def test_plot_rgb_colorbar_velocity_axis(si_iv_cube):
    ax = plot_rgb(si_iv_cube, velocity_range=[-60, 40] * u.km / u.s)
    np.testing.assert_allclose(_velocity_axis(ax.figure).get_ylim(), (-60, 40))
    ax = plot_rgb(si_iv_cube, rest_wavelength=False)
    assert _velocity_axis(ax.figure) is None
    plt.close("all")


def test_plot_rgb_colorbar_height(si_iv_cube):
    """
    A fixed aspect makes the image smaller, and the colorbar must keep the same height.
    """
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    plot_rgb(si_iv_cube, ax=ax, aspect="equal")
    fig.canvas.draw()
    cax = next(a for a in fig.axes if a.get_ylabel().startswith("Wavelength"))
    np.testing.assert_allclose(cax.get_window_extent().height, ax.get_window_extent().height)
    plt.close(fig)


def test_calculate_rgb_burst_contrast(bursts_si_iv_raster):
    cube = bursts_si_iv_raster[0]
    linear, _ = calculate_rgb(cube, vmax=100 * u.DN)
    stretched, _ = calculate_rgb(cube, vmax=100 * u.DN, stretch=np.sqrt, velocity_range=(-50, 50) * u.km / u.s)
    # The burst is bright in both panels. The stretch brings out the faint corner.
    for rgb in (linear, stretched):
        assert rgb[24, 26].mean() > rgb[0, 0].mean()
    assert stretched[0, 0].mean() > linear[0, 0].mean()


@figure_test
def test_plot_rgb_figure(bursts_si_iv_raster):
    cube = bursts_si_iv_raster[0]
    fig, axes = plt.subplots(nrows=2, figsize=(9, 6), layout="constrained")
    plot_rgb(cube, ax=axes[0], vmax=100 * u.DN)
    axes[0].set_title("±100 km/s, linear scale")
    plot_rgb(cube, ax=axes[1], vmax=100 * u.DN, stretch=np.sqrt, velocity_range=[-50, 50] * u.km / u.s)
    axes[1].set_title("±50 km/s, square-root stretch")
    return fig


def test_calculate_rgb_saturated(clipped_raster):
    cube = clipped_raster["Si IV 1403"][0]
    # Only the two clipped pixels fall in this band at step 1, row 2.
    rgb, _ = calculate_rgb(cube, velocity_range=(38, 47) * u.km / u.s)
    assert np.isnan(rgb[1, 2]).all()
    assert np.isfinite(rgb[1, 3]).all()
