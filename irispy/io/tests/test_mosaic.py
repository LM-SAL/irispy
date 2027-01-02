import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

import astropy.units as u
from astropy.tests.helper import assert_quantity_allclose
from astropy.time import Time

from sunpy.coordinates import get_earth

from irispy.bright_events import find_bright_spectral_events
from irispy.constants import DN_UNIT
from irispy.data.test import get_test_filepath
from irispy.io import fits_info, read_mosaic, read_observation
from irispy.mg_features import calculate_mg_features
from irispy.moments import calculate_intensity, calculate_moments
from irispy.mosaic import MosaicCube

MG_II_CUT = get_test_filepath("mosaic/IRISMosaic_20150222_MgIIk_test.fits")
SI_IV_CUT = get_test_filepath("mosaic/IRISMosaic_20150222_Si1403_test.fits.gz")


def test_fits_info_mosaic(capsys):
    fits_info(MG_II_CUT)
    out = capsys.readouterr().out
    assert "Observation: Full-disk mosaic\n" in out
    assert out.splitlines()[5].endswith(" Mosaic")
    assert out.splitlines()[-1].endswith(" Y coordinate in the Level 2 frame")


def test_read_mosaic():
    cube = read_mosaic(MG_II_CUT)
    assert isinstance(cube, MosaicCube)
    assert str(cube)
    assert cube.shape == (3, 20, 16)
    assert cube.spectral_axis.shape == (16,)
    assert cube.data.dtype == np.float32
    assert cube.data[1, 0, 7] == 32.5
    with pytest.raises(ValueError, match="no exposure time"):
        cube.exposure_time  # NOQA: B018
    assert np.isnan(cube.data[cube.mask]).all()
    assert cube.meta.file_recorded_pixels is None
    assert cube.meta.file_missing_pixels is None
    assert cube.meta.file_percent_present is None
    # The position no raster covered (raw -31968, 0 DN) and the one Level 2 fill value (raw -32764, -199 DN)
    assert cube.mask.sum() == 20 * 16 + 1
    assert cube.mask[0].all()
    assert cube.mask[2, 19, 14]
    assert "saturated" not in cube.meta
    assert cube.meta["time"][2, 19].isot == "2015-02-22T21:17:44.280"
    assert cube.meta["time"].mask.sum(axis=1).tolist() == [20, 0, 0]
    # A mosaic has no time coordinate table, so its time is that of the meta
    assert cube.time[2, 19] == cube.meta["time"][2, 19]
    # Column 541 and row 5626 (0-based) of the whole file, whose header grid is within 0.01 arcsec of the WCS
    wavelength, coord = cube.wcs.pixel_to_world(7, 0, 1)
    assert_quantity_allclose(wavelength, 2796.352 * u.AA)
    assert_quantity_allclose(
        [coord.Tx, coord.Ty],
        [-0.389693 + (541 + 1 - 502) * 1.99523, -0.236448 + (5626 + 1 - 3006) * 0.332719] * u.arcsec,
        atol=0.01 * u.arcsec,
    )
    assert coord.obstime == Time("2015-02-22T20:47:42.140")
    assert cube.celestial_frame.is_equivalent_frame(coord.frame)
    assert_quantity_allclose(coord.observer.radius, get_earth("2015-02-22T20:47:42.140").radius)
    assert_quantity_allclose(cube.meta.rest_wavelength, 2796.352 * u.AA)
    assert cube.meta.fov_center is None
    assert "2796.352 Angstrom" in str(cube.meta)


def test_mosaic_saturated_pixel():
    cube = read_mosaic(get_test_filepath("mosaic/IRISMosaic_20131027_Si1393_test.fits.gz"))
    assert cube.data[2, 1, 3] == 16182
    np.testing.assert_array_equal(np.argwhere(cube.meta["saturated"]), [[2, 1, 3]])
    np.testing.assert_array_equal(cube.mask, cube.meta["saturated"])

    # Only a wavelength range that includes the clipped pixel should mask this position.
    assert np.isnan(cube.to_map(cube.spectral_axis[[0, -1]]).data[1, 2])
    assert cube.to_map(cube.spectral_axis[2]).data[1, 2] == 8270.75


def test_time_from_extra_coordinates_after_slicing():
    # A mosaic has no time axis in its WCS. Use a row with four measured times.
    mosaic = read_mosaic(SI_IV_CUT)
    cube = mosaic[:, 1]
    times = cube.meta.pop("time").unmasked
    cube.extra_coords.add("time", 0, times, physical_types="time")
    assert_quantity_allclose((cube.time - times).to(u.s), 0 * u.s, atol=1 * u.ns)
    assert cube[1].time == times[1]


def test_mosaic_to_map_after_slicing():
    cube = read_mosaic(MG_II_CUT)
    wavelength, coord = cube.wcs.pixel_to_world(7, 5, 1)
    pixel = cube[1:2, 5:6, 7:8].to_map(wavelength)
    assert pixel.data.shape == (1, 1)
    mapped = pixel.wcs.pixel_to_world(0, 0)
    assert_quantity_allclose([mapped.Tx, mapped.Ty], [coord.Tx, coord.Ty])
    for cut in (cube[1], cube[:, 5], cube[..., 7]):
        with pytest.raises(ValueError, match="both spatial axes and the wavelength axis"):
            cut.to_map(wavelength)


def test_read_mosaic_wavelength_range():
    full = read_mosaic(MG_II_CUT)
    cube = read_mosaic(MG_II_CUT, wavelength_range=[2796.35, 2796.40] * u.AA)
    assert cube.data.shape == (3, 20, 2)
    np.testing.assert_array_equal(cube.data, full.data[..., 7:9])
    np.testing.assert_array_equal(cube.mask, full.mask[..., 7:9])
    assert_quantity_allclose(cube.axis_world_coords("em.wl")[0], full.axis_world_coords("em.wl")[0][7:9])
    assert cube.meta.data_shape.tolist() == [3, 20, 2]
    # Bounds typed from the grid are kept despite the rounding of the unit conversion.
    assert read_mosaic(MG_II_CUT, wavelength_range=[2796.317, 2796.387] * u.AA).data.shape == (3, 20, 3)
    with pytest.raises(ValueError, match="No wavelengths between"):
        read_mosaic(MG_II_CUT, wavelength_range=[2700, 2701] * u.AA)
    with pytest.raises(ValueError, match="two wavelengths"):
        read_mosaic(MG_II_CUT, wavelength_range=2796.35 * u.AA)
    np.testing.assert_array_equal(read_mosaic(MG_II_CUT, wavelength_range=[2796.40, 2796.35] * u.AA).data, cube.data)
    with pytest.raises(TypeError, match="wavelength_range"):
        read_mosaic(MG_II_CUT, wavelength_range=[2796.35, 2796.40])


def test_read_mosaic_rejects_other_files(sns_sji_2832_file, tmp_path):
    with pytest.raises(ValueError, match="is not an IRIS mosaic"):
        read_mosaic(sns_sji_2832_file)
    with pytest.raises(ValueError, match="full-disk mosaic"):
        read_observation(SI_IV_CUT)
    # Pooch prefixes the filename with a hash.
    cached = tmp_path / f"d41d8cd98f00b204e9800998ecf8427e-{Path(SI_IV_CUT).name}"
    shutil.copyfile(SI_IV_CUT, cached)
    with pytest.raises(ValueError, match="full-disk mosaic"):
        read_observation(cached)


def test_mosaic_to_map():
    cube = read_mosaic(MG_II_CUT)
    core = cube.to_map(2796.36 * u.AA)
    np.testing.assert_array_equal(core.data, cube.data[..., 7].T)
    assert_quantity_allclose(core.wavelength, 2796.352 * u.AA)
    assert core.observatory == "IRIS"
    assert core.exposure_time == 1.99956 * u.s
    assert core.date == Time("2015-02-22T20:47:42.140")
    assert_quantity_allclose(core.observer_coordinate.radius, get_earth("2015-02-22T20:47:42.140").radius)
    map_coord, cube_coord = core.wcs.pixel_to_world(1, 2), cube.wcs.pixel_to_world(0, 2, 1)[1]
    assert_quantity_allclose([map_coord.Tx, map_coord.Ty], [cube_coord.Tx, cube_coord.Ty])
    with pytest.raises(ValueError, match="outside the mosaic wavelengths"):
        cube.to_map(3000 * u.AA)

    # The band includes the fill pixel at (2, 19, 14) and an uncovered column.
    band = cube.to_map([2796.55, 2796.64] * u.AA)
    assert_quantity_allclose(band.wavelength, 2796.597 * u.AA)
    assert band.data[1, 1] == pytest.approx(cube.data[1, 1, 13:16].mean())
    assert band.data[19, 2] == pytest.approx(cube.data[2, 19, [13, 15]].mean())
    assert np.isnan(band.data[:, 0]).all()
    assert (cube / (2 * u.s)).to_map([2796.30, 2796.40] * u.AA).unit == u.DN / u.s
    np.testing.assert_array_equal(band.mask, np.isnan(band.data))
    with pytest.raises(ValueError, match="No wavelengths between"):
        cube.to_map([2700, 2701] * u.AA)
    with pytest.raises(TypeError, match="wavelength"):
        cube.to_map(2796.36)

    # Slicing keeps the cube type, the time tags and the map coordinates.
    sub = cube[1:, 1:]
    assert isinstance(sub, MosaicCube)
    assert sub.meta["time"].shape == (2, 19)
    sub_map = sub.to_map(2796.36 * u.AA)
    sub_coord, core_coord = sub_map.wcs.pixel_to_world(0, 0), core.wcs.pixel_to_world(1, 1)
    assert_quantity_allclose([sub_coord.Tx, sub_coord.Ty], [core_coord.Tx, core_coord.Ty])


@pytest.mark.parametrize(
    ("file", "detector", "spectral_summing", "cmap"),
    [(MG_II_CUT, "NUV", 2, "irissji2796"), (SI_IV_CUT, "FUV", 4, "irissji1400")],
)
def test_mosaic_detector(file, detector, spectral_summing, cmap):
    cube = read_mosaic(file)
    assert cube.meta.detector == detector
    assert cube.meta.spatial_summing_factor == 2
    assert cube.meta.spectral_summing_factor == spectral_summing
    assert cube.unit == DN_UNIT[detector]
    assert cube.to_map(cube.meta.rest_wavelength).plot_settings["cmap"] == cmap


def test_mosaic_keeps_observed_zeros():
    cube = read_mosaic(SI_IV_CUT)
    assert cube.time[1, 1].isot == "2015-02-23T13:51:58.960"
    assert cube.data[1, 1, 3] == 0
    assert not cube.mask[1, 1, 3]


def test_mosaic_rebin():
    cube = read_mosaic(MG_II_CUT)
    assert cube.rebin((1, 1, 2))[1, 0].time == cube.time[1, 0]
    spectrum = cube[1, 0]
    binned_spectrum = spectrum.rebin((2,))
    sky = cube.wcs.pixel_to_world(0, 0, 1)[1]
    for view in (spectrum, binned_spectrum):
        assert view.global_coords["helioprojective"].separation(sky) < 1e-6 * u.arcsec
    for view, bins in ((cube, (1, 2, 1)), (cube[1:, :, 0], (2, 1))):
        with pytest.raises(ValueError, match="exposures"):
            view.rebin(bins)


def test_mosaic_mg_features():
    cube = read_mosaic(MG_II_CUT)
    velocity = calculate_mg_features(cube, velocity_range=(-5, 5) * u.km / u.s, lines=("k",))["k3_velocity"]
    assert velocity.unit == u.km / u.s
    assert velocity.mask[0].all()  # No scan covers this column.
    assert np.isfinite(velocity.data[2, 19])
    assert velocity.time[2, 19] == cube.time[2, 19]


def test_mosaic_moments_give_the_rest_wavelength_used():
    cube = read_mosaic(MG_II_CUT)
    moments = calculate_moments(cube, rest_wavelength=2796.2 * u.AA, velocity_range=(-100, 100) * u.km / u.s)
    assert moments["velocity"].meta.rest_wavelength == 2796.2 * u.AA
    assert cube.meta.rest_wavelength == 2796.352 * u.AA


def test_calculate_intensity_sliced_mosaic():
    cube = read_mosaic(MG_II_CUT)[1:3]
    window = calculate_intensity(cube, cube.spectral_axis[[0, -1]])
    # The map averages all wavelengths, so it has no wavelength of its own.
    assert not window.global_coords
    assert not window[0].global_coords


def test_find_bright_spectral_events_mosaic():
    with pytest.raises(TypeError, match="exposure time"):
        find_bright_spectral_events(read_mosaic(MG_II_CUT))


def test_mosaic_plot_slider_label():
    animator = read_mosaic(MG_II_CUT).plot()
    assert animator.slider_labels == ["Solar X"]
    plt.close(animator.fig)


def test_mosaic_plot_writes_wavelengths_without_extra_decimals():
    ax = read_mosaic(MG_II_CUT)[1, 0].plot()
    ax.figure.canvas.draw()
    wavelength = 2796.352 * u.AA
    assert ax.coords[0].format_coord(wavelength.to(u.m)) == "2796.352"
    plt.close("all")
