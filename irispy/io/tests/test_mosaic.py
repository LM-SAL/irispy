import matplotlib.pyplot as plt
import numpy as np
import pytest

import astropy.units as u
from astropy.io import fits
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

# The primary header of IRISMosaic_20150222_MgIIk.fits.gz, with the axes shrunk to 5 x 4 x 3.
HEADER = {
    "DATE": "2025-08-24",
    "DATE_OBS": "2015-02-22T20:47:42.140",
    "DATE_END": "2015-02-23T14:11:37.220",
    "CDELT1": 1.99523,
    "CDELT2": 0.332719,
    "CDELT3": 0.035,
    "CRPIX1": 2,
    "CRPIX2": 3,
    "CRPIX3": 3,
    "CRVAL1": -0.389693,
    "CRVAL2": -0.236448,
    "CRVAL3": 2796.352,
    "CTYPE1": "Solar X",
    "CTYPE2": "Solar Y",
    "CTYPE3": "Wavelength",
    "CUNIT1": "arcsec",
    "CUNIT2": "arcsec",
    "CUNIT3": "Angstrom",
    "OBSID": "3801604195",
    "SUMSPAT": 2,
    "EXPTIME": 1.99956,
    "SUMSPTRN": 2,
    "SUMSPTRF": 4,
    "LAMREF": 2796.352,
}
FUV_KEYWORDS = {"CRVAL3": 1402.77, "CDELT3": 0.025, "LAMREF": 1402.77}


def _write_mosaic(filename, **keywords):
    """
    Write a mosaic laid out like the archive files: int16 data scaled like SJI files,
    then the integrated spectrum, the time tags and the Level 2 slit rows.
    """
    data = np.arange(60, dtype=np.float32).reshape(5, 4, 3) + 0.25
    data[:, 0, 0] = 0  # no raster covered this position
    data[1, 2, 1] = -199  # Level 2 fill value
    data[:, 3, 2] = 0  # covered, with zero DN
    data[4, 1, 2] = 16182  # clipped at the Level 2 ceiling
    primary = fits.PrimaryHDU(data, fits.Header({**HEADER, **keywords}))
    primary.scale("int16", bscale=0.25, bzero=7992)
    time_offsets = np.arange(12, dtype=np.float32).reshape(4, 3) * 100
    time_offsets[0, 0] = np.nan
    slit_rows = np.arange(12, dtype=np.int16).reshape(4, 3)
    slit_rows[0, 0] = -1
    fits.HDUList(
        [
            primary,
            fits.ImageHDU(data.mean(axis=(1, 2)), fits.Header({"REF_PROF": 0})),
            fits.ImageHDU(time_offsets, fits.Header({"T_MASK": 0})),
            fits.ImageHDU(slit_rows, fits.Header({"Y_MASK": 0})),
        ]
    ).writeto(filename)
    return filename


@pytest.fixture
def mosaic_file(tmp_path):
    return _write_mosaic(tmp_path / "IRISMosaic_20150222_MgIIk.fits.gz")


def test_fits_info_mosaic(capsys):
    fits_info(get_test_filepath("mosaic/IRISMosaic_20150222_MgIIk_test.fits"))
    out = capsys.readouterr().out
    assert "Observation: Full-disk mosaic\n" in out
    assert out.splitlines()[5].endswith(" Mosaic")
    assert out.splitlines()[-1].endswith(" Y coordinate in the Level 2 frame")


def test_read_mosaic(mosaic_file):
    cube = read_mosaic(mosaic_file)
    assert isinstance(cube, MosaicCube)
    assert str(cube)
    # Solar X, solar Y and wavelength, as in Level 2 rasters
    assert cube.data.shape == (3, 4, 5)
    assert cube.spectral_axis.shape == (5,)
    assert cube.data.dtype == np.float32
    assert cube.data[1, 1, 2] == 28.25
    with pytest.raises(ValueError, match="no exposure time"):
        cube.exposure_time  # NOQA: B018
    # The uncovered position, the fill value and the clipped pixel are masked, the covered zeros are not.
    assert cube.mask.sum() == 7
    assert cube.mask[0, 0].all()
    assert cube.time.mask.sum() == 1
    assert cube.mask[1, 2, 1]
    np.testing.assert_array_equal(cube.data[2, 3], 0)
    # The clipped pixel keeps its value, as in Level 2 cubes, and is marked saturated; the others are NaN
    saturated = np.zeros(cube.shape, dtype=bool)
    saturated[2, 1, 4] = True
    np.testing.assert_array_equal(cube.meta["saturated"], saturated)
    assert cube.data[2, 1, 4] == 16182
    assert cube.mask[2, 1, 4]
    assert np.isnan(cube.data[cube.mask & ~saturated]).all()


def test_read_mosaic_archive_cut():
    # A cut of the archive file, see data/test/mosaic/overview.txt
    cube = read_mosaic(get_test_filepath("mosaic/IRISMosaic_20150222_MgIIk_test.fits"))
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


def test_mosaic_to_map_after_slicing():
    cube = read_mosaic(get_test_filepath("mosaic/IRISMosaic_20150222_MgIIk_test.fits"))
    wavelength, coord = cube.wcs.pixel_to_world(7, 5, 1)
    pixel = cube[1:2, 5:6, 7:8].to_map(wavelength)
    assert pixel.data.shape == (1, 1)
    mapped = pixel.wcs.pixel_to_world(0, 0)
    assert_quantity_allclose([mapped.Tx, mapped.Ty], [coord.Tx, coord.Ty])
    for cut in (cube[1], cube[:, 5], cube[..., 7]):
        with pytest.raises(ValueError, match="both spatial axes and the wavelength axis"):
            cut.to_map(wavelength)


def test_read_mosaic_wavelength_range(mosaic_file):
    full = read_mosaic(mosaic_file)
    cube = read_mosaic(mosaic_file, wavelength_range=[2796.35, 2796.40] * u.AA)
    assert cube.data.shape == (3, 4, 2)
    np.testing.assert_array_equal(cube.data, full.data[..., 2:4])
    np.testing.assert_array_equal(cube.mask, full.mask[..., 2:4])
    assert_quantity_allclose(cube.axis_world_coords("em.wl")[0], full.axis_world_coords("em.wl")[0][2:4])
    assert cube.meta.data_shape.tolist() == [3, 4, 2]
    # The range includes both of its limits, although the unit conversion rounds them.
    assert read_mosaic(mosaic_file, wavelength_range=[2796.317, 2796.387] * u.AA).data.shape == (3, 4, 3)
    with pytest.raises(ValueError, match="No wavelengths between"):
        read_mosaic(mosaic_file, wavelength_range=[2700, 2701] * u.AA)
    with pytest.raises(ValueError, match="two wavelengths"):
        read_mosaic(mosaic_file, wavelength_range=2796.35 * u.AA)
    np.testing.assert_array_equal(read_mosaic(mosaic_file, wavelength_range=[2796.40, 2796.35] * u.AA).data, cube.data)
    with pytest.raises(TypeError, match="wavelength_range"):
        read_mosaic(mosaic_file, wavelength_range=[2796.35, 2796.40])


def test_read_mosaic_other_files(sns_sji_2832_file, mosaic_file):
    with pytest.raises(ValueError, match="is not an IRIS mosaic"):
        read_mosaic(sns_sji_2832_file)
    with pytest.raises(ValueError, match="full-disk mosaic"):
        read_observation(mosaic_file)
    # pooch puts a hash before the file name in its cache.
    cached = mosaic_file.rename(mosaic_file.with_name(f"d41d8cd98f00b204e9800998ecf8427e-{mosaic_file.name}"))
    with pytest.raises(ValueError, match="full-disk mosaic"):
        read_observation(cached)


def test_mosaic_to_map(mosaic_file):
    cube = read_mosaic(mosaic_file)
    core = cube.to_map(2796.36 * u.AA)
    np.testing.assert_array_equal(core.data, cube.data[..., 2].T)
    assert_quantity_allclose(core.wavelength, 2796.352 * u.AA)
    assert core.observatory == "IRIS"
    assert core.exposure_time == 1.99956 * u.s
    assert core.date == Time("2015-02-22T20:47:42.140")
    assert_quantity_allclose(core.observer_coordinate.radius, get_earth("2015-02-22T20:47:42.140").radius)
    map_coord, cube_coord = core.wcs.pixel_to_world(1, 2), cube.wcs.pixel_to_world(0, 2, 1)[1]
    assert_quantity_allclose([map_coord.Tx, map_coord.Ty], [cube_coord.Tx, cube_coord.Ty])
    with pytest.raises(ValueError, match="outside the mosaic wavelengths"):
        cube.to_map(3000 * u.AA)

    # The mean leaves out masked values; the uncovered position stays NaN.
    band = cube.to_map([2796.30, 2796.40] * u.AA)
    assert_quantity_allclose(band.wavelength, 2796.352 * u.AA)
    assert band.data[1, 1] == pytest.approx(cube.data[1, 1, 1:4].mean())
    assert band.data[2, 1] == pytest.approx(cube.data[1, 2, 2:4].mean())
    assert np.isnan(band.data[0, 0])
    assert (cube / (2 * u.s)).to_map([2796.30, 2796.40] * u.AA).unit == u.DN / u.s
    np.testing.assert_array_equal(band.mask, np.isnan(band.data))
    # A position with a saturated pixel is NaN, as in calculate_intensity.
    assert np.isnan(cube.to_map([2796.38, 2796.43] * u.AA).data[1, 2])
    with pytest.raises(ValueError, match="No wavelengths between"):
        cube.to_map([2700, 2701] * u.AA)
    with pytest.raises(TypeError, match="wavelength"):
        cube.to_map(2796.36)


@pytest.mark.parametrize(
    ("keywords", "detector", "spectral_summing", "cmap"),
    [({}, "NUV", 2, "irissji2796"), (FUV_KEYWORDS, "FUV", 4, "irissji1400")],
)
def test_mosaic_detector(tmp_path, keywords, detector, spectral_summing, cmap):
    cube = read_mosaic(_write_mosaic(tmp_path / "mosaic.fits.gz", **keywords))
    assert cube.meta.detector == detector
    assert cube.meta.spatial_summing_factor == 2
    assert cube.meta.spectral_summing_factor == spectral_summing
    assert cube.unit == DN_UNIT[detector]
    assert cube.to_map(cube.meta.rest_wavelength).plot_settings["cmap"] == cmap


def test_mosaic_rebin():
    cube = read_mosaic(get_test_filepath("mosaic/IRISMosaic_20150222_MgIIk_test.fits"))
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
    cube = read_mosaic(get_test_filepath("mosaic/IRISMosaic_20150222_MgIIk_test.fits"))
    velocity = calculate_mg_features(cube, velocity_range=(-5, 5) * u.km / u.s, lines=("k",))["k3_velocity"]
    assert velocity.unit == u.km / u.s
    assert velocity.mask[0].all()  # No scan covers this column.
    assert np.isfinite(velocity.data[2, 19])
    assert velocity.time[2, 19] == cube.time[2, 19]


def test_mosaic_moments_give_the_rest_wavelength_used(mosaic_file):
    cube = read_mosaic(mosaic_file)
    moments = calculate_moments(cube, rest_wavelength=2796.2 * u.AA, velocity_range=(-100, 100) * u.km / u.s)
    assert moments["velocity"].meta.rest_wavelength == 2796.2 * u.AA
    assert cube.meta.rest_wavelength == 2796.352 * u.AA


def test_calculate_intensity_sliced_mosaic(mosaic_file):
    cube = read_mosaic(mosaic_file)[1:3]
    window = calculate_intensity(cube, cube.spectral_axis[[0, -1]])
    # The map averages all wavelengths, so it has no wavelength of its own.
    assert not window.global_coords
    assert not window[0].global_coords


def test_find_bright_spectral_events_mosaic(mosaic_file):
    with pytest.raises(TypeError, match="exposure time"):
        find_bright_spectral_events(read_mosaic(mosaic_file))


def test_mosaic_plot_slider_label(mosaic_file):
    animator = read_mosaic(mosaic_file).plot()
    assert animator.slider_labels == ["Solar X"]
    plt.close(animator.fig)


def test_mosaic_plot_writes_wavelengths_without_extra_decimals(mosaic_file):
    ax = read_mosaic(mosaic_file)[0, 0].plot()
    ax.figure.canvas.draw()
    wavelength = 2796.352 * u.AA
    assert ax.coords[0].format_coord(wavelength.to(u.m)) == "2796.352"
    plt.close("all")
