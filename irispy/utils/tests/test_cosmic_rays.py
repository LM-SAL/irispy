import sys

import numpy as np
import pytest

import astropy.units as u

from irispy.io.spectrograph import read_raster
from irispy.tests.helpers import mark_saturated
from irispy.utils.constants import SATURATION_LIMIT
from irispy.utils.cosmic_rays import remove_cosmic_rays


def test_remove_cosmic_rays_rsliding(sns_sjicube_1330):
    pytest.importorskip("rsliding")
    cube = sns_sjicube_1330[0, :3, :3]
    data = np.array([[1.0, 2.0, 3.0], [4.0, 100.0, 6.0], [7.0, 8.0, 9.0]])
    mask = np.array([[False, False, False], [False, False, False], [True, False, False]])
    cube.data[...] = data
    cube.mask = mask.copy()

    options = {"kernel": 3, "threads": 1, "sigma": 2.5, "max_iters": 7}
    cleaned_cube = remove_cosmic_rays(cube, method_kwargs=options)
    assert "masked_array" not in options
    assert remove_cosmic_rays(cube, method_kwargs={"sigma": 100}).data[1, 1] == 100

    np.testing.assert_allclose(cleaned_cube.data[1, 1], 5.0, atol=2.0)
    np.testing.assert_array_equal(cleaned_cube.mask, mask)


def test_remove_cosmic_rays_keeps_a_brightening_of_one_step(raster_sg_files):
    pytest.importorskip("rsliding")
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    rows, wavelengths = np.mgrid[: cube.shape[2], : cube.shape[3]]
    cube.data[...] = 10
    cube.data[0, 1] += 1000 * np.exp(-((rows - 20) ** 2) - (wavelengths - 20) ** 2 / 20)
    cube.mask = np.zeros(cube.shape, bool)
    expected = cube.data.copy()
    cube.data[0, 1, 5, 5:7] = 500  # a cosmic ray
    for item in (..., (0, 1)):
        np.testing.assert_allclose(remove_cosmic_rays(cube[item]).data, expected[item], rtol=0.01)


@pytest.mark.parametrize("method", ["rsliding", "astroscrappy"])
@pytest.mark.parametrize("cut", [np.s_[:, :, 10], np.s_[..., 10], np.s_[0, :, 10, 10]])
def test_remove_cosmic_rays_needs_the_slit_and_wavelengths(raster_sg_files, cut, method):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"][cut]
    with pytest.raises(ValueError, match="slit and wavelength axes"):
        remove_cosmic_rays(cube, method=method)


def test_remove_cosmic_rays_keeps_scans_separate(raster_sg_files):
    pytest.importorskip("rsliding")
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    for view in (cube, cube[:, 3]):
        expected = np.stack([remove_cosmic_rays(scan).data for scan in view])
        np.testing.assert_array_equal(remove_cosmic_rays(view).data, expected)

        stacked = remove_cosmic_rays(view, method_kwargs={"kernel": 3})
        assert not np.array_equal(stacked.data, expected, equal_nan=True)


def test_remove_cosmic_rays_astroscrappy_cleans_each_image_alone(sns_sjicube_1330):
    pytest.importorskip("astroscrappy")
    options = {"readnoise": 4.0, "sigclip": 2.0, "niter": 3}
    cleaned = remove_cosmic_rays(sns_sjicube_1330, method="astroscrappy", method_kwargs=options)
    assert not np.array_equal(cleaned.data, sns_sjicube_1330.data, equal_nan=True)
    for image, expected in zip(sns_sjicube_1330, cleaned, strict=True):
        alone = remove_cosmic_rays(image, method="astroscrappy", method_kwargs=options)
        np.testing.assert_array_equal(alone.data, expected.data)


def test_remove_cosmic_rays_does_not_share_meta_coordinates_or_mask(sns_sjicube_1330):
    pytest.importorskip("rsliding")
    cube = sns_sjicube_1330
    mask = cube.mask.copy()
    cleaned = remove_cosmic_rays(cube)
    cleaned.meta["note"] = "changed"
    cleaned.extra_coords.add("sequence", 0, np.arange(len(cleaned.data)) * u.one)
    cleaned.mask[...] = ~cleaned.mask
    assert "note" not in cube.meta
    assert "sequence" not in tuple(cube.extra_coords.keys())
    np.testing.assert_array_equal(cube.mask, mask)


@pytest.mark.parametrize("method", ["rsliding", "astroscrappy"])
def test_remove_cosmic_rays_keeps_masked_and_nan_pixels(sns_sg_file, sns_sjicube_1330, method):
    pytest.importorskip(method)
    spectrogram = read_raster(sns_sg_file)["Si IV 1403"][0, :2]  # masked -200 fills
    for cube in (spectrogram, sns_sjicube_1330[0]):  # NaN outside the field of view
        kept = np.asarray(cube.mask) | ~np.isfinite(cube.data)
        assert kept.any()

        cleaned = remove_cosmic_rays(cube, method=method)

        np.testing.assert_array_equal(cleaned.data[kept], cube.data[kept])
        np.testing.assert_array_equal(cleaned.mask, cube.mask)
        assert cleaned.unit == cube.unit
        assert np.all(cleaned.time == cube.time)


def test_remove_cosmic_rays_rejects_unknown_method(sns_sjicube_1330):
    with pytest.raises(ValueError, match=r"Unsupported method 'median'.*\['astroscrappy', 'rsliding'\]"):
        remove_cosmic_rays(sns_sjicube_1330, method="median")


@pytest.mark.parametrize("method", ["rsliding", "astroscrappy"])
def test_remove_cosmic_rays_missing_optional_dependency(sns_sjicube_1330, monkeypatch, method):
    monkeypatch.setitem(sys.modules, method, None)
    with pytest.raises(ImportError, match=r"irispy-lmsal\[cosmic-rays\]"):
        remove_cosmic_rays(sns_sjicube_1330, method=method)


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("rsliding", {"kernel": 3, "threads": 1, "sigma": 2.5, "max_iters": 7}),
        ("astroscrappy", {"readnoise": 1.0, "sigclip": 2.0, "niter": 3}),
    ],
)
def test_remove_cosmic_rays_keeps_clipped_pixels(sns_sjicube_1330, method, kwargs):
    pytest.importorskip(method)
    cube = sns_sjicube_1330[0, :10, :10]
    data = np.full((10, 10), 10.0)
    data[5, 5] = 500.0
    data[2, 2] = np.inf
    data[7, 7] = SATURATION_LIMIT.value
    cube.data[...] = data
    cube.mask = np.zeros((10, 10), dtype=bool)
    mark_saturated(cube, data == SATURATION_LIMIT.value)  # as the readers mark clipped pixels
    cleaned = remove_cosmic_rays(cube, method=method, method_kwargs=kwargs)
    assert np.isposinf(cleaned.data[2, 2])
    assert cleaned.data[7, 7] == SATURATION_LIMIT.value
    np.testing.assert_allclose(cleaned.data[5, 5], 10.0, atol=2.0)
    assert np.isfinite(np.delete(cleaned.data, 22)).all()
