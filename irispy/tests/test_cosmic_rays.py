import sys

import numpy as np
import pytest

import astropy.units as u

from irispy.constants import SATURATION_LIMIT
from irispy.cosmic_rays import remove_cosmic_rays
from irispy.io.spectrograph import read_raster
from irispy.tests.helpers import mark_saturated


def test_remove_cosmic_rays_bright_step(raster_sg_files):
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
def test_remove_cosmic_rays_missing_axis(raster_sg_files, cut, method):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"][cut]
    with pytest.raises(ValueError, match="slit and wavelength axes"):
        remove_cosmic_rays(cube, method=method)


def test_remove_cosmic_rays_several_scans(raster_sg_files):
    pytest.importorskip("rsliding")
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    for view in (cube, cube[:, 3]):
        expected = np.stack([remove_cosmic_rays(scan).data for scan in view])
        np.testing.assert_array_equal(remove_cosmic_rays(view).data, expected)

        stacked = remove_cosmic_rays(view, method_kwargs={"kernel": 3})
        assert not np.array_equal(stacked.data, expected, equal_nan=True)


def test_remove_cosmic_rays_astroscrappy(sns_sjicube_1330):
    pytest.importorskip("astroscrappy")
    options = {"readnoise": 4.0, "sigclip": 2.0, "niter": 3}
    cleaned = remove_cosmic_rays(sns_sjicube_1330, method="astroscrappy", method_kwargs=options)
    assert not np.array_equal(cleaned.data, sns_sjicube_1330.data, equal_nan=True)
    for image, expected in zip(sns_sjicube_1330, cleaned, strict=True):
        alone = remove_cosmic_rays(image, method="astroscrappy", method_kwargs=options)
        np.testing.assert_array_equal(alone.data, expected.data)


def test_remove_cosmic_rays_independent_copy(sns_sjicube_1330):
    pytest.importorskip("rsliding")
    cube = sns_sjicube_1330
    mask = cube.mask.copy()
    cleaned = remove_cosmic_rays(cube)
    # The default compares each pixel with its neighbors in the same, the previous and the next image
    np.testing.assert_array_equal(cleaned.data, remove_cosmic_rays(cube, method_kwargs={"kernel": 3}).data)
    cleaned.meta["note"] = "changed"
    cleaned.extra_coords.add("sequence", 0, np.arange(len(cleaned.data)) * u.one)
    cleaned.mask[...] = ~cleaned.mask
    assert "note" not in cube.meta
    assert "sequence" not in tuple(cube.extra_coords.keys())
    np.testing.assert_array_equal(cube.mask, mask)


@pytest.mark.parametrize("method", ["rsliding", "astroscrappy"])
def test_remove_cosmic_rays_masked_and_nan_pixels(sns_sg_file, sns_sjicube_1330, method):
    pytest.importorskip(method)
    spectrogram = read_raster(sns_sg_file)["Si IV 1403"][0, :2]  # missing pixels
    for cube in (spectrogram, sns_sjicube_1330[0]):  # NaN outside the field of view
        kept = np.asarray(cube.mask) | ~np.isfinite(cube.data)
        assert kept.any()

        cleaned = remove_cosmic_rays(cube, method=method)

        np.testing.assert_array_equal(cleaned.data[kept], cube.data[kept])
        np.testing.assert_array_equal(cleaned.mask, cube.mask)
        assert cleaned.unit == cube.unit
        assert np.all(cleaned.time == cube.time)


def test_remove_cosmic_rays_unknown_method(sns_sjicube_1330):
    with pytest.raises(ValueError, match=r"Unsupported method 'median'.*\['astroscrappy', 'rsliding'\]"):
        remove_cosmic_rays(sns_sjicube_1330, method="median")


@pytest.mark.parametrize("method", ["rsliding", "astroscrappy"])
def test_remove_cosmic_rays_missing_optional_dependency(sns_sjicube_1330, monkeypatch, method):
    monkeypatch.setitem(sys.modules, method, None)
    with pytest.raises(ImportError, match=r"irispy-lmsal\[cosmic-rays\]"):
        remove_cosmic_rays(sns_sjicube_1330, method=method)


@pytest.mark.parametrize(
    ("method", "kwargs", "threshold"),
    [
        ("rsliding", {"kernel": 3, "threads": 1, "sigma": 2.5, "max_iters": 7}, "sigma"),
        ("astroscrappy", {"readnoise": 1.0, "sigclip": 2.0, "niter": 3}, "sigclip"),
    ],
)
def test_remove_cosmic_rays_options_and_saturated_pixels(sns_sjicube_1330, method, kwargs, threshold):
    pytest.importorskip(method)
    cube = sns_sjicube_1330[0, :10, :10]
    data = np.full((10, 10), 10.0)
    data[5, 5] = 500.0
    data[2, 2] = np.inf
    data[7, 7] = SATURATION_LIMIT.value
    cube.data[...] = data
    cube.mask = np.zeros((10, 10), dtype=bool)
    mark_saturated(cube, data == SATURATION_LIMIT.value)  # as the readers mark clipped pixels
    cube.mask[3, 3] = True
    options = kwargs.copy()
    cleaned = remove_cosmic_rays(cube, method=method, method_kwargs=options)
    assert options == kwargs
    assert np.isposinf(cleaned.data[2, 2])
    assert cleaned.mask[3, 3]
    assert cleaned.data[7, 7] == SATURATION_LIMIT.value
    np.testing.assert_allclose(cleaned.data[5, 5], 10.0, atol=2.0)
    assert np.isfinite(np.delete(cleaned.data, 22)).all()
    # With a high threshold, the cosmic ray stays.
    options[threshold] = 1000
    assert remove_cosmic_rays(cube, method=method, method_kwargs=options).data[5, 5] == 500
