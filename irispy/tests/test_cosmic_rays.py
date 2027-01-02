import sys

import numpy as np
import pytest

import astropy.units as u

from irispy.constants import SATURATION_LIMIT
from irispy.cosmic_rays import remove_cosmic_rays
from irispy.dust import calculate_dust_mask
from irispy.io import read_sji
from irispy.io.spectrograph import read_raster


def test_remove_cosmic_rays_bright_step(raster_sg_file):
    pytest.importorskip("rsliding")
    cube = read_raster(raster_sg_file, spectral_windows="Si IV 1403")["Si IV 1403"]
    cleaned = remove_cosmic_rays(cube)
    # Including adjacent steps suppresses the measured brightening at step 4.
    stacked = remove_cosmic_rays(cube, method_kwargs={"kernel": (1, 3, 3, 3)})
    assert cleaned.data[0, 4, 53, 14] == cube.data[0, 4, 53, 14]
    assert stacked.data[0, 4, 53, 14] < cleaned.data[0, 4, 53, 14]
    # The cosmic ray at step 5 comes down to the level of the pixels around it.
    assert cleaned.data[0, 5, 50, 16] < np.median(cube.data[0, 5, 48:53, 14:19]) < cube.data[0, 5, 50, 16] / 100
    # One step alone gives the same result, as the default compares pixels within a step only.
    np.testing.assert_array_equal(remove_cosmic_rays(cube[0, 5]).data, cleaned.data[0, 5])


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


@pytest.mark.parametrize("single_frame", [False, True])
def test_astroscrappy_temporary_mask(clipped_sji_file, single_frame):
    pytest.importorskip("astroscrappy")
    cube = read_sji(clipped_sji_file)
    dust = calculate_dust_mask(cube)
    if single_frame:
        dust = dust[2]
    options = {"inmask": dust, "sigclip": 2}
    cleaned = remove_cosmic_rays(cube, method="astroscrappy", method_kwargs=options)
    assert options["inmask"] is dust
    np.testing.assert_array_equal(cleaned.mask, cube.mask)
    excluded = cube.mask | dust
    np.testing.assert_array_equal(cleaned.data[excluded], cube.data[excluded])
    cube.mask = excluded
    expected = remove_cosmic_rays(cube, method="astroscrappy", method_kwargs={"sigclip": 2})
    np.testing.assert_array_equal(cleaned.data, expected.data)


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
def test_remove_cosmic_rays_options_and_saturated_pixels(bursts_sjicube_1400, method, kwargs, threshold):
    pytest.importorskip(method)
    image = bursts_sjicube_1400[1, 145:185, 125:165]
    options = kwargs.copy()
    cleaned = remove_cosmic_rays(image, method=method, method_kwargs=options)
    assert options == kwargs
    assert image.meta["saturated"].sum() == 2
    np.testing.assert_array_equal(cleaned.data[17:19, 20], SATURATION_LIMIT.value)
    np.testing.assert_array_equal(cleaned.data[image.mask], image.data[image.mask])
    assert np.any(cleaned.data < image.data)
    options[threshold] = 1000
    # Also in DN/s, which is float64: astroscrappy works in float32, and that must not round the other pixels.
    for cube in (image, image.apply_exposure_time_correction()):
        kept = remove_cosmic_rays(cube, method=method, method_kwargs=options)
        np.testing.assert_array_equal(kept.data, cube.data)
