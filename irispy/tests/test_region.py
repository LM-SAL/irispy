import numpy as np
import pytest

from irispy.data.test import get_test_filepath
from irispy.io import read_raster
from irispy.region import mask_outside_region


def test_mask_outside_region_nan_corner():
    files = [
        get_test_filepath(f"data_gap/iris_l2_20140329_140938_3860258481_raster_t000_r000{n}_test.fits")
        for n in (66, 67)
    ]
    cube = read_raster(files, spectral_windows="C II 1336")["C II 1336"]
    missing, valid = cube.wcs.pixel_to_world(0, 23, 2, [0, 1])[1]
    for first, last in ((missing, valid), (valid, missing)):
        with pytest.raises(ValueError, match="finite sky coordinates"):
            mask_outside_region(cube, first, last)


def test_mask_outside_region_inputs(raster_sg_files):
    raster = read_raster(raster_sg_files, spectral_windows="Si IV 1403")
    cube = raster["Si IV 1403"]
    sky = cube.wcs.pixel_to_world(0, [23, 25], 3, 1)[1]
    with pytest.raises(TypeError, match="Select a spectral window"):
        mask_outside_region(raster, sky[0], sky[1])
    sky[1] = np.ma.masked
    with pytest.raises(ValueError, match="masked"):
        mask_outside_region(cube, sky[0], sky[1])
    interval = cube.time[1, 2:4].copy()
    interval[0] = np.ma.masked
    with pytest.raises(ValueError, match="masked"):
        mask_outside_region(cube, sky[0], sky[0], time_range=interval)


def test_mask_outside_region_with_shared_wavelength_mask(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    cube = cube[..., 4:25]  # Exclude the masked edges of the window.
    cube.mask = cube.mask.any(axis=-1, keepdims=True)
    cube.mask[1, 3, 24] = True
    lower, upper = cube.wcs.pixel_to_world(0, [23, 24], 3, 1)[1]
    region = mask_outside_region(cube, lower, upper)
    assert region.mask.shape == cube.shape
    np.testing.assert_array_equal(region.data[~region.mask], cube.data[1, 3, 23])


def test_mask_outside_region_keeps_only_selected_clips(clipped_raster):
    cube = clipped_raster["Si IV 1403"][0]
    clipped, clear = cube.wcs.pixel_to_world(0, [2, 3], 1)[1]
    inside = mask_outside_region(cube, clipped, clipped)
    outside = mask_outside_region(cube, clear, clear)
    np.testing.assert_array_equal(np.argwhere(inside.meta["saturated"]), [[1, 2, 171], [1, 2, 172]])
    assert not outside.meta["saturated"].any()
    np.testing.assert_array_equal(cube.meta["saturated"], inside.meta["saturated"])


def test_mask_outside_region(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403", uncertainty=True)["Si IV 1403"]
    lower = cube.wcs.pixel_to_world(0, 23, 2.45, 1)[1]
    upper = cube.wcs.pixel_to_world(0, 26, 3.55, 1)[1]
    time_range = cube.time[1, [2, 4]]
    cube.mask[1, 3, 24, 6] = True
    before = cube.mask.copy()
    result = mask_outside_region(cube, lower, upper, time_range=time_range)
    expected = np.ones(cube.shape, dtype=bool)
    expected[1, 3, 23:27] = before[1, 3, 23:27]
    np.testing.assert_array_equal(result.mask, expected)
    # The times of a V34 raster decrease along the steps, so the range can be reversed
    row = mask_outside_region(cube[:, :, 24], lower, upper, time_range=time_range.isot[::-1])
    np.testing.assert_array_equal(row.mask, expected[:, :, 24])
    np.testing.assert_array_equal(cube.mask, before)
    np.testing.assert_array_equal(result.uncertainty.array, cube.uncertainty.array)
    assert (result.time == cube.time).all()
    cutout = cube.crop([None, lower, time_range[0]], [None, upper, time_range[1]], keepdims=True)
    masked = mask_outside_region(cutout, lower, upper)
    np.testing.assert_array_equal(masked.mask, expected[1:2, 2:5, 23:27])
    wave = cube.spectral_axis
    window = cube.crop([wave[3], lower, None], [wave[5], upper, None], keepdims=True)
    np.testing.assert_array_equal(window.data, cube.data[:, 3:4, 23:27, 3:6])
    exposure = cube[1, 3]
    np.testing.assert_array_equal(mask_outside_region(exposure, lower, upper).mask, expected[1, 3])
    np.testing.assert_array_equal(mask_outside_region(exposure[24], lower, upper).mask, expected[1, 3, 24])
    np.testing.assert_array_equal(exposure.crop([None, lower], [None, upper]).data, exposure.data[23:27])
    gap = cube.wcs.pixel_to_world(0, 26, 2.55, 1)[1]
    with pytest.raises(ValueError, match="No exposure"):
        mask_outside_region(cube[1], lower, gap)


def test_mask_outside_region_binning(raster_sg_files):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    sub = cube[1:, 3, 20:32, 1:]
    lower = cube.wcs.pixel_to_world(0, 23, 3, 1)[1]
    upper = cube.wcs.pixel_to_world(0, 26, 3, 1)[1]
    binned = sub.rebin((1, 1, 2))[:, 2:10]
    masked = mask_outside_region(binned, lower, upper, time_range=[sub.time[0]] * 2)
    assert masked.mask[1].all()
    np.testing.assert_array_equal(np.flatnonzero(~masked.mask[0].all(axis=-1)), [1, 2, 3, 4])
    with pytest.raises(ValueError, match="before rebinning"):
        mask_outside_region(sub.rebin((1, 2, 1)), lower, upper)
