import numpy as np

from irispy._pixels import _saturated_pixels


def test_saturated_pixels(clipped_raster):
    cube = clipped_raster["Si IV 1403"][0, 1, 2, 169:173]
    # Exclude one valid pixel and unmask one of the two clipped pixels.
    cube.mask = np.array([0, 2, 0, 2])
    np.testing.assert_array_equal(_saturated_pixels(cube), [False, False, False, True])
    del cube.meta["saturated"]
    assert not _saturated_pixels(cube).any()
