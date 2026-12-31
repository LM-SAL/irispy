import numpy as np

import astropy.units as u

from irispy._pixels import _saturated_pixels
from irispy.tests.helpers import make_test_spectrogram_cube


def test_saturated_pixels():
    cube = make_test_spectrogram_cube(np.ones((1, 1, 4)), np.arange(4) * u.nm, mask=np.array([0, 2, 0, 2]))
    assert not _saturated_pixels(cube).any()
    cube.meta["saturated"] = np.array([[[False, False, True, True]]])
    np.testing.assert_array_equal(_saturated_pixels(cube), [[[False, False, False, True]]])
