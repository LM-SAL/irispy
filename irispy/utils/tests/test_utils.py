import numpy as np
import numpy.testing as np_test
import pytest

import astropy.units as u

from irispy import utils
from irispy.tests.helpers import make_test_spectrogram_cube
from irispy.utils.constants import DN_UNIT, READOUT_NOISE
from irispy.utils.utils import _saturated_pixels


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_calculate_uncertainty_keeps_the_data_dtype(dtype):
    # Level 2 data are float32; the readout noise scalar used to promote the uncertainty to float64
    data = np.array([0.0, 50.0, 3000.0], dtype=dtype)
    uncertainty = utils.calculate_uncertainty(data, READOUT_NOISE["SJI_1400"], DN_UNIT["SJI_1400"])
    assert uncertainty.dtype == dtype
    expected = utils.calculate_uncertainty(data.astype(np.float64), READOUT_NOISE["SJI_1400"], DN_UNIT["SJI_1400"])
    np_test.assert_allclose(uncertainty, expected, rtol=1e-6)


def test_calculate_uncertainty_of_negative_data():
    data = np.array([-200.0, -3.0, 0.0, 50.0, np.nan])
    uncertainty = utils.calculate_uncertainty(data, READOUT_NOISE["FUV"], DN_UNIT["FUV"])
    readout = READOUT_NOISE["FUV"].to(DN_UNIT["FUV"]).value
    np_test.assert_allclose(uncertainty[:3], readout)
    assert uncertainty[3] > readout
    assert np.isnan(uncertainty[4])


def test_saturated_pixels_are_masked_and_marked():
    cube = make_test_spectrogram_cube(np.ones((1, 1, 4)), np.arange(4) * u.nm, mask=np.array([0, 2, 0, 2]))
    assert not _saturated_pixels(cube).any()
    cube.meta["saturated"] = np.array([[[False, False, True, True]]])
    np.testing.assert_array_equal(_saturated_pixels(cube), [[[False, False, False, True]]])
