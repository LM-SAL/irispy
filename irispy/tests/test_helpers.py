import numpy as np

import astropy.units as u
from astropy.tests.helper import assert_quantity_allclose

from irispy.tests.helpers import make_test_spectrogram_cube


def test_analytic_spectrum_wavelength_grid():
    wavelengths = np.linspace(1402, 1403.5, 100) * u.AA
    cube = make_test_spectrogram_cube(np.ones((5, 7, len(wavelengths))), wavelengths)
    assert cube.wavelength_axis == 2
    assert_quantity_allclose(cube.spectral_axis, wavelengths)
