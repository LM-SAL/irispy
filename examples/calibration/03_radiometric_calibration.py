"""
=============================
Apply Radiometric Calibration
=============================

We convert IRIS Level 2 spectra from data numbers (DN) to spectral radiance
in :math:`erg s^{-1} sr^{-1} cm^{-2} Å^{-1}`.

The output is radiance per Å, the same unit as in SolarSoft's
`iris_calib_spectrum.pro <https://hesperia.gsfc.nasa.gov/ssw/iris/idl/lmsal/iris2/iris_calib_spectrum.pro>`__.
The NRL routine `IRIS_CALIB <https://hesperia.gsfc.nasa.gov/ssw/iris/idl/nrl/iris_calib.pro>`__
takes the DN summed over a line and gives its intensity in :math:`erg s^{-1} sr^{-1} cm^{-2}`. To compare
with it, sum the calibrated spectrum over the line and multiply by ``abs(cube.spectral_dispersion)``.
`ITN26 <https://iris.lmsal.com/itn26/calibration.html>`__ describes the calibration process.
"""

import matplotlib.pyplot as plt
import numpy as np

import astropy.units as u

from irispy.data import sample
from irispy.io import read_raster
from irispy.utils.spectrograph import radiometric_calibration

###############################################################################
# We start with the raster sample file, which ``irispy.data.sample`` downloads on first use.
# To use your own data, pass the path of a Level 2 raster tarball from the
# `IRIS data archive <https://www.lmsal.com/hek/hcr>`__ to ``read_raster`` instead.

raster_filename = sample.RASTER_TAR

raster = read_raster(raster_filename, spectral_windows=["Mg II k 2796", "Si IV 1394"])

###############################################################################
# We select the Mg II k 2796 (NUV) and Si IV 1394 (FUV) spectral windows.
# To limit memory use, we keep only the first slit position of the first scan.
# Both plots show the spectrum at pixel 100 along the slit.
mg_ii_k_2796 = raster["Mg II k 2796"][0][0]
si_iv_1394 = raster["Si IV 1394"][0][0]

del raster

###############################################################################
# The spectral radiance :math:`I_\lambda` at each wavelength is
#
# .. math::
#
#    I_\lambda = \mathrm{DN} \frac{E_\lambda \cdot \mathrm{DN2PHOT\_SG}}{A_\mathrm{eff} \cdot \mathrm{Pix}_{xy} \cdot \mathrm{Pix}_{\lambda} \cdot t_\mathrm{exp} \cdot W_\mathrm{slit}},
#
# where :math:`E_\lambda \equiv h \cdot c / \lambda` is the photon energy (in erg),
# :math:`DN2PHOT\_SG` is the number of photons per DN,
# :math:`A_\mathrm{eff}` is the effective area (in :math:`cm^{2}`),
# :math:`Pix_{xy}` is the size of the spatial pixels in radians (for example, multiply the spatial binning factor by :math:`\pi/(180\cdot3600\cdot6)`),
# :math:`Pix_{\lambda}` is the size of the spectral pixels in :math:`Å`,
# :math:`t_\mathrm{exp}` is the exposure time in seconds and
# :math:`W_\mathrm{slit}` is the slit width in radians (:math:`W_\mathrm{slit} \equiv \pi/(180\cdot3600\cdot3)`).
#
# `irispy.utils.spectrograph.radiometric_calibration` does this calculation and takes care of the units.

calibrated_mg_ii_k_2796 = radiometric_calibration(mg_ii_k_2796)
calibrated_si_iv_1394 = radiometric_calibration(si_iv_1394)

###############################################################################
# We plot the spectra before and after the calibration at a single spatial pixel.
# We use the mask of the cube to leave out bad pixels.


def plot_before_after(cube, calibrated_cube, title, spectral_slice=slice(None)):
    fig, ax = plt.subplots()
    color = "tab:red"
    ax.set_xlabel("Wavelength (Å)")
    ax.set_ylabel("Intensity (DN)", color=color)
    ax.plot(
        cube.spectral_axis[spectral_slice],
        np.ma.masked_where(cube.mask, cube.data)[100, spectral_slice],
        color=color,
        linestyle="dashed",
    )
    ax.tick_params(axis="y", labelcolor=color)
    ax2 = ax.twinx()
    color = "tab:blue"
    ax2.plot(
        calibrated_cube.spectral_axis[spectral_slice],
        np.ma.masked_where(calibrated_cube.mask, calibrated_cube.data)[100, spectral_slice],
        color=color,
    )
    ax2.set_ylabel("Calibrated Intensity (erg s$^{-1}$ cm$^{-2}$ sr$^{-1}$ Å$^{-1}$)", color=color)
    ax2.tick_params(axis="y", labelcolor=color)
    ax.set_title(title)
    fig.tight_layout()
    return fig


plot_before_after(mg_ii_k_2796, calibrated_mg_ii_k_2796, "Mg II k 2796 Spectrum", spectral_slice=slice(10, -20))

###############################################################################
# We plot the same spatial pixel for the Si IV 1394 (FUV) window.
#
# The response file defines the effective area only over the nominal FUV range
# (~1389-1408 Å), and this window starts at shorter wavelengths. The calibrated (blue)
# curve therefore stops at ~1389 Å, while the DN (red) curve continues to the edge of the window.

plot_before_after(si_iv_1394, calibrated_si_iv_1394, "Si IV 1394 Spectrum")

###############################################################################
# `~irispy.utils.spectrograph.radiometric_calibration` returns radiance per unit wavelength.
# `ndcube.NDCube.to` converts the data and uncertainty to other units. Conversions to photons
# or to radiance per unit frequency depend on wavelength, so they also need
# `astropy.units.spectral_density` with the wavelengths of the cube.

wavelength = calibrated_mg_ii_k_2796.axis_world_coords("em.wl")[0]
per_hz = calibrated_mg_ii_k_2796.to(u.erg / u.cm**2 / u.s / u.sr / u.Hz, equivalencies=u.spectral_density(wavelength))
print(per_hz.unit)

plt.show()
