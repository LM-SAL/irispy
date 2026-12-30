"""
=============================
Make a False-Color RGB Raster
=============================

In this example we render each spectrum as one RGB pixel.

The spectrum in a pixel is treated as a spectral power distribution and
converted to a single sRGB color, so brightness is the total intensity of the
spectral window and hue is the wavelength within it. Plasma moving toward us
is blue-shifted and appears bluer, plasma moving away appears redder, and a
line with asymmetric wings picks up a color the same line would not have if
it were symmetric.

.. warning::

    This needs the optional ``colorsynth`` dependency, which you can install
    with ``pip install 'irispy-lmsal[rgb]'``.
"""

import matplotlib.pyplot as plt
import numpy as np
import pooch

import astropy.units as u

from irispy.io import read_raster
from irispy.utils.rgb import calculate_rgb, plot_rgb

###############################################################################
# We use a cutout of `this observation <https://www.lmsal.com/hek/hcr?cmd=view-event&event-id=ivo%3A%2F%2Fsot.lmsal.com%2FVOEvent%23VOEvent_IRIS_20130902_182935_4000005156_2013-09-02T18%3A29%3A352013-09-02T18%3A29%3A35.xml>`__
# that only has the first raster scan of the Si IV 1403, Mg II k 2796 and C II 1336 windows, to keep the download small.
# The full observation is available as a `Level 2 raster tarball <https://www.lmsal.com/solarsoft/irisa/data/level2_compressed/2013/09/02/20130902_182935_4000005156/iris_l2_20130902_182935_4000005156_raster.tar.gz>`__.

raster_filename = pooch.retrieve(
    "https://github.com/LM-SAL/irispy-data/releases/download/v1/iris_l2_20130902_182935_4000005156_cutout_raster.tar.gz",
    known_hash="caec6a9d7e4d8fac70163f5f11ef992f3efd5a05b9b5fa6f67b79418bc183e1a",
)

# We read the first scan of the C II 1336 and Si IV 1403 windows.
raster = read_raster(raster_filename, spectral_windows=["C II 1336", "Si IV 1403"])
si_iv = raster["Si IV 1403"][0]

###############################################################################
# By default, ``plot_rgb`` uses the metadata stored in the cube: the rest
# wavelength and a mapping of +/-100 km/s to color, with the Doppler velocity
# mapped linearly.

plot_rgb(si_iv)

###############################################################################
# To override the range, pass ``velocity_range``, here +/-200 km/s.
# ``velocity_norm`` replaces the default linear mapping of the velocity. Here an
# arcsinh with a 25 km/s scale gives small shifts more of the color range and
# compresses large ones; the scale is a display choice, not a physical one.
# A square-root intensity stretch brightens faint signal, and wavelengths
# outside the range contribute no color.

plot_rgb(
    si_iv,
    velocity_range=[-200, 200] * u.km / u.s,
    velocity_norm=lambda v: np.arcsinh(v.to_value(u.km / u.s) / 25),
    stretch=np.sqrt,
)

###############################################################################
# A raster with only a few steps is a thin strip at its true proportions, here the
# middle four steps. ``aspect="auto"`` stretches it to fill the figure.

plot_rgb(si_iv[30:34], aspect="auto")

###############################################################################
# Each image is scaled to its own brightness. To compare two, plot them side by side
# with ``ax`` and give both the same ``vmax``.

fig, axes = plt.subplots(ncols=2, figsize=(13, 5), layout="constrained")
for ax, window in zip(axes, raster, strict=True):
    plot_rgb(raster[window][0], ax=ax, vmax=100 * u.DN)
    ax.set_title(window)

###############################################################################
# To make our own figure, we use `~irispy.utils.rgb.calculate_rgb`, which returns the colors of spectra of any shape.
# Here we color one exposure and put it beside its spectra.

exposure = si_iv[32]
colors, _ = calculate_rgb(exposure)

fig, axes = plt.subplots(ncols=2, width_ratios=[6, 1], sharey=True, layout="constrained")
axes[0].pcolormesh(exposure.spectral_axis.to_value(u.AA), np.arange(len(colors)), exposure.data, vmin=0, vmax=100)
axes[0].set(xlabel="Wavelength [Å]", ylabel="Pixel along the slit", title="Spectra")
axes[1].imshow(colors[:, np.newaxis], origin="lower", aspect="auto")
axes[1].set(xticks=[], title="Color")

###############################################################################
# A sit-and-stare is plotted with time along the horizontal axis, as the slit
# stays in place.
#
# This sit-and-stare is a cutout of the observation used in
# :ref:`sphx_glr_generated_gallery_analysis_05_red_blue_asymmetry.py`
# that only has the Si IV 1403 window, to keep the download small.
# The full observation is available as a `Level 2 raster tarball <https://www.lmsal.com/solarsoft/irisa/data/level2_compressed/2021/04/29/20210429_110908_3660259102/iris_l2_20210429_110908_3660259102_raster.tar.gz>`__.

sns_filename = pooch.retrieve(
    "https://github.com/LM-SAL/irispy-data/releases/download/v1/iris_l2_20210429_110908_3660259102_cutout_raster.tar.gz",
    known_hash="3b0a5c731334bc952aad0078a2865338f1165ed78603398df115f5bde2d1d513",
)
sit_and_stare = read_raster(sns_filename, spectral_windows="Si IV 1403")["Si IV 1403"][0]

plot_rgb(sit_and_stare)

plt.show()
