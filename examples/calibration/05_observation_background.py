"""
=====================================================
Fit the residual FUV background across an observation
=====================================================

Fitting the background separately in each FUV spectrum can increase the
uncertainty in the integrated intensity of a faint line.
We use median spectra to estimate how the :ref:`residual background <irispy-tutorial-data-idiosyncrasies>`
left by ``iris_prep`` varies along the slit and between exposures.
"""

import matplotlib.pyplot as plt
import numpy as np
import pooch

import astropy.units as u
from astropy.stats import mad_std

from irispy.io import read_files
from irispy.spectrograph import SpectrogramCube
from irispy.utils.spectrograph import subtract_background

###############################################################################
# We use `an observation from 4 September 2016 <https://www.lmsal.com/hek/hcr?cmd=view-event&event-id=ivo%3A%2F%2Fsot.lmsal.com%2FVOEvent%23VOEvent_IRIS_20160904_074446_3625503135_2016-09-04T07%3A44%3A462016-09-04T07%3A44%3A46.xml>`__.
# IRIS repeated a 16-step raster 500 times in three hours, with 0.5 s exposures.
# Our cutout of the `Level 2 raster tarball <https://www.lmsal.com/solarsoft/irisa/data/level2_compressed/2016/09/04/20160904_074446_3625503135/iris_l2_20160904_074446_3625503135_raster.tar.gz>`__
# includes every eighth scan (1008 exposures), 200 pixels along the slit and
# 4.8 Å of the Si IV 1403 window.

raster_filename = pooch.retrieve(
    "https://github.com/LM-SAL/irispy-data/releases/download/v1/iris_l2_20160904_074446_3625503135_cutout_raster.tar.gz",
    known_hash="ac1205d1dc43592a569af00b5e0ebfd5be90c43c05c58ebb41dca3e4fe6ef7ad",
)
# One cube for each raster scan
rasters = list(read_files(raster_filename, spectral_windows="Si IV 1403")["Si IV 1403"])
wavelengths = rasters[0].axis_world_coords("wl")[0].to_value(u.AA)

###############################################################################
# We choose two windows free of emission lines and their wings, on either
# side of O IV 1401.16 Å and Si IV 1402.77 Å. We reserve a third line-free
# window to check the correction at wavelengths excluded from both fits.

windows = [[1400.2, 1400.9], [1403.9, 1404.5]] * u.AA
check = (wavelengths >= 1403.35) & (wavelengths <= 1403.85)

###############################################################################
# We model the residual background as a stable pattern along the slit plus an
# offset that varies between exposures. We fit both components with
# `~irispy.utils.spectrograph.subtract_background`.


def valid(cube):
    # Exclude masked and nonfinite pixels from the medians.
    return np.ma.masked_invalid(np.ma.array(cube.data, mask=cube.mask))


def fitted_background(spectra, like, degree):
    # Fill masked pixels so we can recover the fitted background there by subtraction.
    # The mask keeps these pixels out of the fit.
    cube = SpectrogramCube(spectra.filled(0), like.wcs, mask=np.ma.getmaskarray(spectra), unit=like.unit)
    return (cube.data - subtract_background(cube, windows, degree=degree).data) * cube.unit


###############################################################################
# At each slit position, we take the median over exposures and fit a straight
# line in wavelength to the median spectrum.

exposures = np.ma.concatenate([valid(raster) for raster in rasters])
median = np.ma.median(exposures, axis=0, keepdims=True)
along_slit = fitted_background(median, rasters[0][:1], degree=1)
corrected = [raster - along_slit for raster in rasters]

###############################################################################
# For each exposure, we take the median along the slit and fit a constant
# to the residual spectrum.

levels = [
    fitted_background(np.ma.median(valid(raster), axis=1, keepdims=True), raster[:, :1], degree=0)
    for raster in corrected
]
corrected = [raster - level for raster, level in zip(corrected, levels, strict=True)]

###############################################################################
# For comparison, we also fit a straight line to each spectrum.

each = [subtract_background(raster, windows) for raster in rasters]

###############################################################################
# We sum the signal over the ten pixels in the third window, excluding spectra
# with missing values there. A good correction brings the median sum close to
# zero without increasing the scatter between spectra.
#
# We measure the scatter with `~astropy.stats.mad_std`, which is less sensitive
# to particle hits than the standard deviation.


def check_sums(cubes):
    window = np.ma.concatenate([valid(cube)[..., check] for cube in cubes])
    complete = window.count(axis=-1) == window.shape[-1]
    return window.data[complete].sum(axis=-1)


###############################################################################
# The gray bands mark the fit windows. The green band marks the window used
# to check the fit. The histogram shows the central range of sums, but the
# median and scatter include all complete windows.

median_corrected = np.ma.median(np.ma.concatenate([valid(raster) for raster in corrected]), axis=0)
minutes = np.concatenate([(raster.time - rasters[0].time[0]).to_value(u.min) for raster in rasters])

fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
fig.get_layout_engine().set(w_pad=0.14, h_pad=0.12, wspace=0.04, hspace=0.04)
for ax in axes.flat:
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.9", linewidth=0.7)

before, after = "#50647b", "#00766d"

ax = axes[0, 0]
ax.plot(wavelengths, median[0].mean(axis=0), color=before, label="Before")
ax.plot(wavelengths, median_corrected.mean(axis=0), color=after, label="After")
for low, high in windows.to_value(u.AA):
    ax.axvspan(low, high, color="0.92", zorder=-1)
    ax.text((low + high) / 2, 1.5, "Fit", ha="center", color=before)
ax.axvspan(wavelengths[check][0], wavelengths[check][-1], color=after, alpha=0.12)
ax.text(wavelengths[check].mean(), 1.5, "Check", ha="center", color=after)
ax.text(1401.16, 0.5, "O IV", ha="center", weight="bold")
ax.text(1402.77, 3.55, "Si IV", ha="center", weight="bold")
ax.axhline(0, color="0.6", linewidth=0.8)
ax.set(xlim=wavelengths[[0, -1]], ylim=(-1, 4), xlabel="Wavelength [Å]", ylabel="Intensity [DN]")
ax.set_title("Median over exposures, averaged along the slit", loc="left", weight="bold")
ax.legend(loc="upper left", frameon=False)

ax = axes[0, 1]
bins = np.linspace(-60, 60, 81)
for label, cubes, color, style in (
    ("Before", rasters, before, "-"),
    ("Per spectrum", each, "#b85017", "--"),
    ("Across exposures", corrected, after, "-"),
):
    sums = check_sums(cubes)
    counts, _ = np.histogram(sums, bins=bins)
    legend = f"{label}  {mad_std(sums):.1f} DN"
    ax.step(bins, np.append(counts, 0), where="post", color=color, linestyle=style, label=legend)
ax.margins(x=0, y=0.65)
ax.set_ylim(bottom=0)
ax.yaxis.set_major_formatter("{x:,.0f}")
ax.set(xlabel=f"Sum over {check.sum()} pixels [DN]", ylabel="Spectra")
ax.set_title("Line-free window", loc="left", weight="bold")
ax.legend(title="Scatter", loc="upper right", frameon=False, alignment="left")

ax = axes[1, 0]
ax.plot(along_slit.value[0].mean(axis=-1), color="#1b3042")
ax.margins(x=0)
ax.set(xlabel="Pixel along the slit", ylabel="Mean background [DN]")
ax.set_title("Fitted background averaged over wavelength", loc="left", weight="bold")

ax = axes[1, 1]
ax.axhline(0, color="0.6", linewidth=0.8)
ax.plot(minutes, np.concatenate([level.value[:, 0, 0] for level in levels]), ".", markersize=2.5, color="#1b3042")
ax.set(xlabel="Time since first exposure [min]", ylabel="Offset [DN]")
ax.set_title("Fitted offset per exposure", loc="left", weight="bold")

plt.show()

###############################################################################
# In the plotted spectrum, the peak intensity of O IV 1401.16 Å rises
# from -0.35 DN to 0.31 DN after background subtraction.
#
# The fitted background varies from -0.86 to -0.45 DN along the slit.
# Subtracting this pattern brings the median sum in the line-free window
# from -6.75 to -0.05 DN. The scatter changes little, from 9.64 to 9.79 DN.
#
# The fitted offset falls by about 1.5 DN during this observation.
# Subtracting the offset for each exposure reduces the scatter to 8.73 DN.
# This is 23% lower than the 11.41 DN we get by fitting each spectrum
# separately. Both methods leave a median sum of about -0.2 DN.
#
# When applying this method to other observations, check the following assumptions.
#
# * The pattern along the slit must remain stable. If a solar continuum persists
#   through much of the observation, exclude the affected exposures from the first fit.
# * The offset must be uniform along the slit. If a continuum covers most of
#   the slit, skip the second fit to avoid subtracting that signal.
# * A short, localized brightening can leave a continuum in individual spectra.
#   Fit those spectra separately if needed.
#
# The fit applies at every wavelength. Use the result near the fit windows,
# where extrapolation is small. The linear fit needs at least two valid
# wavelengths and the constant fit needs one. Otherwise the fit returns NaN.
