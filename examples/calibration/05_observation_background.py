"""
=====================================================
Fit the residual FUV background across an observation
=====================================================

A small residual background can obscure faint lines after ``iris_prep`` subtracts
the :ref:`FUV background <irispy-tutorial-data-idiosyncrasies>`.
We use median spectra to estimate how this residual varies along the slit and between exposures.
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
# Choose wavelength windows free of emission lines and their wings.
# Here the two fit windows flank O IV 1401.16 Å and Si IV 1402.77 Å.
# We reserve a third window to check the fit.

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
# We sum the signal in the same ten pixels of each spectrum, excluding spectra
# with missing values in this window. We estimate the scatter with
# `~astropy.stats.mad_std`, which is less sensitive to particle hits than
# the standard deviation.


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
unit = rasters[0].unit

fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")

ax = axes[0, 0]
ax.plot(wavelengths, median[0].mean(axis=0), label="Original")
ax.plot(wavelengths, median_corrected.mean(axis=0), label="Background subtracted")
for low, high in windows.to_value(u.AA):
    ax.axvspan(low, high, color="gray", alpha=0.2)
ax.axvspan(wavelengths[check][0], wavelengths[check][-1], color="tab:green", alpha=0.2)
ax.axhline(0, color="black", linewidth=0.5)
ax.set(ylim=(-1.5, 3), xlabel="Wavelength [Å]", ylabel=f"Intensity [{unit}]")
ax.set_title("Median over exposures, averaged along the slit")
ax.legend()

ax = axes[0, 1]
bins = np.linspace(-60, 60, 81)
for label, cubes in (("No fit", rasters), ("Per spectrum", each), ("Whole observation", corrected)):
    sums = check_sums(cubes)
    ax.hist(sums, bins=bins, histtype="step", label=f"{label}: {np.median(sums):+.1f} ± {mad_std(sums):.1f}")
ax.axvline(0, color="black", linewidth=0.5)
# Room for the legend above the histograms
ax.margins(y=0.5)
ax.set(xlabel=f"Sum over {check.sum()} pixels [{unit}]", ylabel="Spectra", title="Line-free window")
ax.legend(title="Median ± scatter", fontsize=8, title_fontsize=8)

ax = axes[1, 0]
ax.plot(along_slit.value[0].mean(axis=-1), color="black")
ax.set(xlabel="Slit pixel", ylabel=f"Background [{unit}]", title="Background along the slit")

ax = axes[1, 1]
ax.plot(minutes, np.concatenate([level.value[:, 0, 0] for level in levels]), ".", markersize=2, color="black")
ax.set(xlabel="Time [min]", ylabel=f"Offset [{unit}]", title="Offset per exposure")

plt.show()

###############################################################################
# In this observation the mean background in the fit windows is about -0.66 DN.
# Subtracting it brings the peak of O IV 1401.16 Å from -0.35 DN to 0.31 DN.
#
# Both fits bring the median sum in the line-free window from -6.8 DN to -0.2 DN.
# The scatter is 9.6 DN before subtraction, 11.4 DN for individual fits and
# 8.7 DN for the fit across the observation.
#
# The fitted background varies from about -0.86 to -0.45 DN along the slit.
# The exposure offset falls by about 1.5 DN over the observation.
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
