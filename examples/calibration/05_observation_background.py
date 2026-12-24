"""
==========================================
Fit one background for a whole observation
==========================================

``iris_prep`` removes the FUV background (see :ref:`irispy-tutorial-data-idiosyncrasies`), and
the little it leaves under a faint line can still matter.
This example fits what is left once for a whole observation.
That adds less noise to a line than `~irispy.utils.spectrograph.subtract_background`, which
fits each spectrum on its own.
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
# We use `an observation from 4 September 2016 <https://www.lmsal.com/hek/hcr?cmd=view-event&event-id=ivo%3A%2F%2Fsot.lmsal.com%2FVOEvent%23VOEvent_IRIS_20160904_074446_3625503135_2016-09-04T07%3A44%3A462016-09-04T07%3A44%3A46.xml>`__:
# a raster of 16 steps with exposures of 0.5 s, repeated 500 times in three hours.
# Its `Level 2 raster tarball <https://www.lmsal.com/solarsoft/irisa/data/level2_compressed/2016/09/04/20160904_074446_3625503135/iris_l2_20160904_074446_3625503135_raster.tar.gz>`__
# is 3 GB, so we use a cutout of it: every eighth raster scan, 200 pixels along the slit
# and 4.8 Å of the Si IV 1403 window.
#
# The method needs many exposures, and the cutout has 1008.

raster_filename = pooch.retrieve(
    "https://github.com/LM-SAL/irispy-data/releases/download/v1/iris_l2_20160904_074446_3625503135_cutout_raster.tar.gz",
    known_hash="ac1205d1dc43592a569af00b5e0ebfd5be90c43c05c58ebb41dca3e4fe6ef7ad",
)
# One cube for each raster scan
rasters = list(read_files(raster_filename, spectral_windows="Si IV 1403")["Si IV 1403"])
wavelengths = rasters[0].axis_world_coords("wl")[0].to_value(u.AA)

###############################################################################
# The background is fitted in windows that hold no line.
# They are your choice: take them from the spectra of your observation.
# Here they lie on either side of O IV 1401.16 Å and Si IV 1402.77 Å.
#
# We keep a third stretch with no line out of the fit, to check the result with.

windows = [[1400.2, 1400.9], [1403.9, 1404.5]] * u.AA
check = (wavelengths >= 1403.35) & (wavelengths <= 1403.85)

###############################################################################
# `~irispy.utils.spectrograph.subtract_background` fits each spectrum on its own.
# All the pixels of a spectrum share the error of its fit, so the error adds up over a line.
#
# What ``iris_prep`` leaves usually has two parts: a pattern along the slit that stays the same
# during an observation, and a level that changes from one exposure to the next.
# Each can be fitted where it has the least noise: the pattern in the median spectrum of each
# slit pixel, and the level in the median spectrum of each exposure along the slit.
#
# `~irispy.utils.spectrograph.subtract_background` does both fits.
# The medians have to leave masked pixels out, so two short functions go from a cube to a masked
# array and back.


def valid(cube):
    # The data of a cube as a masked array, with its NaN masked too
    return np.ma.masked_invalid(np.ma.array(cube.data, mask=cube.mask))


def fitted_background(spectra, like, degree):
    # What subtract_background fits to each spectrum of a masked array with the shape of the cube "like".
    # Zero stands in for a masked pixel: the pixel stays out of the fit, and the fit has a value there.
    cube = SpectrogramCube(spectra.filled(0), like.wcs, mask=np.ma.getmaskarray(spectra), unit=like.unit)
    return (cube.data - subtract_background(cube, windows, degree=degree).data) * cube.unit


###############################################################################
# Step 1 fits a straight line for each slit pixel, to its median spectrum over all exposures.

exposures = np.ma.concatenate([valid(raster) for raster in rasters])
median = np.ma.median(exposures, axis=0, keepdims=True)
along_slit = fitted_background(median, rasters[0][:1], degree=1)
corrected = [raster - along_slit for raster in rasters]

###############################################################################
# Step 2 fits a level for each exposure, to its median spectrum along the slit.

levels = [
    fitted_background(np.ma.median(valid(raster), axis=1, keepdims=True), raster[:, :1], degree=0)
    for raster in corrected
]
corrected = [raster - level for raster, level in zip(corrected, levels, strict=True)]

###############################################################################
# For comparison, we also fit a straight line to each spectrum.

each = [subtract_background(raster, windows) for raster in rasters]

###############################################################################
# The stretch we kept out of the fit holds no line, so its sum should be zero in every spectrum.
# Particle hits give a few spectra a very large sum, so we measure the scatter of the sums with
# `~astropy.stats.mad_std`, which a few large values do not change.


def check_sums(cubes):
    # The sum over the check stretch of every spectrum that has it
    return np.ma.concatenate([valid(cube)[..., check] for cube in cubes]).sum(axis=-1).compressed()


###############################################################################
# Finally, we plot the result.
# The first panel is zoomed in on the faint levels, with the windows in gray and the check stretch in green.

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
ax.set_title("Median over the exposures, averaged along the slit")
ax.legend()

ax = axes[0, 1]
bins = np.linspace(-60, 60, 81)
for label, cubes in (("None", rasters), ("Each spectrum", each), ("Whole observation", corrected)):
    sums = check_sums(cubes)
    ax.hist(sums, bins=bins, histtype="step", label=f"{label}: {np.median(sums):+.1f} ± {mad_std(sums):.1f}")
ax.axvline(0, color="black", linewidth=0.5)
# Room for the legend above the histograms
ax.margins(y=0.5)
ax.set(xlabel=f"Sum over the check stretch [{unit}]", ylabel="Spectra", title="A stretch with no line")
ax.legend(title="Background fit: median ± scatter", fontsize=8, title_fontsize=8)

ax = axes[1, 0]
ax.plot(along_slit.value[0].mean(axis=-1), color="black")
ax.set(xlabel="Slit pixel", ylabel=f"Background [{unit}]", title="Step 1: the background of each slit pixel")

ax = axes[1, 1]
ax.plot(minutes, np.concatenate([level.value[:, 0, 0] for level in levels]), ".", markersize=2, color="black")
ax.set(xlabel="Time [min]", ylabel=f"Level [{unit}]", title="Step 2: the level of each exposure")

plt.show()

###############################################################################
# The first panel shows what ``iris_prep`` left in this observation: about -0.65 DN at every
# wavelength, so the faint O IV line lies below zero.
# After the subtraction the spectrum is at zero away from the lines.
#
# The second panel compares the three on the stretch with no line.
# Without a subtraction its sum is about -7 DN.
# A fit to each spectrum brings it to zero, and widens the scatter from 10 to 11 DN.
# The background of the whole observation brings it to zero with a scatter of 9 DN, less than
# in the original data, because the changing level is gone.
#
# The lower panels show what was subtracted: between -0.9 and -0.5 DN along the slit, and a level
# that falls by about 1.5 DN in the three hours.
#
# Change the windows, the degrees and the steps to suit your data:
#
# * As with `~irispy.utils.spectrograph.subtract_background`, the fit is subtracted at every
#   wavelength of the cube, so use the result near the windows only.
#   A slit pixel or an exposure with no valid pixels in the windows comes out as NaN.
# * Step 1 takes the background of a slit pixel to be the same in every exposure, apart from its level.
#   The more exposures an observation has, the less noise the fit has.
# * A continuum in only a few exposures, as in a short flare, stays in the data: fit those
#   spectra one at a time afterwards.
#   A continuum that lasts for much of the observation goes into the fit and is taken off
#   every exposure: leave its exposures out of step 1.
# * Step 2 takes the level to be the same along the slit.
#   Leave it out when a continuum covers more than half of the slit, as the median along the
#   slit then holds that continuum.
