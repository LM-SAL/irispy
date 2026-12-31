"""
============================
Calculate Red-Blue Asymmetry
============================

We calculate the Red-Blue Asymmetry (RBA) for an IRIS raster.

RBA is a model-independent metric that compares excess emission in the red
and blue wings of a spectral line:

* Positive RBA -> excess red-wing emission
* Negative RBA -> excess blue-wing emission
"""

from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pooch

import astropy.units as u

from irispy.io import read_raster
from irispy.utils.constants import READOUT_NOISE
from irispy.utils.red_blue import RedBlueQualityFlag, calculate_red_blue_asymmetry

###############################################################################
# We use a cutout of `this observation <https://www.lmsal.com/hek/hcr?cmd=view-event&event-id=ivo%3A%2F%2Fsot.lmsal.com%2FVOEvent%23VOEvent_IRIS_20210429_110908_3660259102_2021-04-29T11%3A09%3A082021-04-29T11%3A09%3A08.xml>`__
# that only has the Si IV 1403 window, to keep the download small.
# The full observation is available as a `Level 2 raster tarball <https://www.lmsal.com/solarsoft/irisa/data/level2_compressed/2021/04/29/20210429_110908_3660259102/iris_l2_20210429_110908_3660259102_raster.tar.gz>`__.

raster_filename = pooch.retrieve(
    "https://github.com/LM-SAL/irispy-data/releases/download/v1/iris_l2_20210429_110908_3660259102_cutout_raster.tar.gz",
    known_hash="3b0a5c731334bc952aad0078a2865338f1165ed78603398df115f5bde2d1d513",
)

raster = read_raster(raster_filename, spectral_windows="Si IV 1403")
# We select the Si IV 1403 line with its key.
si_iv = raster["Si IV 1403"][0]

###############################################################################
# We calculate the asymmetry on a small cutout around the pixel plotted below.

full_raster_pixel_index = (499, 148)
raster_cutout = slice(450, 550)
slit_cutout = slice(100, 200)
si_iv = si_iv[raster_cutout, slit_cutout, :]
selected_pixel_index = (
    full_raster_pixel_index[0] - raster_cutout.start,
    full_raster_pixel_index[1] - slit_cutout.start,
)

###############################################################################
# Each wing extends 25 to 75 km/s from the line peak. irispy averages the pixels
# in each wing and weights a pixel at a boundary by the part inside.
# SolarSoft's ``gen_rb_profile`` interpolates the profile first and gives equal
# weight to all samples in the range, including those on the boundaries.

velocity_range = (25, 75) * u.km / u.s
# Ignore pixels where the line peak is too weak for a useful wing comparison.
min_intensity = 75 * u.DN

# rest_wavelength defaults to si_iv.meta.rest_wavelength, the catalog wavelength of the window's line.
# We could also set it, for example with rest_wavelength=1402.77 * u.AA.
red_blue = calculate_red_blue_asymmetry(
    si_iv,
    velocity_range=velocity_range,
    min_intensity=min_intensity,
)

asymmetry = red_blue["red_blue_asymmetry"]
quality = red_blue["quality"]

###############################################################################
# The ``meta`` of each result holds the rest wavelength and the velocity range that
# were used.

print(asymmetry.meta.rest_wavelength, asymmetry.meta["rba_velocity_range"] * u.km / u.s)

###############################################################################
# We select a spectrum with stronger emission in the blue wing (negative RBA).
# We convert wavelengths to Doppler velocities relative to the rest wavelength.
# As in the RBA calculation, we exclude masked pixels but keep negative intensities. These
# are noise around zero, and without them a wing with no emission would look bright.

spectrum = si_iv[selected_pixel_index]
velocities = spectrum.axis_world_coords(0)[0].to(
    u.km / u.s, doppler_rest=si_iv.meta.rest_wavelength, doppler_convention="optical"
)
profile = np.where(spectrum.mask, np.nan, spectrum.data)

###############################################################################
# We plot the RBA map and the raw profile in velocity space for the
# selected pixel.
#
# In this sit-and-stare observation, the slit stays at (almost) the same place, so
# each row of the map shows the same part of the Sun at a later time.
# We plot latitude along the slit on the horizontal axis and time on the vertical axis.

fig = plt.figure(figsize=(14, 5))
axes = [fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)]

ax = axes[0]
# The map is NaN and masked where the quality is not OK.
# The color scale ends at the 98th percentile of the absolute RBA, or at 0.15 if that is larger.
vmax = max(np.nanpercentile(np.abs(asymmetry.data), 98), 0.15)
latitude = asymmetry[0].axis_world_coords()[0].Ty.to_value(u.arcsec)
minutes = (asymmetry.time - asymmetry.time[0]).to_value(u.min)
im = ax.imshow(
    asymmetry.data,
    cmap="RdBu_r",
    origin="lower",
    aspect="auto",
    vmin=-vmax,
    vmax=vmax,
    extent=[latitude[0], latitude[-1], minutes[0], minutes[-1]],
)
ax.plot(
    latitude[selected_pixel_index[1]],
    minutes[selected_pixel_index[0]],
    color="lime",
    marker="+",
    linestyle="none",
    markersize=16,
)
ax.set_xlabel("Helioprojective Latitude [arcsec]")
ax.set_ylabel(f"Minutes since {asymmetry.time[0].strftime('%H:%M:%S')} UTC")
fig.colorbar(im, ax=ax, shrink=0.8, label="Red-Blue Asymmetry")

# The dotted line marks the brightest spectral pixel within ±75 km/s of the rest wavelength.
# The shaded bands show the wings relative to that pixel.
# For the RBA calculation, ``irispy`` refines the peak position by fitting a parabola
# through that pixel and its two neighbors when both are available.
ax = axes[1]
v_low = velocity_range[0].to_value(u.km / u.s)
v_high = velocity_range[1].to_value(u.km / u.s)
finite = np.isfinite(velocities.value) & np.isfinite(profile)
ax.plot(velocities.value[finite], profile[finite], color="black", marker="o", markersize=3)
searched = finite & (np.abs(velocities.value) <= v_high)
v_peak = velocities.value[searched][np.argmax(profile[searched])]
ax.axvline(0, color="gray", linestyle="dashed", label="Rest wavelength")
ax.axvline(v_peak, color="gray", linestyle="dotted", label="Brightest pixel")
ax.axvspan(v_peak - v_high, v_peak - v_low, color="C0", alpha=0.1, label="Blue wing")
ax.axvspan(v_peak + v_low, v_peak + v_high, color="C3", alpha=0.1, label="Red wing")
ax.legend()

quality_flag = RedBlueQualityFlag(int(quality.data[selected_pixel_index]))
ax.set_title(f"RBA = {float(asymmetry.data[selected_pixel_index]):.2f}   Quality: {quality_flag.name}")
ax.set_xlabel("Velocity [km/s]")
ax.set_ylabel(f"Intensity [{si_iv.unit.to_string()}]")
ax.set_xlim(-150, 150)

fig.tight_layout()

plt.show()

###############################################################################
# .. _irispy-red-blue-noise:
#
# How noise affects the asymmetry
# -------------------------------
#
# Noise can change which pixel is brightest and shift both wings. In this Monte Carlo
# experiment, we repeat the full measurement on noisy copies of the selected Si IV spectrum.
#
# As in :cite:t:`kerr2024`, we estimate the mean photon count from the observed
# intensity. We use zero for negative values and keep the original mask.
# We assume independent noise in each pixel and model photon noise with a
# Poisson distribution and readout noise with a Gaussian, as in the IRIS Mg II
# simulations of :cite:t:`sainzdalda2023`.

step, row = selected_pixel_index
trial = deepcopy(si_iv[step, row : row + 1])
photons_per_dn = spectrum.unit.to(u.photon)
mean_photons = np.clip(np.nan_to_num(profile), 0, None) * photons_per_dn
read_noise = READOUT_NOISE["FUV"].to_value(spectrum.unit)

rng = np.random.default_rng(42)
n_trials = 500
samples = []
for _ in range(n_trials):
    signal = rng.poisson(mean_photons) / photons_per_dn
    trial.data[0] = signal + rng.normal(0, read_noise, spectrum.shape)
    result = calculate_red_blue_asymmetry(trial, velocity_range=velocity_range, min_intensity=min_intensity)
    if result["quality"].data[0] == RedBlueQualityFlag.OK:
        samples.append(result["red_blue_asymmetry"].data[0])

print(f"{len(samples)} of {n_trials} trials passed the quality checks.")

###############################################################################
# We plot only the trials that passed. Most trials select one of two peak
# pixels about 11 km/s apart. Both groups favor the blue wing, but they
# differ in how much stronger it is.
#
# The observed spectrum already contains noise, so this experiment only shows how
# sensitive the result is to added noise. It does not give a confidence interval.

fig, ax = plt.subplots()
ax.hist(samples, bins=30)
ax.axvline(asymmetry.data[selected_pixel_index], color="black", linestyle="--", label="Observed")
ax.set_xlabel("Red-blue asymmetry")
ax.set_ylabel("Number of trials")
ax.legend()
fig.tight_layout()
plt.show()

###############################################################################
# .. _irispy-red-blue-velocity-bands:
#
# Asymmetry in velocity bands
# ---------------------------
#
# We measure the asymmetry in overlapping 20 km/s bands centered at 10, 20, ..., 150 km/s.
# irispy looks for the peak within the upper velocity of the range. We keep that at
# 160 km/s, so that every band is measured from the same peak. The asymmetry
# is a mean over the velocity range, so we multiply it by the width of the range to get a
# total. The total of a band is then the difference between the totals of two ranges.
# We normalize by the peak as in :cite:t:`tian2011`. :cite:t:`depontieu2009` use the
# unnormalized difference.

totals = [
    (160 - low) * calculate_red_blue_asymmetry(si_iv, velocity_range=(low, 160) * u.km / u.s)["red_blue_asymmetry"].data
    for low in range(0, 160, 10)
]
totals = np.stack([*totals, np.zeros_like(totals[0])])

###############################################################################
# The first axis of ``rb_v`` is the band. A band is NaN where the quality of either wing is not OK.

rb_v = (totals[:-2] - totals[2:]) / 20
