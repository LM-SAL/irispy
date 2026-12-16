"""
============================
Calculate Red-Blue Asymmetry
============================

This example shows how to calculate the Red-Blue Asymmetry (RBA) for an IRIS raster.

RBA is a model-independent metric that compares excess emission in the red
and blue wings of a spectral line:

* Positive RBA -> excess red-wing emission
* Negative RBA -> excess blue-wing emission
"""

import matplotlib.pyplot as plt
import numpy as np
import pooch

import astropy.units as u

from irispy.io import read_files
from irispy.utils.red_blue import RBAQualityFlag, calculate_red_blue_asymmetry

###############################################################################
# `We start with getting data from the IRIS data archive <https://www.lmsal.com/hek/hcr?cmd=view-event&event-id=ivo%3A%2F%2Fsot.lmsal.com%2FVOEvent%23VOEvent_IRIS_20210429_110908_3660259102_2021-04-29T11%3A09%3A082021-04-29T11%3A09%3A08.xml>`__.
# The full observation is available as a `Level 2 raster tarball <https://www.lmsal.com/solarsoft/irisa/data/level2_compressed/2021/04/29/20210429_110908_3660259102/iris_l2_20210429_110908_3660259102_raster.tar.gz>`__.
# To keep the download small, we use a cutout of it that only has the Si IV 1403 window.
#
# In this case, we will use ``pooch`` to keep this example self-contained
# but you can download the data manually using your browser as well.
#
# You will need to update the path to the data in the next section if you do that.

raster_filename = pooch.retrieve(
    "https://github.com/LM-SAL/irispy-data/releases/download/v1/iris_l2_20210429_110908_3660259102_cutout_raster.tar.gz",
    known_hash="3b0a5c731334bc952aad0078a2865338f1165ed78603398df115f5bde2d1d513",
)

###############################################################################
# We will now open the data using a helper function which is designed to read
# all files from a single observation.

raster = read_files(raster_filename, spectral_windows="Si IV 1403")
# We are after the Si IV 1403 line, which we can select using a key.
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
# Each wing extends 25 to 75 km/s from the line peak, covering five full bins
# on the default 10 km/s grid. irispy weights each interpolated bin by its
# overlap with the wing, so a bin centered on a boundary would get half weight.
# SolarSoft's ``gen_rb_profile`` gives equal weight to all samples in the range,
# including those on the boundaries.

velocity_range = (25, 75) * u.km / u.s
# Ignore pixels where the line peak is too weak for a useful wing comparison.
min_intensity = 75 * u.DN

# rest_wavelength defaults to si_iv.meta.rest_wavelength, the catalog wavelength of the window's line.
# You can also pass it explicitly, for example rest_wavelength=140.277 * u.nm.
red_blue = calculate_red_blue_asymmetry(
    si_iv,
    velocity_range=velocity_range,
    min_intensity=min_intensity,
)

asymmetry = red_blue["red_blue_asymmetry"]
quality = red_blue["quality"]

###############################################################################
# The settings used for the calculation are stored in the ``meta`` of each result,
# under keys starting with ``rba_``.

print({key: value for key, value in asymmetry.meta.items() if key.startswith("rba_")})

###############################################################################
# Now we will select a pixel with a significant blue excess (negative RBA),
# and convert its wavelengths to Doppler velocities from the rest wavelength.
# The red-blue asymmetry leaves out negative and masked samples, so we do too.

spectrum = si_iv[selected_pixel_index]
velocities = spectrum.axis_world_coords(0)[0].to(
    u.km / u.s, doppler_rest=si_iv.meta.rest_wavelength, doppler_convention="optical"
)
profile = np.where((spectrum.data < 0) | spectrum.mask, np.nan, spectrum.data)

###############################################################################
# Now we will plot the RBA map and the raw profile in velocity space for the
# selected pixel.
#
# This is a sit-and-stare observation: the slit stays at (almost) the same place,
# so each row of the map is the same stretch of the Sun at a later time.
# We therefore plot the map against the latitude along the slit and time.

fig = plt.figure(figsize=(14, 5))
axes = [fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)]

ax = axes[0]
# The map is NaN and masked wherever the quality is not OK.
# Color scale: 98th percentile of absolute RBA, floored so subtle features remain visible.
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

# This plot will be the raw profile for the selected pixel.
# The wing windows are measured from the peak of the line, not from its rest wavelength.
# The peak is the vertex of the parabola through the brightest sample within the upper
# velocity of the rest wavelength and the samples on either side of it; we mark that
# brightest sample and draw the wings from it.
ax = axes[1]
v_low = velocity_range[0].to_value(u.km / u.s)
v_high = velocity_range[1].to_value(u.km / u.s)
finite = np.isfinite(velocities.value) & np.isfinite(profile)
ax.plot(velocities.value[finite], profile[finite], color="black", marker="o", markersize=3)
searched = finite & (np.abs(velocities.value) <= v_high)
v_peak = velocities.value[searched][np.argmax(profile[searched])]
ax.axvline(0, color="gray", linestyle="dashed", label="Rest wavelength")
ax.axvline(v_peak, color="gray", linestyle="dotted", label="Brightest sample")
ax.axvspan(v_peak - v_high, v_peak - v_low, color="C0", alpha=0.1, label="Blue wing")
ax.axvspan(v_peak + v_low, v_peak + v_high, color="C3", alpha=0.1, label="Red wing")
ax.legend()

quality_flag = RBAQualityFlag(int(quality.data[selected_pixel_index]))
ax.set_title(f"RBA = {float(asymmetry.data[selected_pixel_index]):.2f}   Quality: {quality_flag.name}")
ax.set_xlabel("Velocity [km/s]")
ax.set_ylabel(f"Intensity [{si_iv.unit.to_string()}]")
ax.set_xlim(-150, 150)
ax.set_ylim(bottom=0)

fig.tight_layout()

plt.show()

###############################################################################
# .. _irispy-red-blue-velocity-bands:
#
# Asymmetry in velocity bands
# ---------------------------
#
# We measure the asymmetry in overlapping 20 km/s bands centered at 10, 20, ..., 150 km/s.
# We find each pixel's peak once because changing the upper velocity for each band
# could select a different peak.
# We use an 8 km/s grid so that some bins straddle the band boundaries.

dv = 8 * u.km / u.s
rba = calculate_red_blue_asymmetry(si_iv, velocity_range=(0, 160) * u.km / u.s, dv=dv)
ok = rba["quality"].data == RBAQualityFlag.OK
interpolated = rba["interpolated_profile"]
profiles = interpolated.data[ok]
velocity = interpolated.axis_world_coords(-1)[0].to_value(u.km / u.s)
half_bin = (velocity[1] - velocity[0]) / 2
peak = profiles[:, np.argmin(np.abs(velocity))]

###############################################################################
# We weight each bin by its overlap with the band and divide the difference
# between the red and blue means by the peak as in :cite:t:`tian2011`.
# :cite:t:`depontieu2009` use the unnormalized difference.


def wing(center):
    left = np.maximum(velocity - half_bin, center - 10)
    right = np.minimum(velocity + half_bin, center + 10)
    inside = right > left
    return np.average(profiles[:, inside], axis=-1, weights=(right - left)[inside])


centers = np.arange(10, 160, 10)
rb_v = np.column_stack([(wing(v) - wing(-v)) / peak for v in centers])

###############################################################################
# Each row of ``rb_v`` represents a pixel with OK quality and each column a band.
# A missing sample in either wing gives NaN for that band.
#
# We can check the last band with a separate call because both searches extend
# to 160 km/s and find the same peak. All selected profiles cover this band.

outer = calculate_red_blue_asymmetry(si_iv, velocity_range=(140, 160) * u.km / u.s, dv=dv, return_profiles=False)
np.testing.assert_allclose(rb_v[:, -1], outer["red_blue_asymmetry"].data[ok])
