"""
===================================
Map the Mg II h and k line features
===================================

The Mg II h and k lines each have two emission peaks, such as k2v and k2r, on either side of
a central reversal, such as k3. They form at different heights in the chromosphere, so their
positions and intensities trace its velocities and how these change with height.

In this example we measure these features and try to reproduce Figure 3 of
:cite:t:`long2024`.
"""

import matplotlib.pyplot as plt
import numpy as np
import pooch
from scipy.stats import gaussian_kde

import astropy.units as u

from irispy.io import read_raster
from irispy.spectrograph import SpectrogramCube
from irispy.utils.mg_features import calculate_mg_features

###############################################################################
# We use a cutout of `this observation <https://www.lmsal.com/hek/hcr?cmd=view-event&event-id=ivo%3A%2F%2Fsot.lmsal.com%2FVOEvent%23VOEvent_IRIS_20200402_224709_3610108077_2020-04-02T22%3A47%3A092020-04-02T22%3A47%3A09.xml>`__
# that only has the Mg II k 2796 window, to keep the download small.
# The full observation is available as a `Level 2 raster tarball <https://www.lmsal.com/solarsoft/irisa/data/level2_compressed/2020/04/02/20200402_224709_3610108077/iris_l2_20200402_224709_3610108077_raster.tar.gz>`__.

raster_filename = pooch.retrieve(
    "https://github.com/LM-SAL/irispy-data/releases/download/v1/iris_l2_20200402_224709_3610108077_cutout_2796_raster.fits.gz",
    known_hash="e1c0f4cfaa82a782046b22684b8c657013751abcf57252eeab1f6ced8bd26cb5",
)
mg_ii = read_raster(raster_filename)["Mg II k 2796"][0]

###############################################################################
# `~irispy.utils.mg_features.calculate_mg_features` finds the velocity and
# intensity of the blue peak, line center and red peak of both lines, within
# 40 km/s of their rest wavelengths. Each is a map with the spatial WCS of the raster.
# With ``lines=("k",)``, it measures only the k line, in half the time.

features = calculate_mg_features(mg_ii)
features.keys()

###############################################################################
# The figure shows the separation of the k2 peaks, the k3 velocity, the
# difference of the k3 and h3 velocities and the asymmetry of the k2 peaks.

velocity = {name: features[f"{name}_velocity"].data for name in ("k2v", "k3", "k2r", "h3")}
k2v, k2r = features["k2v_intensity"].data, features["k2r_intensity"].data
maps = {
    r"$\Delta v_{k2}$ (km/s)": (velocity["k2r"] - velocity["k2v"], "cubehelix_r", 0, 50),
    r"$v_{k3}$ (km/s)": (velocity["k3"], "coolwarm", -20, 20),
    "k-h separation (km/s)": (velocity["k3"] - velocity["h3"], "coolwarm", -2, 2),
    "k asymmetry": ((k2v - k2r) / (k2v + k2r), "coolwarm", -0.5, 0.5),
}

###############################################################################
# The paper compares three regions: the leading and following polarities of the active region
# and an area of emerging flux. Each is a box of 10 arcsec. The maps in the paper have a linear
# x axis from the pointing in the header. The WCS uses the pointing of each exposure, which
# drifts by 5 arcsec over the raster. We therefore give the boxes of the paper in WCS coordinates.

coordinates = features["k3_velocity"].axis_world_coords()[0]
solar_x, solar_y = coordinates.Tx.to_value(u.arcsec), coordinates.Ty.to_value(u.arcsec)
regions = {"Leading polarity": (-340.5, 526.7), "Following polarity": (-423.4, 548.9), "Emerging flux": (-416.2, 520.2)}
inside = {name: (np.abs(solar_x - x) <= 5) & (np.abs(solar_y - y) <= 5) for name, (x, y) in regions.items()}

###############################################################################
# The top row shows the maps with the regions outlined. The bottom row shows the
# distribution of each quantity within each region, drawn as in the paper. Each
# curve is scaled by its share of the pixels, so the three together integrate to one.
# Each curve has 200 points over the full range of its sample. A few outliers make
# this range large for the k-h separation, so its curves have straight segments.
#
# The k2 peaks are farthest apart in the emerging flux and closest in the
# leading polarity. The k3 velocities, k-h separations and asymmetries
# are mostly small and positive.

wcs = features["k3_velocity"].wcs
fig = plt.figure(figsize=(14, 7.5), layout="constrained")
for column, (label, (values, cmap, vmin, vmax)) in enumerate(maps.items()):
    ax = fig.add_subplot(2, 4, column + 1, projection=wcs)
    SpectrogramCube(values, wcs).plot(axes=ax, plot_axes=["x", "y"], cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(ax.images[0], ax=ax, location="top", label=label, ticks=[vmin, (vmin + vmax) / 2, vmax])
    for coord, side, name in (
        (ax.coords["latitude"], "l", "Solar Y" if column == 0 else " "),
        (ax.coords["longitude"], "b", "Solar X"),
    ):
        coord.set_ticks(spacing=30 * u.arcsec)
        coord.set_ticklabel(exclude_overlapping=True, fontsize=8, color="black")
        coord.set_ticks_position(side)
        coord.set_ticklabel_position(side)
        coord.set_axislabel(name, color="black")
        coord.set_axislabel_position(side)
    ax_kde = fig.add_subplot(2, 4, column + 5)
    n_finite = sum(np.isfinite(values[region]).sum() for region in inside.values())
    # We draw the regions in reverse order, so that the leading polarity is in front.
    for color, (name, region) in reversed(list(zip(("C0", "C1", "C2"), inside.items(), strict=True))):
        # The maps are plotted with the raster steps along x, so the masks are transposed to match.
        ax.contour(region.T, levels=[0.5], colors=color, linewidths=2)
        sample = values[region]
        sample = sample[np.isfinite(sample)]
        kde = gaussian_kde(sample, bw_method=lambda kde: 0.35 * kde.scotts_factor())
        reach = 3 * np.sqrt(kde.covariance[0, 0])
        grid = np.linspace(sample.min() - reach, sample.max() + reach, 200)
        ax_kde.fill_between(grid, kde(grid) * sample.size / n_finite, color=color, alpha=0.5, label=name)
    ax_kde.set_xlim(vmin, vmax)
    ax_kde.set_ylim(bottom=0)
    ax_kde.locator_params(nbins=4)
    ax_kde.set_xlabel(label)
    ax_kde.set_ylabel("Density" if column == 0 else None)
handles, labels = ax_kde.get_legend_handles_labels()
fig.legend(handles[::-1], labels[::-1], loc="outside lower center", ncols=3)
fig.suptitle(f"IRIS Mg II features, {mg_ii.meta.date_start.isot[:19]}")

plt.show()
