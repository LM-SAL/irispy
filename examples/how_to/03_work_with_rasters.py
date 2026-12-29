"""
============================
Manipulate spectrograph data
============================

In this example we open, crop and plot IRIS spectrograph data.
"""

import matplotlib.pyplot as plt
import numpy as np

import astropy.units as u
from astropy.coordinates import SkyCoord, SpectralCoord
from astropy.visualization import quantity_support

from irispy.data import sample
from irispy.io import read_raster
from irispy.utils.moments import average_window

quantity_support()

###############################################################################
# We start with the raster sample file, which ``irispy.data.sample`` downloads on first use.
# To use your own data, pass the path of a Level 2 raster tarball from the
# `IRIS data archive <https://www.lmsal.com/hek/hcr>`__ to ``read_raster`` instead.

raster_filename = sample.RASTER_TAR

raster = read_raster(raster_filename)

###############################################################################
# Printing gives an overview of the raster collection.

print(raster)

###############################################################################
# The keys are the spectral windows.

print(raster.keys())

###############################################################################
# We select the Mg II k window by name.

mg_ii = raster["Mg II k 2796"]
print(mg_ii)

###############################################################################
# One `irispy.spectrograph.SpectrogramCube` holds all five scans.
# The axes are raster, step, slit row and wavelength.
# We select the fourth step of each scan.

series = mg_ii[:, 3]
print(series.shape, series.time)

###############################################################################
# The pointing can drift between scans. We compare the sky positions of slit row 200.
# The WCS takes pixel coordinates in reverse array order.

_, positions, times = series.wcs.pixel_to_world(0, 200, np.arange(series.shape[0]))
print(positions.Tx, positions.Ty, times)

###############################################################################
# We compare the Mg II k spectra of that slit row in the five scans.
# No exposure lies between two scans, so the axis counts them.

spectra = series[:, 200].crop([SpectralCoord(279.4 * u.nm), None, None], [SpectralCoord(279.9 * u.nm), None, None])
plt.figure()
spectra.plot(aspect="auto")

###############################################################################
# We select the first scan and keep all its steps.

mg_ii = mg_ii[0]
print(mg_ii)

###############################################################################
# We animate the first scan.

fig = plt.figure(figsize=(8, 5))
# ``get_animation`` lets Sphinx Gallery render the sequence as an animation.
raster_animation = mg_ii.plot(fig=fig).get_animation()

###############################################################################
# We select a nearly square patch around solar Y = 400 arcsec.
# The animation shows how the intensity varies with wavelength.
# We crop to the Mg II k line to skip masked pixels at the edge of the window.
# We set the intensity limits because ``plot`` otherwise uses only the first image.

patch = mg_ii[:, 275:325]
mg_ii_k_line = patch.crop([SpectralCoord(279.4 * u.nm), None, None], [SpectralCoord(279.9 * u.nm), None, None])
fig = plt.figure(figsize=(6.5, 8.5))
animator = mg_ii_k_line.plot(fig=fig, plot_axes=["x", "y", None], aspect="auto", vmin=0, vmax=100)
wavelength_animation = animator.get_animation()

###############################################################################
# We plot the spectrum at raster step 8 and slit row 200.
# We read the wavelengths of the Mg window by calling
# `ndcube.NDCube.axis_world_coords` for ``"wl"`` (wavelength).

(mg_wave,) = mg_ii.axis_world_coords("wl")

fig, ax = plt.subplots()
# The array still holds the fill values (-200) that the cube masks, so we hide them as well.
ax.plot(mg_wave.to("AA"), np.where(mg_ii.mask[8, 200], np.nan, mg_ii.data[8, 200]))
ax.set_xlabel("Wavelength [Å]")
ax.set_ylabel(f"Intensity [{mg_ii.unit}]")

###############################################################################
# We use the WCS to find the wavelength pixel at the Mg II k line core (279.63 nm).
# The exposure midpoint distinguishes repeated visits to the same position.
#
# If you are unfamiliar with WCS, see the `astropy WCS <https://docs.astropy.org/en/stable/wcs/index.html>`__
# and `WCSAxes <https://docs.astropy.org/en/stable/visualization/wcsaxes/index.html>`__ documentation, and
# `ndcube's guide to coordinates <https://docs.sunpy.org/projects/ndcube/en/stable/explaining_ndcube/coordinates.html>`__.

_, position, time = mg_ii.wcs.pixel_to_world(0, 200, 8)
wcs_loc = mg_ii.wcs.world_to_pixel(SpectralCoord(279.63, unit=u.nm), position, time)
mg_index = int(np.round(wcs_loc[0]))
print(mg_index)

###############################################################################
# We return to the same patch and plot a spectroheliogram at the Mg II k line core.

# The bounds are in world axis order and ``None`` means that axis is not cropped.
mg_spec_crop = patch.crop([SpectralCoord(279.63 * u.nm), None, None])

fig = plt.figure()
ax = fig.add_subplot(111, projection=mg_spec_crop.wcs)
# Put the raster steps along x, so that longitude runs horizontally.
mg_spec_crop.plot(axes=ax, plot_axes=["x", "y"])

###############################################################################
# We compare the line core with the mean intensity from 279.4 to 279.9 nm
# using `~irispy.utils.moments.average_window`.

mg_ii_k_map = average_window(patch, [279.4, 279.9] * u.nm)

fig = plt.figure()
ax = fig.add_subplot(111, projection=mg_ii_k_map.wcs)
mg_ii_k_map.plot(axes=ax, plot_axes=["x", "y"])

###############################################################################
# We leave time unconstrained to select the spectrum at a sky position.
# If the position falls between slits, ``crop`` raises ``ValueError``.

target = SkyCoord(-320 * u.arcsec, 400 * u.arcsec, frame=position.frame)
mg_ii_cut = mg_ii.crop([None, target, None])

fig = plt.figure()
ax = fig.add_subplot(111, projection=mg_ii_cut.wcs)
mg_ii_cut.plot(axes=ax)

plt.show()

###############################################################################
# We inspect the scan metadata.

print(mg_ii.meta)

###############################################################################
# We read the midpoint of each exposure from ``time``.

print(mg_ii.time)

# sphinx_gallery_thumbnail_number = 5
