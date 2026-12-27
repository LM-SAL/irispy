"""
=============================
Compare IRIS V34 raster scans
=============================

IRIS V34 rasters scan from west to east. By default, ``irispy`` reverses the steps
to match the east-to-west order of other rasters. We compare the two orders.
"""

import matplotlib.pyplot as plt
import pooch

import astropy.units as u
from astropy.coordinates import SpectralCoord

from irispy.io import read_files

###############################################################################
# We use a cutout of `this observation <https://www.lmsal.com/hek/hcr?cmd=view-event&event-id=ivo%3A%2F%2Fsot.lmsal.com%2FVOEvent%23VOEvent_IRIS_20250328_225628_3400109360_2025-03-28T22%3A56%3A282025-03-28T22%3A56%3A28.xml>`__
# that only has the first raster scan of the Mg II k 2796 window, to keep the download small.
# The full observation is available as a `Level 2 raster tarball <https://www.lmsal.com/solarsoft/irisa/data/level2_compressed/2025/03/28/20250328_225628_3400109360/iris_l2_20250328_225628_3400109360_raster.tar.gz>`__.
#
# The observation contains eight sparse scans, each with 64 steps over 63 by 175 arcsec.

raster_filename = pooch.retrieve(
    "https://github.com/LM-SAL/irispy-data/releases/download/v1/iris_l2_20250328_225628_3400109360_cutout_raster.tar.gz",
    known_hash="56574d2e425fdf2f4e2d4343c112c3c3d85dad7e121ca0bc2fa4200d7cc8adf8",
)

###############################################################################
# We read the same window in the default order and in acquisition order.

raster = read_files(raster_filename, spectral_windows="Mg II k 2796")
raster_unflipped = read_files(raster_filename, revert_v34=True, spectral_windows="Mg II k 2796")

# Printing gives an overview of the file.
print(raster)

###############################################################################
# We select the Mg II k 2796 window with its key.

mg_ii_k = raster["Mg II k 2796"]
mg_ii_k_unflipped = raster_unflipped["Mg II k 2796"]
print(mg_ii_k)

###############################################################################
# We compare images at the Mg II k line core (279.63 nm).

# ``None`` means that axis is not cropped, and the same bound twice selects a single wavelength.
lower_corner = [SpectralCoord(279.63, unit=u.nm), None, None]

mg_spec_crop = mg_ii_k[0].crop(lower_corner, lower_corner)
mg_spec_unflipped_crop = mg_ii_k_unflipped[0].crop(lower_corner, lower_corner)

fig = plt.figure(figsize=(6, 7))
ax = fig.add_subplot(121, projection=mg_spec_crop.wcs)
ax.set_title("V34 east to west")
mg_spec_crop.plot(axes=ax, plot_axes=["x", "y"])

ax2 = fig.add_subplot(122, projection=mg_spec_unflipped_crop.wcs)
ax2.set_title("V34 west to east")
mg_spec_unflipped_crop.plot(axes=ax2, plot_axes=["x", "y"])
fig.tight_layout()

###############################################################################
# Reversing the steps also reverses their exposure times and sky coordinates.

print(f"Flipped time: {mg_ii_k.time[0, :5]}")
print("*" * 50)
print(f"Unflipped time: {mg_ii_k_unflipped.time[0, :5]}")

###############################################################################
# We use the sky position and time of one exposure to recover the same
# spectrum in both cubes. The two profiles should overlap.

_, sky, time = mg_ii_k[0].wcs.pixel_to_world(0, 20, 60)
mg_ii_k_unflipped_spectra = mg_ii_k_unflipped[0].crop([None, sky, time])
mg_ii_k_spectra = mg_ii_k[0].crop([None, sky, time])

fig = plt.figure()
ax = fig.add_subplot(111, projection=mg_ii_k_unflipped_spectra.wcs)
mg_ii_k_unflipped_spectra.plot(axes=ax, color="red", label="V34 west to east")
mg_ii_k_spectra.plot(axes=ax, color="black", label="V34 east to west", linestyle="--")
plt.legend()

plt.show()
