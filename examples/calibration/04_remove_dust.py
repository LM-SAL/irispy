"""
======================================
Fix the dust pixels in slit-jaw images
======================================

Dust on the slit-jaw detectors darkens the same detector pixels in every image. The IRIS
pipeline sets these pixels to zero.
We replace them with values from other images or nearby pixels and show the difference.
"""

import matplotlib.pyplot as plt
import numpy as np

from irispy.data import sample
from irispy.dust import calculate_dust_mask, remove_dust
from irispy.io import read_sji

###############################################################################
# We start with the SJI 2832 sample file, which ``irispy.data.sample`` downloads on first use.
# To use your own data, pass the path of a Level 2 SJI file from the
# `IRIS data archive <https://www.lmsal.com/hek/hcr>`__ to ``read_sji`` instead.

sji_2832 = read_sji(sample.SJI_2832)

###############################################################################
# `~irispy.dust.remove_dust` knows where the dust is for each passband.
# It replaces those pixels with the values of the neighboring images or,
# when the dust covers them too, with a local median.

clean_2832 = remove_dust(sji_2832)

###############################################################################
# ``max_frame_distance`` sets how many images before and after to use, and ``spatial_box`` sets the width of the
# local median in pixels. In a sit-and-stare, the dust covers the same spot in every image, so the local median
# fills nearly all of it. The default box of 3 pixels follows small features better than a larger one. In faint
# images, a larger box, such as ``remove_dust(cube, spatial_box=5)``, is less affected by the noise.

###############################################################################
# To only mask the dust pixels and keep their values, use
# ``sji_2832.mask | calculate_dust_mask(sji_2832)`` as the cube's mask.

dust_mask = calculate_dust_mask(sji_2832)
print(f"{dust_mask[0].sum()} dust pixels in the first image")

###############################################################################
# Finally, we cut out a dust streak in the first image, compare it before and after,
# and show what changed.

original = sji_2832[0, 95:170, 350:430]
cleaned = clean_2832[0, 95:170, 350:430]
difference = cleaned - original.data * original.unit
limit = np.nanmax(np.abs(difference.data))
# We take the limits for both images from the cleaned one, so that the dust pixels do not affect them.
vmin, vmax = np.nanpercentile(cleaned.data, [1, 99])

fig = plt.figure(figsize=(14, 5), layout="constrained")

ax0 = fig.add_subplot(131, projection=original.wcs)
original.plot(axes=ax0, vmin=vmin, vmax=vmax)
ax0.set_title("Original")

ax1 = fig.add_subplot(132, projection=cleaned.wcs)
cleaned.plot(axes=ax1, vmin=vmin, vmax=vmax)
ax1.set_title("Dust removed")

ax2 = fig.add_subplot(133, projection=difference.wcs)
difference.plot(axes=ax2, cmap="RdBu_r", vmin=-limit, vmax=limit)
ax2.set_title("Difference")
fig.colorbar(ax2.images[0], ax=ax2, label=str(difference.unit))

for ax in (ax1, ax2):
    ax.coords[1].set_ticklabel_visible(False)
    ax.coords[1].set_axislabel("")

plt.show()
