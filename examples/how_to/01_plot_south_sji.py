"""
================
Plot a quick SJI
================

We animate a slit-jaw image sequence and plot one frame as a SunPy map.
"""

import matplotlib.pyplot as plt

from irispy.data import sample
from irispy.io import read_sji

###############################################################################
# We start with the SJI 2832 sample file, which ``irispy.data.sample`` downloads on first use.
# To use your own data, pass the path of a Level 2 SJI file from the
# `IRIS data archive <https://www.lmsal.com/hek/hcr>`__ to ``read_sji`` instead.

sji_filename = sample.SJI_2832

sji_2832 = read_sji(sji_filename)

###############################################################################
# Printing gives an overview of the SJI dataset.

print(sji_2832)

###############################################################################
# We plot the IRIS SJI data. The axis labels and ticks can be changed through the
# `WCSAxes API <https://docs.astropy.org/en/stable/visualization/wcsaxes/index.html>`__.

# ``get_animation`` lets Sphinx Gallery render the sequence as an animation.
animation = sji_2832.plot().get_animation()
plt.title(f"IRIS SJI {sji_2832.meta['TWAVE1']:.0f} Å", pad=25)
# ``animation.save("sji_2832.mp4")`` saves it as a movie, which needs FFmpeg.

###############################################################################
# We select the first frame and convert it to a SunPy map.

sji_map = sji_2832[0].to_maps()
print(sji_map)

###############################################################################
# We plot the map with its solar coordinates.

fig = plt.figure(layout="constrained")
ax = fig.add_subplot(projection=sji_map.wcs)
sji_map.plot(axes=ax)

plt.show()
