"""
========================================================
Fit spectral models to spectra - double Gaussian fitting
========================================================

We fit two Gaussians to the Mg II k line core with `~irispy.fitting.make_line_model`.
We map their combined integrated intensity, the intensity asymmetry and the peak separation.

:ref:`irispy-tutorial-fitting` explains the fitting call and what to watch out for, and
:ref:`sphx_glr_generated_gallery_analysis_01_spectral_fitting.py` fits a single Gaussian to Si IV 1403.
For a model-independent alternative, the spectral moments, see
:ref:`sphx_glr_generated_gallery_analysis_04_spectral_moments.py`.
"""

import matplotlib.pyplot as plt
import numpy as np
import pooch

import astropy.units as u
from astropy.coordinates import SkyCoord, SpectralCoord
from astropy.modeling.fitting import TRFLSQFitter, parallel_fit_dask

from irispy.fitting import FitQualityFlag, estimate_starting_values, make_fit_maps, make_line_model
from irispy.io import read_raster
from irispy.spectrograph import SGCube

###############################################################################
# We use a cutout of `this observation <https://www.lmsal.com/hek/hcr?cmd=view-event&event-id=ivo%3A%2F%2Fsot.lmsal.com%2FVOEvent%23VOEvent_IRIS_20180102_153155_3610108077_2018-01-02T15%3A31%3A552018-01-02T15%3A31%3A55.xml>`__
# that only has the Si IV 1403 and Mg II k 2796 windows, to keep the download small.
# The full observation is available as a `Level 2 raster tarball <https://www.lmsal.com/solarsoft/irisa/data/level2_compressed/2018/01/02/20180102_153155_3610108077/iris_l2_20180102_153155_3610108077_raster.tar.gz>`__.

raster_filename = pooch.retrieve(
    "https://github.com/LM-SAL/irispy-data/releases/download/v1/iris_l2_20180102_153155_3610108077_cutout_raster.tar.gz",
    known_hash="ff80e6a7900d4d5e1716a6415db25d40b6058f3523184b549c7e0d9928c0b68b",
)

###############################################################################
# We read only the Mg II k window, with its uncertainties to weight the fit,
# and select the one complete scan.

raster = read_raster(raster_filename, spectral_windows="Mg II k 2796", uncertainty=True)
mg_ii_k = raster["Mg II k 2796"][0]

###############################################################################
# We select a small region and fit only the line core, as the model does not describe
# the extended wings or the nearby Mg II triplet.

iris_frame = mg_ii_k.wcs.pixel_to_world(0, 0, 0)[1].frame
top_left = [None, SkyCoord(-350 * u.arcsec, 310 * u.arcsec, frame=iris_frame), None]
bottom_right = [None, SkyCoord(-290 * u.arcsec, 260 * u.arcsec, frame=iris_frame), None]
mg_ii_k = mg_ii_k.crop(top_left, bottom_right)

lower_corner = [SpectralCoord(279.40, unit=u.nm), None, None]
upper_corner = [SpectralCoord(279.80, unit=u.nm), None, None]
mg_ii_k = mg_ii_k.crop(lower_corner, upper_corner)
# We average pairs of slit rows within each exposure, dropping any unpaired row.
n_rows = mg_ii_k.shape[1] // 2 * 2
mg_ii_k = mg_ii_k[:, :n_rows].rebin((1, 2, 1))

###############################################################################
# For Mg II k, `~irispy.fitting.make_line_model` gives two Gaussians. One starts 0.15 Å
# blueward of the rest wavelength, for the k2v peak, and the other 0.15 Å redward of it, for
# the k2r peak. Their centers must stay within 40 km/s of the rest wavelength and their
# amplitudes cannot be negative. We set the starting values for every spectrum and fit all
# of them, as :ref:`irispy-tutorial-fitting` explains.

model = estimate_starting_values(make_line_model(["Mg II k"]), mg_ii_k)
wavelength = mg_ii_k.spectral_axis
good = np.isfinite(mg_ii_k.data) & ~mg_ii_k.mask
sigma = mg_ii_k.uncertainty.array
fitter = TRFLSQFitter()
mg_ii_model_fit = parallel_fit_dask(
    model=model,
    fitter=fitter,
    data=np.where(good, mg_ii_k.data, 0),
    data_unit=mg_ii_k.unit,
    weights=np.divide(1, sigma, out=np.zeros_like(sigma), where=good),
    world=(wavelength,),
    fitting_axes=2,
    fit_info=True,
    fitter_kwargs={"acc": 1e-9},
    scheduler="single-threaded",
)

###############################################################################
# We compare the starting and the fitted model for one spectrum.

# Each parameter of the models is a map, so we add two axes to the wavelengths before we evaluate them.
step, slit = (n // 2 for n in model.mean_1.shape)
plt.figure()
ax = mg_ii_k[step, slit].plot(label="Spectrum")
ax.plot(model(wavelength[:, np.newaxis, np.newaxis])[:, step, slit], label="Starting model")
ax.plot(mg_ii_model_fit(wavelength[:, np.newaxis, np.newaxis])[:, step, slit], linestyle="--", label="Fitted model")
ax.set_title("Mg II k profile")
plt.legend()

###############################################################################
# We compare the integrated intensities of the blue and red components.
# A positive asymmetry means the blue component is stronger.
# The peak separation and asymmetry are related to the Mg II k diagnostics
# of :cite:t:`leenaarts2013`, who use peak intensities.

# ``meta.rest_wavelength`` holds the Mg II k rest wavelength from the line catalog.

mg_ii_core = mg_ii_k.meta.rest_wavelength
line_core = mg_ii_k.crop([SpectralCoord(mg_ii_core), None, None])

# We turn the fit into maps, with Doppler velocities relative to the Mg II k rest wavelength.
maps = make_fit_maps(mg_ii_model_fit, mg_ii_k, fitter=fitter)
intensities = maps["integrated_intensity_1"].data, maps["integrated_intensity_2"].data
velocities = maps["velocity_1"].data, maps["velocity_2"].data
# The blue component is the one at the lower velocity.
swapped = velocities[0] > velocities[1]
blue_intensity, red_intensity = (
    np.where(swapped, intensities[1], intensities[0]),
    np.where(swapped, intensities[0], intensities[1]),
)
# We keep only the fits flagged OK.
valid = maps["quality"].data == FitQualityFlag.OK
total_intensity = np.where(valid, blue_intensity + red_intensity, np.nan)
asymmetry = np.where(valid, (blue_intensity - red_intensity) / total_intensity, np.nan)
component_separation = np.where(valid, np.abs(velocities[1] - velocities[0]), np.nan)

# We use the coordinates and metadata of a fitted map for our own maps.
template = maps["integrated_intensity_1"]
fig, ax_dict = plt.subplot_mosaic(
    [["fov", "total_intensity"], ["asymmetry", "separation"]],
    subplot_kw={"projection": line_core.wcs},
    figsize=(12, 10),
)

line_core_max = np.nanpercentile(line_core.data, 99.99)
line_core.plot(axes=ax_dict["fov"], plot_axes=["x", "y"], vmin=0, vmax=line_core_max)
ax_dict["fov"].set_title("Mg II k core")
fig.colorbar(ax_dict["fov"].images[0], ax=ax_dict["fov"], label="Intensity [DN]", shrink=0.8)

for key, data, title, label, symmetric in [
    (
        "total_intensity",
        total_intensity,
        "Integrated intensity",
        f"Integrated intensity [{maps['integrated_intensity_1'].unit}]",
        False,
    ),
    # We reverse the colors, so that pixels with a stronger blue component are blue.
    ("asymmetry", asymmetry, "Blue-red intensity asymmetry", "(blue - red) / (blue + red)", True),
    ("separation", component_separation, "Peak separation", "Peak separation [km / s]", False),
]:
    limit = np.nanpercentile(np.abs(data), 99.99)
    SGCube(data, template.wcs, meta=template.meta).plot(
        axes=ax_dict[key],
        plot_axes=["x", "y"],
        cmap="coolwarm_r" if symmetric else None,
        vmin=-limit if symmetric else 0,
        vmax=limit,
    )
    fig.colorbar(ax_dict[key].images[0], ax=ax_dict[key], label=label, extend="both" if symmetric else "neither")
    ax_dict[key].set_title(title)

for ax in ax_dict.values():
    for coord, side in ((ax.coords["latitude"], "l"), (ax.coords["longitude"], "b")):
        coord.set_ticklabel(exclude_overlapping=True, fontsize=8)
        coord.set_ticks_position(side)
        coord.set_ticklabel_position(side)
        coord.set_axislabel_position(side)
fig.tight_layout()

plt.show()

# sphinx_gallery_thumbnail_number = 2
