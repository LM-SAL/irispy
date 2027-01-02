"""
==============================
Fit spectral models to spectra
==============================

We use `~irispy.fitting.make_line_model` to build a Gaussian model for Si IV 1403.
We fit each spectrum and map the integrated intensity, Doppler velocity, width and non-thermal velocity.
We then compare Gaussian, Moffat and Voigt fits to one spectrum with broad wings.

:ref:`irispy-tutorial-fitting` explains the fitting call and what to watch out for.
For a model-independent alternative, the spectral moments, see
:ref:`sphx_glr_generated_gallery_analysis_04_spectral_moments.py`.

For a similar example with a double Gaussian fit to the Mg II k line,
see :ref:`sphx_glr_generated_gallery_analysis_07_mg_ii_two_gaussian_fitting.py`.
"""

import matplotlib.pyplot as plt
import numpy as np
import pooch

import astropy.units as u
from astropy.coordinates import SkyCoord, SpectralCoord
from astropy.modeling import models
from astropy.modeling.fitting import TRFLSQFitter, parallel_fit_dask

from irispy.fitting import calculate_non_thermal_velocity, estimate_starting_values, make_fit_maps, make_line_model
from irispy.io import read_raster
from irispy.lines import get_lines

###############################################################################
# We use a cutout of `this observation <https://www.lmsal.com/hek/hcr?cmd=view-event&event-id=ivo%3A%2F%2Fsot.lmsal.com%2FVOEvent%23VOEvent_IRIS_20180102_153155_3610108077_2018-01-02T15%3A31%3A552018-01-02T15%3A31%3A55.xml>`__
# that only has the Si IV 1403 and Mg II k 2796 windows, to keep the download small.
# The full observation is available as a `Level 2 raster tarball <https://www.lmsal.com/solarsoft/irisa/data/level2_compressed/2018/01/02/20180102_153155_3610108077/iris_l2_20180102_153155_3610108077_raster.tar.gz>`__.

raster_filename = pooch.retrieve(
    "https://github.com/LM-SAL/irispy-data/releases/download/v1/iris_l2_20180102_153155_3610108077_cutout_raster.tar.gz",
    known_hash="ff80e6a7900d4d5e1716a6415db25d40b6058f3523184b549c7e0d9928c0b68b",
)

###############################################################################
# We read only the Si IV 1403 window, with its uncertainties to weight the fit,
# and select the one complete scan.

raster = read_raster(raster_filename, spectral_windows="Si IV 1403", uncertainty=True)
si_iv_1403 = raster["Si IV 1403"][0]

###############################################################################
# We crop the scan to a sky region and keep all wavelengths.

iris_frame = si_iv_1403.celestial_frame
top_left = [None, SkyCoord(-360 * u.arcsec, 310 * u.arcsec, frame=iris_frame), None]
bottom_right = [None, SkyCoord(-290 * u.arcsec, 260 * u.arcsec, frame=iris_frame), None]
si_iv_1403 = si_iv_1403.crop(top_left, bottom_right)
# We average adjacent slit rows in each exposure to improve the signal-to-noise ratio.
# We start on an even detector row so the row pairs stay aligned after cropping.
first_row = si_iv_1403.meta["slit row"][0] % 2
si_iv_1403 = si_iv_1403[:, first_row:]
n_rows = si_iv_1403.shape[1] // 2 * 2
si_iv_1403 = si_iv_1403[:, :n_rows].rebin((1, 2, 1))

###############################################################################
# We crop the window halfway to the O IV lines on either side of Si IV. The line catalog
# gives their wavelengths, and ``meta.rest_wavelength`` is its wavelength for Si IV.

si_iv_core = si_iv_1403.meta.rest_wavelength
lines = get_lines([1401, 1405] * u.AA, published_only=True)
blue, red = lines["wavelength"][lines["ion"] == "O IV"]
lower_corner = [SpectralCoord((blue + si_iv_core) / 2), None, None]
upper_corner = [SpectralCoord((si_iv_core + red) / 2), None, None]
si_iv_1403 = si_iv_1403.crop(lower_corner, upper_corner)

###############################################################################
# We also get an image of the whole region at the line core.

si_iv_spec_crop = si_iv_1403.crop([SpectralCoord(si_iv_core), None, None])

###############################################################################
# We set the starting values of a Gaussian at Si IV for every spectrum and fit all of
# them, as :ref:`irispy-tutorial-fitting` explains.

model = estimate_starting_values(make_line_model(["Si IV 1403"]), si_iv_1403)
wavelength = si_iv_1403.spectral_axis
good = np.isfinite(si_iv_1403.data) & ~si_iv_1403.mask
sigma = si_iv_1403.uncertainty.array
fitter = TRFLSQFitter()
iris_model_fit = parallel_fit_dask(
    model=model,
    fitter=fitter,
    data=np.where(good, si_iv_1403.data, 0),
    data_unit=si_iv_1403.unit,
    weights=np.divide(1, sigma, out=np.zeros_like(sigma), where=good),
    world=(wavelength,),
    fitting_axes=2,
    fit_info=True,
    fitter_kwargs={"acc": 1e-9},
    scheduler="single-threaded",
)

###############################################################################
# We turn the fit into maps, with Doppler velocities relative to the Si IV rest wavelength.

maps = make_fit_maps(iris_model_fit, si_iv_1403, fitter=fitter)
print(list(maps.keys()))

###############################################################################
# We compare the starting and fitted models for a bright spectrum, the one at the
# 99th percentile of integrated intensity.

intensity = maps["integrated_intensity_1"].data
# Each parameter of the models is a map, so we add two axes to the wavelengths before we evaluate them.
bright = np.nanpercentile(intensity, 99)
step, slit = np.unravel_index(np.nanargmin(np.abs(intensity - bright)), intensity.shape)
plt.figure()
ax = si_iv_1403[step, slit].plot(label="Spectrum")
ax.plot(model(wavelength[:, np.newaxis, np.newaxis])[:, step, slit], label="Starting model")
ax.plot(iris_model_fit(wavelength[:, np.newaxis, np.newaxis])[:, step, slit], linestyle="--", label="Fitted model")
ax.set_title("Si IV 1403 profile")
plt.legend()

###############################################################################
# We plot the intensity, Doppler shift and width maps next to the line-core image.
# The vertical gap marks step 77, where every pixel in the crop is masked.

fig, ax_dict = plt.subplot_mosaic(
    [["fov", "intensity"], ["velocity", "width"]],
    subplot_kw={"projection": si_iv_spec_crop.wcs},
    figsize=(12, 10),
)

si_iv_spec_crop.plot(axes=ax_dict["fov"], plot_axes=["x", "y"], vmin=0, vmax=200)
ax_dict["fov"].set_title(f"Si IV {si_iv_core.to_value(u.AA)} Å")
fig.colorbar(ax_dict["fov"].images[0], ax=ax_dict["fov"], label="Intensity [DN]", shrink=0.8)

for key, name, label, symmetric in [
    ("intensity", "integrated_intensity_1", "Integrated intensity", False),
    ("velocity", "velocity_1", "Doppler shift", True),
    ("width", "fwhm_velocity_1", "Line width (FWHM)", False),
]:
    limit = np.nanpercentile(np.abs(maps[name].data), 95)
    maps[name].plot(
        axes=ax_dict[key],
        plot_axes=["x", "y"],
        cmap="coolwarm" if symmetric else None,
        vmin=-limit if symmetric else 0,
        vmax=limit,
    )
    cbar = fig.colorbar(ax_dict[key].images[0], ax=ax_dict[key], extend="both" if symmetric else "max")
    cbar.set_label(label=f"{label} [{maps[name].unit.to_string()}]", fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    ax_dict[key].set_title(label)


def label_axes(ax):
    for coord, side in ((ax.coords["latitude"], "l"), (ax.coords["longitude"], "b")):
        coord.set_ticklabel(exclude_overlapping=True, fontsize=8)
        coord.set_ticks_position(side)
        coord.set_ticklabel_position(side)
        coord.set_axislabel_position(side)


for ax in ax_dict.values():
    label_axes(ax)
fig.tight_layout()

###############################################################################
# We calculate the non-thermal velocity from the fitted width, as :ref:`irispy-tutorial-fitting`
# explains. The thermal width is calculated at log T = 4.9, where Si IV peaks in
# CHIANTI's ionization equilibrium :cite:p:`dere2023`.

non_thermal = calculate_non_thermal_velocity(maps["fwhm_1"], si_iv_core, ion="Si IV")

fig = plt.figure()
ax = fig.add_subplot(projection=non_thermal.wcs)
non_thermal.plot(axes=ax, plot_axes=["x", "y"], vmin=0, vmax=np.nanpercentile(non_thermal.data, 95))
fig.colorbar(ax.images[0], ax=ax, extend="max", label=f"Non-thermal velocity [{non_thermal.unit.to_string()}]")
ax.set_title("Si IV non-thermal velocity")
label_axes(ax)

###############################################################################
# Compare line profiles
# ---------------------
#
# We select a bright spectrum where the Gaussian underestimates the intensity in both wings.
# We also fit a `~astropy.modeling.functional_models.Moffat1D` and a
# `~astropy.modeling.functional_models.Voigt1D` with the same weights and a free constant background.
# `~irispy.fitting.estimate_starting_values` also works for these profiles.
# We start their widths from the full width at half maximum (FWHM) of the fitted Gaussian.
# A Voigt fit can fail at a width of zero, so we keep both of its widths above zero.

pixel = (92, 36)
spectrum = si_iv_1403[pixel]
sigma = spectrum.uncertainty.array
center = si_iv_core.to_value(u.AA)
fwhm = maps["fwhm_1"].data[pixel]
bounds = {"fwhm_L": (1e-4, None), "fwhm_G": (1e-4, None)}
# We recover the Gaussian fit by subtracting its residuals from the data.
predictions = {"Gaussian": spectrum.data - maps["residual"].data[pixel]}
for name, profile in {
    "Moffat": models.Moffat1D(x_0=center, gamma=fwhm / 2, alpha=1),
    "Voigt": models.Voigt1D(x_0=center, fwhm_L=fwhm / 2, fwhm_G=fwhm / 2, bounds=bounds),
}.items():
    start = estimate_starting_values(models.Const1D() + profile, spectrum)
    fit = fitter(start, wavelength, spectrum.data * spectrum.unit, weights=1 / sigma)
    predictions[name] = fit(wavelength).to_value(spectrum.unit)

###############################################################################
# We calculate the reduced chi-square from all 73 valid wavelength pixels.
# Including the background, the Gaussian has four free parameters and the others have five.

fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
ax.errorbar(wavelength.value, spectrum.data, yerr=sigma, fmt=".", color="black", label="Si IV 1403")
for name, prediction in predictions.items():
    n_params = 4 if name == "Gaussian" else 5
    residual = (spectrum.data - prediction) / sigma
    reduced_chi2 = np.sum(residual**2) / (residual.size - n_params)
    ax.plot(wavelength.value, prediction, label=rf"{name} ($\chi^2_\nu = {reduced_chi2:.2f}$)")

ax.set(xlabel="Wavelength [Å]", ylabel="Intensity [DN]")
ax.legend()
plt.show()

###############################################################################
# The Moffat and Voigt profiles fit both wings better, though they still underestimate
# the intensity in part of the blue wing.
# The Voigt fit ends with its Gaussian width at the lower bound, so its curve is in effect a Lorentzian.

# sphinx_gallery_thumbnail_number = 2
