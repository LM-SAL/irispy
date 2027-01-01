.. _irispy-tutorial-fitting:

**********************
Fitting spectral lines
**********************

You fit spectral lines with astropy.
The functions in `irispy.fitting` make starting models for IRIS lines and maps of the results:

* `~irispy.fitting.make_line_model` makes a model with a constant background and a Gaussian for each :ref:`published IRIS line <published-lines>` that you name. ``"Mg II k"`` and ``"Mg II h"`` get two Gaussians each, for their two emission peaks.
* `~irispy.fitting.estimate_starting_values` finds the background and the peak of each line in every spectrum of a cube, and starts the model there.
* `~irispy.fitting.make_fit_maps` makes maps of the fitted parameters, velocities, widths and intensities, with their uncertainties if the fit information includes the covariance.
* `~irispy.fitting.calculate_non_thermal_velocity` removes the instrumental and thermal widths from a map of the full width at half maximum of a Gaussian profile, and gives the rest as a velocity.

This page explains how to use them on the sample raster.
The gallery examples :ref:`sphx_glr_generated_gallery_analysis_01_spectral_fitting.py` and :ref:`sphx_glr_generated_gallery_analysis_07_mg_ii_two_gaussian_fitting.py` apply them to Si IV and Mg II k and plot the maps.

Fitting a cube
==============

This example fits the Si IV 1394 line in a small part of the sample raster.
The file contains one scan, which ``[0]`` selects.

.. code-block:: python

    >>> import numpy as np
    >>> import astropy.units as u
    >>> from astropy.coordinates import SpectralCoord
    >>> from astropy.modeling.fitting import TRFLSQFitter, parallel_fit_dask
    >>> import irispy.data.sample as sample_data  # doctest: +REMOTE_DATA
    >>> from irispy.io import read_raster
    >>> from irispy.fitting import make_line_model, estimate_starting_values

    >>> raster = read_raster(sample_data.RASTER_FITS, spectral_windows="Si IV 1394", uncertainty=True)  # doctest: +REMOTE_DATA
    >>> cube = raster["Si IV 1394"][0]  # doctest: +REMOTE_DATA

To name a line for `~irispy.fitting.make_line_model`, give its ion and its wavelength in Å, as in the :doc:`line catalog </line_catalog>`.
The names ``"Mg II k"`` and ``"Mg II h"`` give two Gaussians each.
The model contains only the lines that you name, so crop the cube to these lines.
The Si IV 1394 window also contains Fe II, Ni II and O IV lines, which the catalog lists.
This example crops the cube halfway between Si IV and the Ni II and O IV lines on either side:

.. code-block:: python

    >>> from irispy.lines import get_lines
    >>> lines = get_lines([1390, 1400] * u.AA, published_only=True)
    >>> print(", ".join(lines["ion"]))
    Fe II, Ni II, Si IV, O IV
    >>> ni_ii, si_iv, o_iv = lines["wavelength"][1:]
    >>> window = [(ni_ii + si_iv) / 2, (si_iv + o_iv) / 2]
    >>> cube = cube.crop([SpectralCoord(window[0]), None, None], [SpectralCoord(window[1]), None, None])  # doctest: +REMOTE_DATA
    >>> cube = cube[:, 410:470]  # doctest: +REMOTE_DATA

`~irispy.fitting.make_line_model` places a Gaussian with a standard deviation of 0.05 Å at the rest wavelength of Si IV.
`~irispy.fitting.estimate_starting_values` then finds the peak of the line in each spectrum and starts the Gaussian there.
It searches within two standard deviations of the rest wavelength, here 0.1 Å or about 20 km/s:

.. code-block:: python

    >>> model = estimate_starting_values(make_line_model(["Si IV 1394"]), cube)  # doctest: +REMOTE_DATA
    >>> model.param_names  # doctest: +REMOTE_DATA
    ('amplitude_0', 'amplitude_1', 'mean_1', 'stddev_1')

The background is component 0 and the line is component 1.
Now fit every spectrum:

.. code-block:: python

    >>> wavelength = cube.spectral_axis  # doctest: +REMOTE_DATA
    >>> good = np.isfinite(cube.data) & ~cube.mask  # doctest: +REMOTE_DATA
    >>> fitter = TRFLSQFitter()
    >>> fitted = parallel_fit_dask(
    ...     model=model,
    ...     fitter=fitter,
    ...     data=np.where(good, cube.data, 0),
    ...     data_unit=cube.unit,
    ...     weights=np.where(good, 1 / cube.uncertainty.array, 0),
    ...     world=(wavelength,),
    ...     fitting_axes=2,
    ...     fit_info=True,
    ...     fitter_kwargs={"acc": 1e-9},
    ...     scheduler="single-threaded",
    ... )  # doctest: +REMOTE_DATA
    >>> fitted.mean_1.quantity.shape  # doctest: +REMOTE_DATA
    (16, 60)

Each parameter of ``fitted`` has one value per spectrum.
``acc`` is the tolerance of the fitter.
With its default of 1e-7, some fits stop too early, as `Things to know`_ explains.
To get other results of each fit, such as ``"status"``, ``"success"`` and ``"nfev"``, use ``fitter.fit_info.get_property_as_array``.
This example uses the ``"single-threaded"`` scheduler to keep it simple. The default ``scheduler`` uses several processes, and you can also pass any other dask scheduler or a ``dask.distributed.Client``.

Maps from the fit
=================

`~irispy.fitting.make_fit_maps` turns the fitted model into a `~ndcube.NDCollection` of maps with the spatial coordinates of the cube.
Pass it the fitter that you used with ``fit_info=True``.
The parameter maps then have the 1σ uncertainties of the fit, and the uncertainties of the other maps are calculated from the covariance of the parameters.
The uncertainty is NaN for a fixed or tied parameter, for a parameter with a reported variance of 0, and for every map that is calculated from one of these:

.. code-block:: python

    >>> from irispy.fitting import make_fit_maps
    >>> maps = make_fit_maps(fitted, cube, fitter=fitter)  # doctest: +REMOTE_DATA
    >>> list(maps.keys())  # doctest: +REMOTE_DATA
    ['amplitude_0', 'amplitude_1', 'mean_1', 'stddev_1', 'velocity_1', 'fwhm_1', 'fwhm_velocity_1', 'integrated_intensity_1', 'quality', 'residual']
    >>> maps["velocity_1"].unit, maps["integrated_intensity_1"].unit  # doctest: +REMOTE_DATA
    (Unit("km / s"), Unit("Angstrom DN_IRIS_FUV"))

If a component is named after a catalog line, its velocity is relative to the rest wavelength of that line.
Each map of the component gives this wavelength as ``meta.rest_wavelength``, here that of Si IV:

.. code-block:: python

    >>> maps["velocity_1"].meta.rest_wavelength  # doctest: +REMOTE_DATA
    <Quantity 1393.76 Angstrom>

If a line component is not named after a published line, you have to pass ``rest_wavelength``.
Use a dictionary with the names of the components, such as ``rest_wavelength={"broad": si_iv}``, or a single wavelength for all lines of the model.

``"quality"`` has a `~irispy.fitting.FitQualityFlag` for each spectrum.
The flag shows if the fit failed, did not converge or stopped at a bound, and if the spectrum has masked pixels or no usable pixel.
``"residual"`` is the cube minus the fitted model, with the uncertainty and coordinates of the cube. Use it to check the fits.

Judging the fits
----------------

`~irispy.fitting.FitQualityFlag.OK` means that the fitter reported no failure, no parameter stopped at a bound and the spectrum had no masked pixels.
A fit to noise can also get this flag.

To estimate the signal-to-noise ratio of the line peak, divide the fitted amplitude by its 1σ uncertainty.

To calculate reduced chi-square, divide each residual by the uncertainty of that spectral pixel, square the result and sum over the pixels used in the fit.
Divide this sum by the number of degrees of freedom, which here is the number of fitted pixels minus the number of free parameters.
Fixed and tied parameters do not count as free parameters.

.. code-block:: python

    >>> from irispy.fitting import FitQualityFlag
    >>> snr = maps["amplitude_1"].data / maps["amplitude_1"].uncertainty.array  # doctest: +REMOTE_DATA
    >>> chi2 = np.sum(np.where(good, maps["residual"].data / cube.uncertainty.array, 0) ** 2, axis=-1)  # doctest: +REMOTE_DATA
    >>> free = [name for name in fitted.param_names if not (fitted.fixed[name] or fitted.tied[name])]  # doctest: +REMOTE_DATA
    >>> reduced_chi2 = chi2 / (good.sum(axis=-1) - len(free))  # doctest: +REMOTE_DATA
    >>> converged = maps["quality"].data == FitQualityFlag.OK  # doctest: +REMOTE_DATA
    >>> f"{round(converged.mean(), 1):.0%}", bool(np.nanmedian(snr[converged]) < 1)  # doctest: +REMOTE_DATA
    ('70%', True)

About 70% of the 960 spectra pass the quality check, but the median signal-to-noise ratio for those fits is below 1.
A fitted Gaussian far outside the window, or a very narrow one between two pixels, adds nothing to any pixel, so the fit cannot measure its parameters.
Their uncertainties and ``snr`` are then NaN, and a condition such as ``snr > 3`` leaves the spectrum out.
For a line much narrower than one pixel, the uncertainty of the amplitude can also be far too small, so check the width of the line too.

A reduced chi-square near 1 means the residuals are consistent with the estimated uncertainties.
A fit to noise can also meet this criterion.
Values well above 1 point to a profile that the model does not describe, such as a blend or a second component, or to uncertainties that are too small.
Values well below 1 mean that the uncertainties are larger than the scatter of the data.

Fitting the mean spectrum of a region
=====================================

If a line is too faint to fit in individual spectra, fit the mean spectrum of a region first.
Then use the result to start the individual fits.
The IDL routines ``iris_sum_spec`` and ``dgf_1lp`` also use the mean spectrum of a region.
This example averages over the entire raster.

Cosmic-ray hits remain in Level 2 data and can bias the mean.
Before averaging, remove them with `~irispy.cosmic_rays.remove_cosmic_rays`, which requires the ``cosmic-rays`` extra (see :ref:`irispy-install-extras`).
The mean at each wavelength is over the :math:`n` finite, unmasked values.
Its uncertainty is :math:`\sqrt{\sum \sigma^2} / n`.

.. code-block:: python

    >>> from irispy.cosmic_rays import remove_cosmic_rays
    >>> region = raster["Si IV 1394"][0].crop([SpectralCoord(window[0]), None, None], [SpectralCoord(window[1]), None, None])  # doctest: +REMOTE_DATA
    >>> region = remove_cosmic_rays(region)  # doctest: +REMOTE_DATA
    >>> usable = np.isfinite(region.data) & ~region.mask  # doctest: +REMOTE_DATA
    >>> spectra = np.ma.masked_array(region.data, ~usable)  # doctest: +REMOTE_DATA
    >>> sigma = np.ma.masked_array(region.uncertainty.array, ~usable)  # doctest: +REMOTE_DATA
    >>> spectrum = spectra.mean(axis=(0, 1))  # doctest: +REMOTE_DATA
    >>> spectrum_error = np.sqrt(np.sum(sigma**2, axis=(0, 1))) / spectra.count(axis=(0, 1))  # doctest: +REMOTE_DATA

Fit the same model to it, with the peak of the mean spectrum as the starting amplitude:

.. code-block:: python

    >>> mean_model = make_line_model(["Si IV 1394"])
    >>> mean_model.amplitude_1 = spectrum.max()  # doctest: +REMOTE_DATA
    >>> mean_fit = TRFLSQFitter()(mean_model, wavelength, spectrum * region.unit, weights=1 / spectrum_error)  # doctest: +REMOTE_DATA
    >>> print(f"{mean_fit.stddev_1.quantity:.2f}")  # doctest: +REMOTE_DATA
    0.09 Angstrom

Now remove the cosmic rays from the cube as well, and pass this fit to `~irispy.fitting.estimate_starting_values`.
It estimates the background and the peak of each spectrum, and keeps the widths, fixed parameters and ties of the fit.
These spectra are too faint to fit every parameter, so fix the width to that of the mean spectrum.
This width can be larger than that of a single spectrum, because the mean combines spectra with different Doppler shifts:

.. code-block:: python

    >>> mean_fit.stddev_1.fixed = True  # doctest: +REMOTE_DATA
    >>> clean_cube = remove_cosmic_rays(cube)  # doctest: +REMOTE_DATA
    >>> clean_good = np.isfinite(clean_cube.data) & ~clean_cube.mask  # doctest: +REMOTE_DATA
    >>> cube_fit = parallel_fit_dask(
    ...     model=estimate_starting_values(mean_fit, clean_cube),
    ...     fitter=TRFLSQFitter(),
    ...     data=np.where(clean_good, clean_cube.data, 0),
    ...     data_unit=clean_cube.unit,
    ...     weights=np.where(clean_good, 1 / clean_cube.uncertainty.array, 0),
    ...     world=(wavelength,),
    ...     fitting_axes=2,
    ...     fitter_kwargs={"acc": 1e-9},
    ...     scheduler="single-threaded",
    ... )  # doctest: +REMOTE_DATA
    >>> cube_fit.amplitude_1.shape  # doctest: +REMOTE_DATA
    (16, 60)

Even with a fixed width, about half of the fitted amplitudes are consistent with zero within 1σ.
To map a line this faint, average neighboring spectra first, as in the Si IV gallery example.

Non-thermal velocities
======================

A fitted width also includes the instrumental and thermal widths of the line.
`~irispy.fitting.calculate_non_thermal_velocity` subtracts both in quadrature from a ``fwhm_<n>`` map of `~irispy.fitting.make_fit_maps`.
The instrumental width is the spectral resolution of the passband. For spectra summed in wavelength, pass ``instrumental_fwhm``.

The thermal width is calculated from the mass of the ion and its temperature of maximum abundance in the line catalog.
For Si IV this is log T = 4.9, from CHIANTI's ionization equilibrium :cite:p:`dere2023`.
Pass ``temperature`` to use another value, or if the catalog has none for the ion, such as O I.

Use only Gaussian widths, because subtraction in quadrature is not correct for Lorentzian or Moffat profiles.

.. code-block:: python

    >>> from irispy.fitting import calculate_non_thermal_velocity
    >>> non_thermal = calculate_non_thermal_velocity(maps["fwhm_1"], si_iv, ion="Si IV")  # doctest: +REMOTE_DATA
    >>> non_thermal.unit  # doctest: +REMOTE_DATA
    Unit("km / s")

The velocity is masked where the width is masked or missing, and where the line is narrower than its instrumental and thermal widths combined.
To find these narrow lines, use ``non_thermal.mask & ~maps["fwhm_1"].mask & np.isfinite(maps["fwhm_1"].data)``.

Things to know
==============

* **One value per parameter**
  Build a model with one value per parameter, and use `~irispy.fitting.estimate_starting_values` to get the values for each spectrum.
  If you build a compound model with array parameters, every fit gives NaN without an error (`astropy#20554 <https://github.com/astropy/astropy/issues/20554>`__).
* **Pass the wavelengths in Å**
  The starting models are in Å, and so is ``cube.spectral_axis``, but the WCS of the cube uses nm.
  Pass ``world=(cube.spectral_axis,)``, as above, instead of the cube or its WCS.

  With wavelengths in another unit, astropy converts the parameters of the model but not their bounds.
  If this puts a parameter outside its bounds, as for the line centers of Mg II k, every fit gives NaN and `~irispy.fitting.make_fit_maps` raises a `ValueError`.
  Without bounds, `~astropy.modeling.fitting.TRFLSQFitter` can stop before the line center and width converge, because it does not rescale the parameters.
* **Masked and missing pixels**
  By default, the fitters do not accept NaN, so replace bad pixels with any number and give them zero weight, as above.
  `~irispy.fitting.make_fit_maps` uses the flag `~irispy.fitting.FitQualityFlag.NO_FIT` for a spectrum whose fit raised an error, and for one in which every pixel is masked or not finite.

  In the results of astropy, a fit with an error has NaN parameters and a zero covariance.
  A spectrum with only masked pixels keeps its starting values, and one with only NaN makes ``fit_info.get_property_as_array`` fail.
  To find out why a fit failed, pass ``diagnostics="error"`` and a ``diagnostics_path``, and astropy writes each error to that folder.
* **Uncertainties**
  With weights of 1/σ, the uncertainties of the maps are calculated from the uncertainties of the cube, so they are only as accurate as those.
  Without weights, astropy scales the covariance of the parameters by the variance of the residuals, as `scipy.optimize.curve_fit` does with ``absolute_sigma=False``.
* **A weighted fit puts the background slightly too low**
  ``irispy`` calculates the uncertainty of each pixel from its measured counts.
  A pixel in which noise increased the counts therefore has a larger uncertainty, and less weight in the fit, than one in which noise decreased them.
  As a result, the fitted background is too low, by about 0.1 DN in the FUV and 0.04 DN in the NUV when the true background is close to zero.

  The fitted line is hardly affected.
  Fitting again, as described next, changes its amplitude and intensity by about 1% on average for a line with a signal-to-noise ratio of 5, and by less for brighter lines.

  If you need the background level itself, fit a second time.
  Start from ``fitted``, and calculate the uncertainty from the fitted model instead of the data.
  The model is ``cube.data - maps["residual"].data``.
  Pass the model, the readout noise of the detector and ``cube.unit`` to `~irispy.calibration.calculate_uncertainty`.
  Here the readout noise is ``READOUT_NOISE["FUV"]``, from `~irispy.constants.READOUT_NOISE`.
  This works only for a cube in DN.
  If you averaged n pixels with ``rebin``, divide the result by √n.
* **Bounds**
  `~astropy.modeling.fitting.TRFLSQFitter` keeps the parameters within their bounds.
  `~astropy.modeling.fitting.LMLSQFitter` is faster, but it can return parameters outside their bounds, such as a negative width.
  Astropy has deprecated it for models with bounds, which includes every model with a Gaussian.
* **A fit can stop too early**
  The tolerance of `~astropy.modeling.fitting.TRFLSQFitter` is relative to the largest parameter, usually the wavelength.
  Its default of 1e-7 is too coarse for the width and the amplitude, so the fitter can report success before it reaches the best fit.
  In five observations, this happened in 1 to 4% of the spectra, depending on the line, and almost never with ``fitter_kwargs={"acc": 1e-9}``.
  With this tolerance, more fits reach the limit of 100 steps and get the flag `~irispy.fitting.FitQualityFlag.NOT_CONVERGED`.
  To continue them, call `~astropy.modeling.fitting.parallel_fit_dask` again with ``model=fitted``. In the same observations, almost half of them then converged.
* **Faint lines**
  If a line is not much brighter than the noise, its fitted parameters are uncertain even with good starting values.
  Average pairs of slit rows in each exposure with ``cube.rebin((1, 2, 1))``.
  Trim the slit to an even number of rows first, as in the gallery examples.
* **Two Gaussians can swap**
  With `~irispy.fitting.make_line_model` and `~irispy.fitting.estimate_starting_values`, the k2v Gaussian starts at the blue peak and the k2r one at the red peak, but both may move anywhere within 40 km/s of the rest wavelength.
  The fitted k2v Gaussian can therefore end up at the red peak, and the k2r Gaussian at the blue one.
  Sort the components by velocity before you combine their maps, as in the :ref:`Mg II k gallery example <sphx_glr_generated_gallery_analysis_07_mg_ii_two_gaussian_fitting.py>`.
* **Several components**
  `~irispy.fitting.make_line_model` uses one Gaussian for every line except ``"Mg II k"`` and ``"Mg II h"``.
  Some spectra need more components for each line, such as a narrow and a broad Gaussian with the same centroid in active-region loops :cite:p:`dudik2017`, a static and a redshifted component in flare ribbons :cite:p:`yu2020`, and components tens of km/s from the line center in UV bursts :cite:p:`peter2014,young2018`.
  Build such a model with astropy and pass it to `~irispy.fitting.estimate_starting_values`.
* **Other line profiles**
  `~irispy.fitting.estimate_starting_values` accepts any profile that has its peak at a parameter called ``mean`` or ``x_0`` and one height parameter, called ``amplitude`` or ``amplitude_L``.
  `~irispy.fitting.make_fit_maps` gives the parameters and the velocity for all these profiles, but the width and the integrated intensity only for Gaussian, Lorentzian and Moffat lines.
* **Lines with broad wings**
  If a Gaussian underestimates the wings of a spectral line, try `~astropy.modeling.functional_models.Moffat1D` or `~astropy.modeling.functional_models.Voigt1D`.
  The :ref:`Si IV example <sphx_glr_generated_gallery_analysis_01_spectral_fitting.py>` compares the profiles for one spectrum.
  Bound both widths of a Voigt profile above zero, as in the example, because its fit fails at a width of zero.
  Include enough of the wings to distinguish them from the background.
  If you know the background, fix it to help constrain the wing shape (``alpha``) and integrated intensity.

  A Moffat profile has a full width at half maximum for :math:`\alpha > 0`, but its integrated intensity is finite only for :math:`\alpha > 1/2`.
  For the κ profile in :cite:t:`dudik2017`, set :math:`\alpha = \kappa > 3/2` and :math:`\gamma^2 = 2(\kappa - 3/2)w_\kappa^2`, where :math:`w_\kappa` is the characteristic width.
