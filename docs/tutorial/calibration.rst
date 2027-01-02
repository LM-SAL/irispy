.. _irispy-tutorial-calibration:

********************************
Calibration of IRIS observations
********************************

Wavelength calibration
======================

The wavelengths of Level 2 data are calibrated automatically.
The calibration is accurate to only a few pixels, so check it yourself.
For an accurate calibration, use narrow lines of neutral atoms, such as Ni I 2799.474 Å in the NUV and O I 1355.60 Å in the FUV.
These and all Level 2 wavelengths are in vacuum.

.. note::

   The IRIS automatic wavelength calibration is based on these lines averaged over the *entire slit*.
   The slit may cover regions of significant line-of-sight flows, such as flux emergence in active regions, so these lines may not be at the rest wavelengths that the automatic calibration assumes.
   In such cases, calibrate the wavelengths manually, avoiding such regions under the slit.

IRIS Technical Note 20 :cite:p:`itn20` discusses in detail the wavelength calibration steps for IRIS and how to use them on data.
`~irispy.wavelength_drift.calculate_wavelength_drift` measures how the NUV and FUV wavelength scales drift during an observation.
The :ref:`Mg II Dopplergram example <sphx_glr_generated_gallery_analysis_02_mg_ii_dopplergrams.py>` measures this drift and corrects a raster with it.

`~irispy.wavelength_drift.remove_wavelength_drift` interpolates the spectra of every exposure to the same wavelengths, which makes narrow lines slightly wider.
To measure lines, fit the original raster and add the drift to the fitted centers.

Radiometric calibration
=======================

IRIS Level 2 files store the detector signal in data numbers (DN).
For spectra, radiometric calibration converts DN to spectral radiance in erg s\ :sup:`-1` sr\ :sup:`-1` cm\ :sup:`-2` Å\ :sup:`-1`.
Use ``get_response`` to get the instrument response for the time of the observation.

.. code-block:: python

   >>> from irispy.response import get_response

   >>> response = get_response(observation_time="2020-01-01T00:00:00")

``observation_time`` is a single time, in any format that `sunpy.time.parse_time` accepts.
The output is a dictionary with the following keys:

.. code-block:: python

   >>> response.keys()
   dict_keys(['DATE_OBS', 'LAMBDA', 'AREA_SG', 'NAME_SG', 'DN2PHOT_SG', 'AREA_SJI', 'NAME_SJI', 'DN2PHOT_SJI', 'COEFFS_FUV', 'C_F_TIME', 'C_F_LAMBDA', 'COEFFS_NUV', 'C_N_TIME', 'C_N_LAMBDA', 'COEFFS_SJI', 'C_S_TIME', 'GEOM_AREA', 'ELEMENTS', 'INDEX_EL_SG', 'INDEX_EL_SJI', 'COMMENT', 'VERSION', 'VERSION_DATE'])

Here ``AREA_SG`` and ``AREA_SJI`` are the effective areas (in cm\ :sup:`2`) as a function of wavelength (``LAMBDA``, in Å) for the spectrograph and the slit-jaw camera, respectively.
The ``DN2PHOT_*`` tags give the conversion from DN to photons.

The effective areas change with time, so calibrate observations from different years before you compare them.
On 1 January 2014, the effective area of the spectrograph at Si IV 1402.77 Å was almost six times that on 1 January 2022.

.. code-block:: python

   >>> import numpy as np
   >>> import astropy.units as u

   >>> for date in ("2014-01-01", "2022-01-01"):
   ...     response = get_response(date)
   ...     fuv_area = response["AREA_SG"][0]  # The second row is the NUV
   ...     print(date, np.interp(1402.77 * u.AA, response["LAMBDA"], fuv_area).round(2))
   2014-01-01 1.89 cm2
   2022-01-01 0.32 cm2

.. warning::

   ``get_response`` uses the version of the calibration data that is included in irispy.
   You can choose the time of the observation, but not this version.

The spectral radiance :math:`I_\lambda` at each wavelength is

.. math::

   I_\lambda = \mathrm{DN} \frac{E_\lambda \cdot \mathrm{DN2PHOT\_SG}}{A_\mathrm{eff} \cdot \mathrm{Pix}_{xy} \cdot \mathrm{Pix}_{\lambda} \cdot t_\mathrm{exp} \cdot W_\mathrm{slit}}.

* :math:`E_\lambda = hc/\lambda` is the photon energy in erg.
* :math:`\mathrm{DN2PHOT\_SG}` is the number of photons per DN from ``response["DN2PHOT_SG"]``.
* :math:`A_\mathrm{eff}` is the effective area in cm².
* :math:`\mathrm{Pix}_{xy}` is the spatial pixel scale from ``CDELT2`` in the spectral window header, converted to radians.
* :math:`\mathrm{Pix}_{\lambda}` is the wavelength interval per pixel in Å.
* :math:`t_\mathrm{exp}` is the exposure duration in seconds.
* :math:`W_\mathrm{slit}` is the slit width of 0.33 arcsec converted to radians.

For an unbinned scan, ``scan.solid_angle.to(u.sr)`` gives :math:`\mathrm{Pix}_{xy} W_\mathrm{slit}`.
Use ``abs(scan.spectral_dispersion).to(u.AA)`` for the wavelength interval.

IRIS Technical Note 24 :cite:p:`itn24` discusses in detail the radiometric calibration steps for IRIS and how to use them on data.

.. note::

   Automatic exposure control can change the exposure time between frames.
   Use ``cube.exposure_time`` for the duration of each exposure. The primary FITS header records the mean in ``EXPTIME``.

Calibrate spectra before you average wavelength pixels.
The effective area changes with wavelength, so the spectral radiance can be too low if you average the counts first.
For a 4D raster with an even number of wavelength pixels, use ``apply_radiometric_calibration(cube).rebin((1, 1, 1, 2))`` to average adjacent pairs.

See :ref:`sphx_glr_generated_gallery_calibration_03_radiometric_calibration.py` and IRIS Technical Note 26 :cite:p:`itn26` for details.

Other units
-----------

`~irispy.calibration.apply_radiometric_calibration` gives radiance per unit wavelength.
Use ``cube.to`` to convert the data and the uncertainty to another unit.
To convert to radiance per unit frequency, or to photons, also pass `astropy.units.spectral_density` with the wavelengths of the cube, as in :ref:`sphx_glr_generated_gallery_calibration_03_radiometric_calibration.py`:

.. code-block:: python

   >>> import numpy as np
   >>> import astropy.units as u

   >>> import irispy.data.sample as sample_data  # doctest: +REMOTE_DATA
   >>> from irispy.io import read_raster
   >>> from irispy.calibration import apply_radiometric_calibration

   >>> raster = read_raster(sample_data.RASTER_FITS, spectral_windows="Mg II k 2796", uncertainty=True)  # doctest: +REMOTE_DATA
   >>> cube = raster["Mg II k 2796"][0]  # doctest: +REMOTE_DATA
   >>> calibrated = apply_radiometric_calibration(cube)  # doctest: +REMOTE_DATA
   >>> wavelength = calibrated.axis_world_coords("em.wl")[0]  # doctest: +REMOTE_DATA
   >>> per_hz = calibrated.to(u.erg / (u.s * u.sr * u.cm**2 * u.Hz), equivalencies=u.spectral_density(wavelength))  # doctest: +REMOTE_DATA
   >>> per_hz.unit, per_hz.uncertainty.unit  # doctest: +REMOTE_DATA
   (Unit("erg / (Hz s sr cm2)"), Unit("erg / (Hz s sr cm2)"))

From radiance to DN
-------------------

To predict the detector signal from a model spectrum, follow the same steps as IDL's ``iris_erg2dn``.
Divide the spectral radiance by the factor returned by `~irispy.calibration.calculate_dn_to_radiance_factor` and convert the result to DN per second.

In this example, multiplying by each exposure time recovers the original DN wherever the effective area is nonzero.
The result is NaN where the effective area is zero.

.. code-block:: python

   >>> from irispy.response import get_response
   >>> from irispy.calibration import calculate_dn_to_radiance_factor

   >>> factor = calculate_dn_to_radiance_factor(
   ...     response=get_response(cube.meta.date_start),
   ...     wavelength=wavelength,
   ...     detector_band=cube.meta.detector_band,
   ...     spectral_dispersion=cube.spectral_dispersion,
   ...     solid_angle=cube.solid_angle,
   ... )  # doctest: +REMOTE_DATA
   >>> factor.unit  # doctest: +REMOTE_DATA
   Unit("erg / (Angstrom DN_IRIS_NUV sr cm2)")
   >>> dn_per_second = (calibrated.data * calibrated.unit / factor).to(cube.unit / u.s)  # doctest: +REMOTE_DATA
   >>> dn = dn_per_second * cube.exposure_time[:, np.newaxis, np.newaxis]  # doctest: +REMOTE_DATA
   >>> dn.unit, bool(np.nanmax(np.abs(dn.value - cube.data)) < 1e-3)  # doctest: +REMOTE_DATA
   (Unit("DN_IRIS_NUV"), True)

Slit-jaw images
---------------

`~irispy.calibration.apply_radiometric_calibration` also calibrates a `~irispy.sji.SJICube`.
You can average spatial pixels with ``rebin`` before or after calibration.

A slit-jaw pixel records the photons of a whole passband, so you have to assume a spectrum within the passband:

* ``line_wavelength=wavelength`` assumes that all counts come from one line at that wavelength and gives its intensity in erg s\ :sup:`-1` sr\ :sup:`-1` cm\ :sup:`-2`,

  .. math::

     I = \mathrm{DN} \frac{\mathrm{DN2PHOT\_SJI} \cdot h c / \lambda}{A_\mathrm{eff}(\lambda) \cdot \Omega \cdot t_\mathrm{exp}}.

* ``line_wavelength=None``, the default, assumes a continuum flat across the passband and gives erg s\ :sup:`-1` sr\ :sup:`-1` cm\ :sup:`-2` Å\ :sup:`-1`,

  .. math::

     I_\lambda = \mathrm{DN} \frac{\mathrm{DN2PHOT\_SJI} \cdot h c}{\Omega \cdot t_\mathrm{exp} \int A_\mathrm{eff}(\lambda) \, \lambda \, d\lambda}.

Here :math:`A_\mathrm{eff}` is the passband's effective area (``response["AREA_SJI"]``) at the observation date, :math:`\Omega` is the solid angle of a pixel, ``CDELT1`` times ``CDELT2``, and :math:`t_\mathrm{exp}` is the exposure time of each frame.

.. code-block:: python

   >>> import astropy.units as u

   >>> import irispy.data.sample as sample_data  # doctest: +REMOTE_DATA
   >>> from irispy.io import read_sji
   >>> from irispy.lines import get_lines
   >>> from irispy.calibration import apply_radiometric_calibration

   >>> sji = read_sji(sample_data.SJI_2796, uncertainty=True)  # doctest: +REMOTE_DATA
   >>> mg_ii_k = get_lines([2796, 2797] * u.AA, published_only=True)["wavelength"][0]
   >>> apply_radiometric_calibration(sji, line_wavelength=mg_ii_k).unit  # doctest: +REMOTE_DATA
   Unit("erg / (s sr cm2)")

Neither assumption is exact. For example, the 2796 passband also includes the wings of Mg II k.
The FUV passbands overlap, so the intensity of a single line from an FUV image is approximate.
In late 2021, the response of the 1330 passband at Si IV 1394 and 1403 Å was 33% and 48% of its peak.
`~irispy.response.get_response` gives the response of each passband at any date.

Averaging 2 × 2 blocks requires an even number of rows and columns.
The sample has 555 columns, so trim the last column before binning.
Because the images were read with ``uncertainty=True``, the result also has uncertainties.

.. code-block:: python

   >>> calibrated = apply_radiometric_calibration(sji[:, :, :-1])  # doctest: +REMOTE_DATA
   >>> binned = calibrated.rebin((1, 2, 2))  # doctest: +REMOTE_DATA
   >>> binned.shape, binned.uncertainty.unit  # doctest: +REMOTE_DATA
   ((20, 274, 277), Unit("erg / (Angstrom s sr cm2)"))

Radiation temperature
=====================

`irispy.calibration.calculate_radiation_temperature` converts a radiometrically calibrated cube to radiation temperature by inverting the Planck function.
See its documentation for the formula and its limitations.
The function does not accept a cube in DN, so calibrate the cube first:

.. code-block:: python

   >>> import numpy as np

   >>> import irispy.data.sample as sample_data  # doctest: +REMOTE_DATA
   >>> from irispy.io import read_raster
   >>> from irispy.calibration import calculate_radiation_temperature, apply_radiometric_calibration

   >>> raster = read_raster(sample_data.RASTER_FITS, spectral_windows="Mg II k 2796")  # doctest: +REMOTE_DATA
   >>> calibrated = apply_radiometric_calibration(raster["Mg II k 2796"][0])  # doctest: +REMOTE_DATA
   >>> temperature = calculate_radiation_temperature(calibrated)  # doctest: +REMOTE_DATA
   >>> temperature.unit  # doctest: +REMOTE_DATA
   Unit("K")
   >>> int(np.median(temperature.data[~temperature.mask]))  # doctest: +REMOTE_DATA
   5003
