.. _irispy-tutorial-data-idiosyncrasies:

*******************
Data Idiosyncrasies
*******************

This page describes some features of IRIS data that can affect your analysis.

Background in FUV data
======================

FUV spectra with longer exposure times show a faint background most likely caused by a light leak from wavelengths significantly longer than the FUV.
This means that the light leak is absorbed at a different CCD depth than the FUV light, so it does not show the same CCD flat-field (which for the FUV is prominent and dominated by the CCD annealing pattern).
The light leak effectively acts as an extra "dark current", although it appears to have varying intensity levels for different pointings on the Sun.
This background has been characterized and is automatically removed by ``iris_prep.pro``, so it is subtracted in Level 1.5 and Level 2 data.

A background or continuum left under a line can be removed with `~irispy.calibration.subtract_background`.
You choose the wavelength ranges in which it fits the background.
Look at the spectra of your observation, and choose ranges that contain no line, line wing or weaker line.
For the C II 1334.53 and 1335.71 Å lines, the plot below uses the ranges 150 to 300 km/s blueward of the first line and redward of the second.

The plot compares one spectrum from the first raster step before and after a straight-line background is subtracted.
The shaded regions on either side of the C II lines are the ranges used for the fit.
Only unmasked, finite pixels in these ranges determine the straight-line background.
The fitted background is then evaluated and subtracted at every wavelength, including the C II lines.

.. plot::
    :include-source:

    import matplotlib.pyplot as plt

    import astropy.units as u

    import irispy.data.sample as sample_data
    from irispy.io import read_raster
    from irispy.calibration import subtract_background

    blue = ([-300, -150] * u.km / u.s).to(u.AA, equivalencies=u.doppler_optical(1334.53 * u.AA))
    red = ([150, 300] * u.km / u.s).to(u.AA, equivalencies=u.doppler_optical(1335.71 * u.AA))
    wavelength_ranges = u.Quantity([blue, red])

    c_ii = read_raster(sample_data.RASTER_FITS, spectral_windows="C II 1336")["C II 1336"][0]
    spectrum = c_ii[0, 150]
    corrected = subtract_background(spectrum, wavelength_ranges)

    wavelengths = spectrum.spectral_axis.to_value(u.AA)
    shown = (wavelengths >= blue[0].value) & (wavelengths <= red[1].value)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(wavelengths[shown], spectrum.data[shown], label="Original")
    ax.plot(wavelengths[shown], corrected.data[shown], label="Background subtracted")
    for low, high in wavelength_ranges.to_value(u.AA):
        ax.axvspan(low, high, color="gray", alpha=0.2)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set(xlabel="Wavelength [Å]", ylabel=f"Intensity [{spectrum.unit}]")
    ax.legend()
    plt.show()

`~irispy.calibration.subtract_background` fits each spectrum separately.
Errors in the fitted background are correlated across wavelengths and can add up when you integrate a faint line.

If the background pattern along the slit is stable, fitting it across many exposures can reduce this source of noise.
See :ref:`sphx_glr_generated_gallery_calibration_05_observation_background.py`.

Co-alignment between passbands and SJI & spectra
================================================

The Level 2 pipeline aligns slit-jaw images across passbands.
For precise measurements, check the alignment with the two marks on the slit, called fiducials.
These marks block light and should be at the same positions along the slit in each image.
A small field of view may include only one mark.

.. note::

    The position of the slit in different slit-jaw passbands is not necessarily the same.
    Depending on the observing program, different slit-jaw filters may be exposed at different parts of a raster.
    This is particularly true for two- or four-step rasters.
    In such cases, the alignment should take into account the header coordinates from ``CRPIX`` and ``CRVAL``.

.. figure:: ../_static/images/tutorial/sji_fiducials.jpg
    :align: center

    Position of fiducial marks on a slit-jaw image.

Check the alignment of the FUV and NUV spectrograms with each other and with the slit-jaw images.
In a spectrogram, each visible fiducial appears as a dark line parallel to the wavelength axis.
Its position along the slit should match across spectral windows.

.. figure:: ../_static/images/tutorial/sp_fiducials.jpg
    :align: center

    Position of fiducial marks on an NUV spectrogram.

The marks are two gaps in the slit, each two pixels (0.33″) long, one in each half of the CCD :cite:p:`depontieu2014`.
The Level 2 pipeline shifts the spectra so that the marks are on the same rows in every spectral window :cite:p:`wulser2018`.

In ten observations from 2013 to 2026, the marks are 89.7″ apart.
They are within about one row of 238.0 and 777.1 (counting from 0) in a window that covers the whole slit without spatial summing.
They are clear in the NUV windows but often not visible in the FUV windows. Only three of the ten observations show them in the FUV (2014-07-08, 2015-01-30 and 2021-04-29).
Some FUV windows also show a dark row that is not a mark, about 61 rows (10″) below the lower mark.

:ref:`sphx_glr_generated_gallery_how_to_07_find_fiducials.py` finds the marks in the spectral windows of a raster.
In the three observations with marks in the FUV windows, the FUV marks are within 0.2 pixels (0.03″) of those in Mg II k.
This is less than a tenth of the 0.33″ spatial resolution in the FUV :cite:p:`depontieu2014`.
If the alignment of the windows matters to your analysis, compare the rows of the marks in your own observation.

Cosmic rays
===========

Energetic particles can leave bright spikes on the CCD, especially when IRIS passes through the South Atlantic Anomaly (SAA).
To avoid introducing artifacts, the Level 2 pipeline leaves these spikes in the data.

``cube.meta.mostly_in_saa`` tells you whether IRIS spent most of the observation in the SAA :cite:p:`nelson2022`.
Even if it is ``False``, IRIS may have taken some of the exposures in the SAA.

Use `~irispy.cosmic_rays.remove_cosmic_rays` to clean a raster or slit-jaw cube.
The :ref:`spectrograph example <sphx_glr_generated_gallery_calibration_01_remove_spikes_sg.py>` uses sliding sigma clipping with `rsliding <https://git.ias.u-psud.fr/avoyeux/rsliding>`__.
The :ref:`slit-jaw example <sphx_glr_generated_gallery_calibration_02_remove_spikes_sji.py>` uses `astroscrappy <https://astroscrappy.readthedocs.io/>`__.

Particles on slit-jaw images
============================

Dust particles on the slit-jaw CCD produce dark spots up to a few arcseconds across.
The IRIS pipeline has a list of these bad pixels, and ``iris_prep`` sets them to zero before it interpolates the images to the Level 2 grid.
In Level 2 data, the center of a dust spot is therefore zero or close to zero, and its edges are a mixture of zeros and measured values.

The particles stay fixed on the detector.
However, ``iris_prep`` also shifts each image by up to a few pixels to keep the slit at the same place, so the distance between the dust and the slit differs between observations.
Faint images also have zeros outside the dust, so use `~irispy.dust.calculate_dust_mask` to find the dust.
The particles are most prominent in the FUV images (1400 Å and 1330 Å) and much less visible in the NUV images (2796 Å and 2832 Å).

CCD camera readout noise
========================

Reading both spectrograph cameras simultaneously can produce an interference pattern that obscures faint FUV lines.
Sequential readout avoids this interference.
You can identify the readout mode from the OBS ID.

* For OBS IDs starting with 38, 40 or 41, check the last two digits. Values below 50 indicate simultaneous readout. Values above 50 indicate sequential readout.
* For OBS IDs starting with 34 or 36, check the fourth digit. Digits 0–4 indicate sequential readout (as in 3624103603) and 5–9 indicate simultaneous readout (as in 3629103603).
* The high-cadence flare programs with OBS IDs 4204700126–4204700143 use simultaneous readout.

.. _irispy-tutorial-saturated-data:

How to interpret the saturation mask
====================================

Strong signals can saturate the CCD or the analog-to-digital converter, especially when data are summed.
A saturated pixel and a bright unsaturated pixel can both be stored at the Level 2 clipping ceiling of 16182 DN (`irispy.constants.SATURATION_LIMIT`).
The stored value alone cannot tell them apart.

The readers mask slit-jaw, raster and mosaic pixels at or above this ceiling and keep their values.
If there are any such pixels, ``cube.meta["saturated"]`` is `True` for them.
Use it to distinguish them from missing pixels, which are also masked but are NaN.
With ``lazy=True``, it is always present, because the reader would have to load the data to look for these pixels.

Slicing, `~irispy.calibration.subtract_background`, exposure time correction and calibration keep these flags.
After ``rebin``, a bin is flagged if any of its pixels was flagged.
The effect of a pixel that is both masked and flagged as saturated depends on the analysis.

* `~irispy.moments.calculate_moments` and `~irispy.red_blue.calculate_red_blue_asymmetry` flag the spectrum and return no measurement if the pixel falls in the range they use. `~irispy.mg_features.calculate_mg_features` does this for each line separately.
* `~irispy.moments.calculate_intensity` masks the result if the pixel falls in the selected range.
* The burst finders use the stored value of a saturated pixel, as IDL does. In a binned cube, they skip the bins that contain one.

To include these values, unmask the pixels before binning.
To apply a stricter limit, mask the additional pixels and flag them as saturated.
When fitting spectra, replace masked pixels with a finite number and give them zero weight, as shown in :ref:`irispy-tutorial-fitting`.

.. dropdown:: Why does irispy use 16182 DN when ``iris_prep`` uses 16000 DN?

    * **Level 1.** `JSOC <https://github.com/JSOC-SDP/proj/blob/0cf0b90d354705ed866fdba040772b0d712de785/lev0/apps/do_flat_iris.c#L195-L233>`__ counts pixels above 15000 DN in ``NSATPIX``.
      Before dark subtraction and flat-field correction, `iris_prep <https://sohoftp.nascom.nasa.gov/solarsoft/iris/idl/lmsal/calibration/iris_prep.pro>`__ sets pixels at or above ``sat_thresh`` (16000 DN by default) to positive infinity.
      The IRIS instrument log records the 16000 DN threshold in October 2013 without explaining how the team chose it.
    * **Level 2.** The `FITS writers <https://sohoftp.nascom.nasa.gov/solarsoft/iris/idl/uio/level1to2/>`__ clip finite values at 16182 DN and reserve 16183 DN for infinities.
      Only infinities reaching the writers count towards ``NSATPIX`` and the per-window ``TSATPXn``.

    Interpolation can turn a flagged pixel back into a finite value, even below 16000 DN.
    This explains how a file can have ``NSATPIX=0`` and still contain clipped pixels.
    Applying the Level 1 threshold to Level 2 data cannot recover the original flags.

    SolarSoft's ``read_iris_l2`` keeps pixels at 16182 DN.
    By default, `iris_getwindata <https://sohoftp.nascom.nasa.gov/solarsoft/iris/idl/nrl/iris_getwindata.pro>`__ treats 16183 DN as missing and keeps 16182 DN.
    See `#383 <https://github.com/LM-SAL/irispy/pull/383>`__ for the processing history and comparisons with IDL.

Cosmetic finishing in quicklook movies
======================================

The quicklook movies on the IRIS website use a standard set of color tables and intensity scales that have been designed to give a consistent, recognizable and generally pleasing appearance to IRIS observations of a range of solar features.
To make your own data look like these movies, use the same color tables and choose an intensity scale.

Color Tables
------------

The color tables are stored within `sunpy` and can be loaded with the `sunpy.visualization.colormaps` module.
The IRIS color tables are named ``irissji1330``, ``irissji1400``, ``irissji1600``, ``irissji2796``, ``irissji2832``, ``irissji5000``, ``irissjiFUV``, ``irissjiNUV`` and ``irissjiSJI_NUV``.
Reddish color tables are defined for the IRIS FUV slit-jaw images and spectra (the 1330 Å SJI passband uses a more yellowish-red than the 1400); yellowish tables are defined for the NUV images and spectra.

The color tables can be used in plotting routines, for example:

.. code-block:: python

    >>> import matplotlib.pyplot as plt
    >>> # Register the IRIS color tables with matplotlib
    >>> import sunpy.visualization.colormaps

    >>> cmap = plt.get_cmap('irissji1330')
    >>> cmap
    <matplotlib.colors.LinearSegmentedColormap object at ...>

``irispy`` uses them by default to plot slit-jaw images. You can also use them in any plotting routine that accepts a colormap.

Intensity Scaling
-----------------

Level 0 pixel values range from 0 to 16383 DN (14 bits).
Level 2 calibration can shift values outside this range.

Use `astropy.visualization.AsymmetricPercentileInterval` to set ``vmin`` and ``vmax`` from percentiles of the pixel values.
This limits the effect of very bright or dark pixels on the displayed contrast.

Cleaning Up
-----------

To make slit-jaw images and movies look better, you can fill the dust spots described in `Particles on slit-jaw images`_ with `irispy.dust.remove_dust`.
It takes the positions of the dust from the bad-pixel table of the IRIS pipeline.
It replaces the dust with the median of the neighboring frames or, where the dust covers those too, with a local median of the same image.
To mask the dust and keep its values, use ``cube.mask | calculate_dust_mask(cube)`` as the cube's mask.
See :ref:`sphx_glr_generated_gallery_calibration_04_remove_dust.py`.
