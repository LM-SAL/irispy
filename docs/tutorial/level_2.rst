.. _irispy-tutorial-lev2:

*****************
IRIS Level 2 data
*****************

IRIS Level 2 data can be downloaded from the `mission web page <https://iris.lmsal.com/search>`__ or through the `European Hinode/IRIS Science Data Center <https://sdc.uio.no/sdc/>`__.
The IRIS Level 2 files are the calibrated, "science-ready" FITS files distributed to the end-user.
The FITS files are designed to allow easy access to the data and metadata.
This section describes their structure, typical use cases and how to open and read them with ``irispy``.

Structure of IRIS Level 2 FITS files
====================================

The Level 2 data are a combination of individual frames for the duration of a given observing sequence (defined by an OBS ID).
There are two types of IRIS Level 2 files: spectrograph and slit-jaw.
The full-disk mosaics described below are derived from them.
The internal structure is different for spectrograph and slit-jaw files, and the file naming convention is the following:

* Spectrograph: ``iris_l2_<day>_<time>_<OBSID>_raster_t000_r<raster number>.fits``, where ``<day>`` is YYYYMMDD, ``<time>`` is the starting time in HHMMSS, and the raster number runs from zero to the total number of raster scans (or repeats) minus one.

* Slit-jaw: ``iris_l2_<day>_<time>_<OBSID>_SJI_<filter>_t000.fits``, where ``<filter>`` is the filter central wavelength in Å (1330, 1400, 2796, or 2832).

The number of spectrograph files depends on the type of observing sequence.
For a sit-and-stare or a single-raster observation (for example, one 400-step raster), there is only one file.
For multiple-repeat rasters, there is one file per raster scan.
Data from both FUV and NUV detectors are combined in each file.
The FITS structure comprises one primary Header-Data Unit (HDU) and several extensions.
**The primary HDU contains no data, only a header.**
The science data are saved in the subsequent extensions (one extension per spectral window), and additional metadata are saved in the last two extensions.

For slit-jaw files there is only one file per filter per observing sequence.
The FITS structure comprises one primary Header-Data Unit (HDU) and two extensions.
The science data are saved in the primary HDU, while additional metadata are saved in the first and second extension.

The tables below illustrate the HDU structure for slit-jaw and spectrograph files.

.. table:: Structure of Level 2 spectrograph files. ``nwave_n`` denotes number of wavelength points in spectral window n. ``ny`` denotes number of spatial Y points. ``nrt`` denotes number of raster positions (multiple raster scans) or number of time positions (sit-and-stare scan).

    ======  ===============  ============================  =========================================
    HDU #   HDU type         Contents                      Data dimensions
    ======  ===============  ============================  =========================================
    0       Primary          Main header                   No data
    1       Image Extension  Data for spectral window 1    [``nwave_1``, ``ny``, ``nrt``]
    2       Image Extension  Data for spectral window 2    [``nwave_2``, ``ny``, ``nrt``]
    ...
    n       Image Extension  Data for spectral window n    [``nwave_n``, ``ny``, ``nrt``]
    n + 1   Image Extension  Auxiliary metadata            [47, ``nrt``]
    n + 2   Table Extension  Technical metadata            [``nrt``, 7]
    ======  ===============  ============================  =========================================

.. table:: Structure of Level 2 slit-jaw files. ``nx`` denotes number of spatial X points. ``ny`` denotes number of spatial Y points. ``nt`` denotes number of time positions.

    ======  ===============  ============================  =========================================
    HDU #   HDU type         Contents                      Data dimensions
    ======  ===============  ============================  =========================================
    0       Primary          Main header and data          [``nx``, ``ny``, ``nt``]
    1       Image Extension  Auxiliary metadata            [30, ``nt``]
    2       Table Extension  Technical metadata            [``nt``, 5]
    ======  ===============  ============================  =========================================

A description of the Level 2 keywords, for primary and extension headers, is available for download :cite:p:`is0211`.

The auxiliary metadata contain several quantities for each exposure.
These are parameters that may vary for different exposures and are therefore stored here.
The header of this HDU gives the different keywords and their index in the table.
For example, ``TIME`` has the value 0, meaning that ``data[:, 0]`` gives an array with the time of each exposure, for all time steps or raster steps.

.. note::

    In case of missing exposures, most of the parameters in the auxiliary metadata are set to ``0``.
    There are some exceptions: ``DSRCFIX``, ``DSRCNIX``, and ``DSRCSIX`` are set to ``-1``.
    Some auxiliary metadata values are not given for both NUV and FUV detectors.
    In such cases, the values are taken from the FUV source file, and if the FUV file is missing they are taken from the NUV file.
    If both NUV and FUV source files are missing, the parameters are set to ``0``.
    Exceptions are ``TIME``, which is set to the planned time of the respective exposure, and ``PZTX`` and ``PZTY``, which are set to the minimum value of all ``PZTX`` and ``PZTY`` values, respectively, within the particular FITS file.
    The following parameters are not separate for FUV and NUV: ``TIME``, ``PZTX``, ``PZTY``, ``XCENIX``, ``YCENIX``, ``OBS_VRIX``, ``OPHASEIX``, ``PC1_1IX``, ``PC1_2IX``, ``PC2_1IX``, ``PC2_2IX``, ``PC3_1IX``, ``PC3_2IX``, ``PC3_3IX``, ``PC2_3IX``.

The last extension lists the Level 1 source files.
The raster reader uses the NUV filenames to recover exposure midpoints.

Exposure timestamps
-------------------

``cube.time`` gives the midpoint of each exposure.
Subtract half of ``cube.exposure_time`` to get the start time.

For slit-jaw images, the exposure starts at ``STARTOBS`` plus the auxiliary ``TIME`` value :cite:p:`is0211`.
The midpoint is half an exposure later.

A raster file has one ``TIME`` value per step for both detectors.
It gives the offset of the FUV exposure start from ``STARTOBS``.
You can read the FUV start time from ``cube.meta["FUV start time"]``.
NUV exposures can start at a different time.
For a missing NUV exposure with zero duration, the reader keeps the auxiliary time.

Full-disk mosaics
-----------------

About once a month, IRIS rasters the whole disk, which takes about 18 hours.
The IRIS team combines these rasters into one cube per spectral window :cite:p:`irismosaics`.
The `IRIS mosaic page <https://iris.lmsal.com/mosaic.html>`__ lists the mosaics.
Each date has one ``IRISMosaic_<date>_<window>.fits.gz`` file for each of ``C1334``, ``C1335``, ``MgIIh``, ``MgIIk``, ``Si1393`` and ``Si1403``.

.. table:: Structure of mosaic files. ``nx`` is 1002 positions at the raster step (about 2 arcsec), ``ny`` is 6011 slit pixels (about 1/3 arcsec), ``nwave`` is 41 for C II and Si IV and 101 for Mg II.

    ======  ===============  ===================================================  ===========================
    HDU #   HDU type         Contents                                             Data dimensions
    ======  ===============  ===================================================  ===========================
    0       Primary          Main header and data                                 [``nx``, ``ny``, ``nwave``]
    1       Image Extension  Integrated spectrum (``REF_PROF``)                   [``nwave``]
    2       Image Extension  Time of each position in seconds from ``DATE_OBS``   [``nx``, ``ny``]
    3       Image Extension  Y coordinate in the Level 2 frame (``Y_MASK``)       [``nx``, ``ny``]
    ======  ===============  ===================================================  ===========================

The data are in DN.
The header keeps only a few Level 2 keywords (``DATE_OBS``, ``DATE_END``, ``OBSID``, ``EXPTIME``, ``SUMSPAT``, ``SUMSPTRN``, ``SUMSPTRF``) and adds the rest wavelength of the window, ``LAMREF``.
The axes are named ``'Solar X'``, ``'Solar Y'`` and ``'Wavelength'``, and the header does not give the position of the observer.
Positions that no raster covered are 0 in the data, NaN in the time extension and -1 in ``Y_MASK``.

`~irispy.io.read_mosaic` reads a mosaic into a `~irispy.mosaic.MosaicCube`.
It masks the positions that no raster covered, and places the observer at Earth at ``DATE_OBS``, the start of the mosaic.
The array axes are solar X, solar Y and wavelength, as in a Level 2 raster.
The page of `~irispy.mosaic.MosaicCube` lists the analysis functions that accept a mosaic.

The mosaic is not corrected for solar rotation.
Use ``mosaic.time`` for the observation time at each position.
You can average wavelength pixels with ``rebin``, but not spatial pixels, because they were observed at different times.
To make a `sunpy.map.Map`, use `~irispy.mosaic.MosaicCube.to_map`, as in :ref:`sphx_glr_generated_gallery_how_to_08_full_disk_mosaic.py`.

``AllSDOMaps.tar.gz`` contains SDO images to compare with the mosaic: AIA 171, 193, 304, 1600 and 1700 Å and an HMI magnetogram.
Each part of the disk in these images was observed at about the same time as in the IRIS mosaic.
They are FITS images that `sunpy.map.Map` can open.

Hinode/SOT data
---------------

`~irispy.io.read_sji` reads the Hinode/SOT images and magnetic data supplied with IRIS observations :cite:p:`itn32`.
The returned `~irispy.sji.SOTCube` supports the same slicing and plotting methods as `~irispy.sji.SJICube` and can be converted to SunPy maps with `~irispy.sji.SOTCube.to_maps`.
The data retain their units, and missing pixels are masked and NaN.

Reading Level 2 data
====================

See :ref:`irispy-tutorial-acquiring-data` to find and download an observation.
This section uses sample files from `an observation of active region NOAA 12880
<https://www.lmsal.com/hek/hcr?cmd=view-event&event-id=ivo%3A%2F%2Fsot.lmsal.com%2FVOEvent%23VOEvent_IRIS_20211001_060925_3683602040_2021-10-01T06%3A09%3A252021-10-01T06%3A09%3A25.xml>`__.

.. code-block:: python

    >>> import irispy.data.sample as sample_data  # doctest: +REMOTE_DATA
    >>> from irispy.io import read_raster, read_sji
    >>> raster = read_raster(sample_data.RASTER_TAR)  # doctest: +REMOTE_DATA

.. note::
    The readers load the data into memory in DN.
    Set ``uncertainty=True`` to compute uncertainties for IRIS pixels.

    With ``lazy=True``, they read the pixels of uncompressed files only when you use them.
    See :ref:`irispy-known-issues-memory` for ways to reduce memory use.

An observation can have more than a thousand raster files, which take some time to read.
Pass ``tqdm`` as ``progress`` to show a progress bar that counts the files:

.. code-block:: python

    >>> from tqdm import tqdm
    >>> raster = read_raster(sample_data.RASTER_TAR, progress=tqdm)  # doctest: +REMOTE_DATA

The raster collection lists the spectral windows and their shared dimensions.

.. code-block:: python

    >>> raster  # doctest: +REMOTE_DATA
    <ndcube.ndcollection.NDCollection object at ...>
    NDCollection
    ------------
    Cube keys: ('C II 1336', 'Si IV 1394', 'Mg II k 2796')
    Number of Cubes: 3
    Aligned dimensions: [5 16 548]
    Aligned physical types: [('custom:pos.helioprojective.lon', 'custom:pos.helioprojective.lat', 'time'), ...]

Selecting a scan or a fixed step
--------------------------------

Each spectral window of the spectrograph (SG) is one `~irispy.spectrograph.SGCube` with array axes (scan, step, slit row, wavelength).
A single file has one scan, so the first axis has length 1.

.. code-block:: python

    >>> cube = raster["Mg II k 2796"]  # doctest: +REMOTE_DATA
    >>> cube.shape  # doctest: +REMOTE_DATA
    (5, 16, 548, 1018)
    >>> scan = cube[0]  # doctest: +REMOTE_DATA
    >>> series = cube[:, 3]  # doctest: +REMOTE_DATA
    >>> series.shape, series.time.shape  # doctest: +REMOTE_DATA
    ((5, 548, 1018), (5,))

Moving from a sequence to a raster cube
---------------------------------------

``read_raster(files)[window_name]`` now returns a 4D cube instead of a ``SpectrogramCubeSequence``.
To analyze different step ranges, select each scan separately.
For example, ``cube[0]`` selects the first scan and ``cube[1, :2]`` selects the first two steps of the second scan.

.. list-table::
   :header-rows: 1

   * - Task
     - Previous sequence
     - Raster cube
   * - Count scans
     - ``len(window)``
     - ``cube.shape[0]``
   * - Select a scan with its coordinates
     - ``window.data[i]``
     - ``cube[i]``
   * - Select a scan's pixel values
     - ``window.data[i].data``
     - ``cube.data[i]``
   * - Select exposure ``n``, counting from zero in scan order
     - ``window.index_as_cube[n]``
     - ``cube[divmod(n, cube.shape[1])]``
   * - Get the exposure midpoints in one scan
     - ``scan.axis_world_coords("time", wcs=scan.extra_coords)[0]``
     - ``scan.time``
   * - Get all exposure midpoints in scan order
     - ``window.time``
     - ``cube.time.ravel()``
   * - Get all exposure durations in scan order
     - ``window.exposure_time``
     - ``cube.exposure_time.ravel()``
   * - Get the wavelengths in one scan
     - ``window.spectral_axis[i]``
     - ``cube.spectral_axis``
   * - Get the sky coordinate frame
     - ``wcs_to_celestial_frame(scan.wcs.celestial)``
     - ``scan.celestial_frame``
   * - Give a wavelength limit to ``scan.crop``
     - ``[wave, None]``
     - ``[wave, None, None]``

Both ``cube.time`` and ``cube.exposure_time`` have shape (scan, step).
For the first five exposure midpoints in one scan, use ``cube.time[0, :5]``.
All scans share one wavelength grid.
``cube.spectral_axis`` and ``cube.spectral_dispersion`` are in Å, but the WCS uses nm.
The old reader used meters for both.

**Check the order and units of numerical coordinates.**

After slicing, use ``scan.wcs.low_level_wcs`` for ``pixel_shape`` and numerical coordinate transforms.
Use ``scan.spectral_dispersion`` and ``scan.solid_angle`` for the wavelength interval and solid angle per pixel.

``scan.wcs.low_level_wcs.pixel_to_world_values(w, y, step)`` returns wavelength in nm, longitude and latitude in arcsec, then time in seconds.
Previously it returned wavelength in m, then latitude and longitude in degrees.
Selecting one exposure with ``scan[step]`` drops the time axis. Its midpoint is still available as ``scan[step].time``.
To keep the units, use ``wave, sky, time = scan.wcs.pixel_to_world(w, y, step)``.
Use ``sky.Tx`` for longitude and ``sky.Ty`` for latitude.
On raster maps, the order of these two axes has changed. Refer to them by name with ``ax.coords["longitude"]`` and ``ax.coords["latitude"]``.

Use ``cube[:, 3]`` for the fourth step of each scan or ``cube[:, 3:4]`` to keep the step axis for burst detection.
To measure the wavelength drift, keep all four axes. For one scan, use ``raster[:1]``.

Selecting a region on the Sun
------------------------------

The pointing of a fixed step can change between scans, so use sky coordinates to select the same region in each scan.

Pass ``crop`` one point, or the corners of a box.
Each point is a list of wavelength, sky position and time, in that order.
Use ``None`` for a coordinate that you do not want to limit, in all of the corners.
The wavelengths and sky positions must be finite, so do not take a corner from an exposure with missing pointing.
If one point is complete and the other has only a wavelength, ``crop`` selects the spectrum at the complete point between the two wavelengths.

This example takes the corners of a box from two positions in the first scan, and crops all five scans to it.

.. code-block:: python

    >>> from irispy.region import mask_outside_region
    >>> _, lower, _ = scan.wcs.pixel_to_world(0, 200, 3)  # doctest: +REMOTE_DATA
    >>> _, upper, _ = scan.wcs.pixel_to_world(0, 220, 5)  # doctest: +REMOTE_DATA
    >>> cutout = cube.crop([None, lower, None], [None, upper, None], keepdims=True)  # doctest: +REMOTE_DATA
    >>> region = mask_outside_region(cutout, lower, upper)  # doctest: +REMOTE_DATA
    >>> region.shape == cutout.shape  # doctest: +REMOTE_DATA
    True

The result of ``crop`` is rectangular, so it can include spectra outside the box.
`~irispy.region.mask_outside_region` masks these spectra. Use ``region.mask`` to leave them out of a fit.
Pixels that touch the edge of the box are included.
If no exposure covers the box, both functions raise a ``ValueError``.

If the corners include times, ``crop`` selects the exposures whose shutters were open during any part of the interval, including its endpoints.
Times match to within 1 ms, because printed times are rounded.
The result can still include steps outside the sky box and exposures outside the interval.
To mask them, use ``region = mask_outside_region(cutout, lower, upper, time_range=(start, stop))``, where ``lower`` and ``upper`` are the sky positions of the corners.

Pass times to ``crop`` as `astropy.time.Time`.
To set only a lower limit, use ``Time.now()`` as the upper one. To set only an upper limit, use any time before the observation as the lower one.

``crop_by_values`` does not work on rasters.
If you have the corners as numbers, make a `~astropy.coordinates.SkyCoord` in ``cube.celestial_frame``.

.. code-block:: python

    >>> import astropy.units as u
    >>> from astropy.coordinates import SkyCoord
    >>> corners = SkyCoord([-325, -315] * u.arcsec, [390, 410] * u.arcsec, frame=cube.celestial_frame)  # doctest: +REMOTE_DATA
    >>> cube.crop([None, corners[0], None], [None, corners[1], None]).shape  # doctest: +REMOTE_DATA
    (5, 11, 62, 1018)

Select the region before you bin slit rows. You can bin wavelengths before or after.

.. warning::

    With ndcube 2.4.3, ``reproject_to()`` can assign the wrong shutter time to a spectrum.
    See :ref:`irispy-raster-reprojection`.

Averaging spectra across scans
------------------------------

Use ``cube.rebin((1, 1, 2, 1))`` to average adjacent slit rows in a raster with an even number of rows.
The bin sizes of the scans and steps must be 1, because each step is a separate exposure.
If any pixel of a bin is masked, the whole bin is masked, and its value and uncertainty are NaN.
The uncertainty of a bin assumes that the errors of its pixels are independent.
The IRIS pipeline interpolates the images, so the errors of neighboring pixels are related and the noise falls somewhat more slowly with the bin size.

To average over scans, decide whether to average the same detector pixel or the same position on the Sun.
These examples average the unmasked count rates in DN per second at each wavelength.

For the same detector pixel, use one step and slit row, here step 3 and row 200, in every scan.

.. code-block:: python

    >>> import numpy as np
    >>> rates = cube[:, 3, 200].apply_exposure_time_correction()  # doctest: +REMOTE_DATA
    >>> detector_mean = np.ma.array(rates.data, mask=rates.mask).mean(axis=0)  # doctest: +REMOTE_DATA

For the same sky position, keep only the slit pixels that cover it, here the lower corner of the box.
Each unmasked pixel has equal weight, and scans that do not cover the position are left out.
Because of solar rotation, the plasma at a fixed helioprojective position can change between scans.
To make an average image, repeat this for each position of a sky grid.

.. code-block:: python

    >>> rates = mask_outside_region(cutout, lower, lower).apply_exposure_time_correction()  # doctest: +REMOTE_DATA
    >>> sky_mean = np.ma.array(rates.data, mask=rates.mask).mean(axis=(0, 1, 2))  # doctest: +REMOTE_DATA
    >>> detector_mean.shape, sky_mean.shape  # doctest: +REMOTE_DATA
    ((1018,), (1018,))

Raster and slit-jaw metadata
----------------------------

Select a spectral window and a scan to inspect the metadata of one cube.

.. code-block:: python

    >>> raster["C II 1336"][0].meta  # doctest: +REMOTE_DATA
    <irispy.meta.SGMeta object at ...>
    <BLANKLINE>
    SGMeta
    ------
    Observatory:     IRIS
    Instrument:      SPEC
    Detector:        FUV1
    Spectral window: C II 1336
    Wavelengths:     [1331.70275015 1358.28579039] Angstrom
    Dimensions:      [ 16 548 513]
    Date:            2021-10-01T06:09:25.090
    OBS ID:          3683602040
    OBS description: Very large sparse 16-step raster 15x175 16s   Deep x 0.5 Spatial x 2
    <BLANKLINE>

Both raster and slit-jaw cubes expose the primary FITS header through ``meta.fits_header``.

.. code-block:: python

    >>> raster["C II 1336"][0].meta.fits_header["INSTRUME"]  # doctest: +REMOTE_DATA
    'SPEC'

Metadata names since 0.9.1
^^^^^^^^^^^^^^^^^^^^^^^^^^

Use these names on ``cube.meta``. Quoted names are dictionary keys.
The ``file_`` statistics describe the whole file, even after you slice a cube.
For individual exposure durations, use ``cube.exposure_time``.

.. list-table::
   :header-rows: 1

   * - 0.9.1
     - Current name
   * - ``data_mean``
     - ``file_mean``
   * - ``data_rms``
     - ``file_rms``
   * - ``data_median``
     - ``file_median``
   * - ``data_min``
     - ``file_min``
   * - ``data_max``
     - ``file_max``
   * - ``number_of_saturated_pixels``
     - ``file_saturated_pixels``
   * - ``number_of_spikes``
     - ``file_spikes``
   * - ``percent_data``
     - ``file_percent_present``
   * - ``exposure_time``
     - ``exposure_time_average``
   * - ``date_reference``
     - ``date_start``
   * - ``observing_campaign_start``
     - ``observation_start``
   * - ``observing_campaign_end``
     - ``observation_end``
   * - ``temporal_cadence``
     - ``cadence_executed_average``
   * - ``number_of_raster_positions``
     - ``number_of_raster_repetitions``
   * - ``number_of_exposures_planned``
     - ``exposures_per_position``
   * - ``number_of_exposures_observation``
     - ``number_of_exposures_in_observation``
   * - ``raster_fov_width_x``
     - ``fov_width_x``
   * - ``raster_fov_width_y``
     - ``fov_width_y``
   * - ``satellite_rotation``
     - ``roll_angle``
   * - ``spectral_range``
     - ``wavelength_range``
   * - ``observation_includes_saa``
     - ``mostly_in_saa``
   * - ``observatory_at_high_latitude``
     - ``high_latitude_zone_code``

Two of these also return other values.
``mostly_in_saa`` follows the ``SAA`` flag of the header, where ``observation_includes_saa`` was `True` even for a flag of 0.
``high_latitude_zone_code`` is the code in the header (0, 1 or 2) instead of `True` or `False`.

The following names depend on the type of observation.

.. list-table::
   :header-rows: 1

   * - Data
     - 0.9.1
     - Current name
   * - Spectra
     - ``raster_type_total``
     - ``number_of_raster_types``
   * - Spectra
     - ``observer``
     - ``observer_coordinate``
   * - Spectra
     - ``spectral_band``
     - ``detector_band``
   * - Spectra
     - ``"auxiliary times"``
     - ``"FUV start time"``
   * - Slit-jaw and AIA
     - ``spectral_window``
     - ``passband``
   * - Slit-jaw and AIA
     - ``spatial_summing_factor``
     - ``y_summing_factor``
   * - Slit-jaw and AIA
     - ``"frame_wcs_headers"``
     - ``"frame headers"``

Spectra keep ``spectral_window`` and ``spatial_summing_factor``.
Slit-jaw and AIA images no longer have ``spectral_band``.
The IRIS passbands 1330 and 1400 Å are FUV and 2796 and 2832 Å are NUV.

Reading slit-jaw images and observations
----------------------------------------

Use `~irispy.io.read_sji` to read one slit-jaw file as a cube.

.. code-block:: python

    >>> iris_sji = read_sji(sample_data.SJI_1330)  # doctest: +REMOTE_DATA
    >>> iris_sji  # doctest: +REMOTE_DATA
    <irispy.sji.SJICube object at ...>
    <BLANKLINE>
    SJICube
    -------
    Observatory:           IRIS
    Instrument:            SJI
    Passband:              1330
    OBS date:              2021-10-01T06:09:25.270 -- 2021-10-01T06:11:37.830
    OBS ID:                3683602040
    OBS description:       Very large sparse 16-step raster 15x175 16s   Deep x 0.5 Spatial x 2
    Axis types:            [('custom:pos.helioprojective.lon', 'custom:pos.helioprojective.lat', 'time'), ('custom:pos.helioprojective.lon', 'custom:pos.helioprojective.lat'), ('custom:pos.helioprojective.lon', 'custom:pos.helioprojective.lat')]
    Roll:                  0.000464606
    Cube dimensions:       (20, 548, 555)
    <BLANKLINE>

To read a whole observation, pass its folder to `~irispy.io.read_observation`.
It finds compressed archives and extracted files in the folder and its ``raster``, ``SDO`` and ``SOT`` subfolders.
The result is a collection even if only one product is present.

.. code-block:: python

    from irispy.io import read_observation

    obs = read_observation("20211001_060925_3683602040/")
    si_iv = obs["raster"]["Si IV 1394"]
    sji = obs["SJI_1330"]

If a file also appears in an archive, the reader uses the extracted copy.
It warns if the raster headers report different processing versions (``IPRPVER``).
To use only the archived scans, pass the tarball to `~irispy.io.read_raster`.

Use `~irispy.io.fits_info` to inspect the structure of a file before loading it.

.. code-block:: python

    >>> from irispy.io import fits_info

    >>> fits_info(sample_data.SJI_1330)  # doctest: +REMOTE_DATA
    Filename: ...iris_l2_20211001_060925_3683602040_SJI_1330_t000.fits.gz
    Observation: Very large sparse 16-step raster 15x175 16s   Deep x 0.5 Spatial x 2
    OBS ID: 3683602040
    No.   Name  Ver    Type    Cards   Dimensions              Format                  Description
    --- ------- --- ---------- ----- -------------- --------------------------- -------------------------
      0 PRIMARY   1 PrimaryHDU   162 (555, 548, 20) int16 (rescales to float32) SJI 1330 (1310 - 1350 AA)
      1           1   ImageHDU    38       (31, 20)                     float64            Auxiliary data
      2           1   TableHDU    33       20R x 5C    [A10, A10, A4, A66, A63]            Auxiliary data

.. code-block:: python

    >>> fits_info(sample_data.RASTER_FITS)  # doctest: +REMOTE_DATA
    Filename: ...iris_l2_20211001_060925_3683602040_raster_t000_r00000.fits
    Observation: Very large sparse 16-step raster 15x175 16s   Deep x 0.5 Spatial x 2
    OBS ID: 3683602040
    No.   Name  Ver    Type    Cards    Dimensions                 Format                       Description
    --- ------- --- ---------- ----- --------------- --------------------------------- -----------------------------
      0 PRIMARY   1 PrimaryHDU   215              ()                                        Primary Header (no data)
      1           1   ImageHDU    33  (513, 548, 16)       int16 (rescales to float32)    C II 1336 (1332 - 1358 AA)
      2           1   ImageHDU    33  (512, 548, 16)       int16 (rescales to float32)   Si IV 1394 (1381 - 1407 AA)
      3           1   ImageHDU    33 (1018, 548, 16)       int16 (rescales to float32) Mg II k 2796 (2783 - 2835 AA)
      4           1   ImageHDU    54        (47, 16)                           float64                Auxiliary data
      5           1   TableHDU    53        16R x 7C [A10, A10, A4, A10, A4, A66, A66]                Auxiliary data

Metadata
--------

The cube's ``meta`` attribute is a `~irispy.meta.SJIMeta` for slit-jaw images, a `~irispy.meta.SGMeta` for spectra or a `~irispy.meta.MosaicMeta` for mosaics.
In IPython, type ``iris_sji.meta.`` and press Tab to find properties by name.
You can also list the keys with ``iris_sji.meta.keys()`` and read a FITS value directly with ``iris_sji.meta["INSTRUME"]``.

.. code-block:: python

    >>> iris_sji.meta.instrument  # doctest: +REMOTE_DATA
    'SJI'
    >>> iris_sji.meta.observing_mode_description  # doctest: +REMOTE_DATA
    'Very large sparse 16-step raster 15x175 16s   Deep x 0.5 Spatial x 2'
    >>> iris_sji.meta.observation_start.isot  # doctest: +REMOTE_DATA
    '2021-10-01T06:09:24.920'

The metadata of a single scan come from its own FITS file.
Here IRIS repeated a 16-position raster five times, with one exposure per position in each scan.

.. code-block:: python

    >>> meta = raster["C II 1336"][0].meta  # doctest: +REMOTE_DATA
    >>> meta.number_of_unique_raster_positions  # doctest: +REMOTE_DATA
    16
    >>> meta.number_of_raster_repetitions  # doctest: +REMOTE_DATA
    5
    >>> meta.exposures_per_position  # doctest: +REMOTE_DATA
    1
    >>> meta.cadence_executed_average  # doctest: +REMOTE_DATA
    <Quantity 27.7355 s>

For a scanning raster, this is the cadence of the scans.
To find the interval between single exposures, use ``raster["C II 1336"].time``.

``file_percent_present`` is the percentage of recorded pixels in all windows, and ``window_percent_present`` the percentage in this window.
Both values describe the original file, even after cropping or binning.

.. code-block:: python

    >>> print(meta.file_percent_present, meta.window_percent_present)  # doctest: +REMOTE_DATA
    94.117 94.9619

All 16 steps contain data, but the header counts pixels with the fill value (−200 DN) as missing.
They include the first 22 slit rows of this C II window.

Automatic exposure control can shorten exposures during a flare.
Use ``cube.exposure_time`` for calculations, as it gives the duration of each exposure.
``cube.meta.exposure_time_average`` is only the mean from the FITS header (``EXPTIME``).
These are the first two exposures:

.. code-block:: python

    >>> iris_sji.exposure_time[:2]  # doctest: +REMOTE_DATA
    <Quantity [0.50031197, 0.50025398] s>

The position on the disk is often given as μ, the cosine of the angle between the line of sight and the local vertical (1 at disk center, 0 at the limb, NaN off the disk).
``meta.mu`` is its value at the center of the field of view. For rasters, ``meta.exposure_mu`` is its value at each raster step:

.. code-block:: python

    >>> iris_sji.meta.mu  # doctest: +REMOTE_DATA
    np.float64(0.84930163165469)
    >>> raster["C II 1336"][0].meta.exposure_mu[:4]  # doctest: +REMOTE_DATA
    array([0.84654971, 0.84697349, 0.84739576, 0.8478167 ])

To calculate μ at each pixel of an image, use `~sunpy.coordinates.utils.get_heliocentric_angle`:

.. code-block:: python

    >>> import numpy as np
    >>> from sunpy.coordinates.utils import get_heliocentric_angle
    >>> mu = np.cos(get_heliocentric_angle(iris_sji[0].axis_world_coords("lon")[0]))  # doctest: +REMOTE_DATA
    >>> mu.shape, f"{mu.min():.2f} to {mu.max():.2f}"  # doctest: +REMOTE_DATA
    ((548, 555), '0.75 to 0.92')

Use ``meta.axes`` to find per-frame metadata such as pointing, slit position and spacecraft velocity.
Slit positions are zero-based pixels in the original Level 2 image, even after cropping or binning.
FITS pixel numbers start at 1.

Image shifts are the offsets in summed pixels that ``iris_prep`` recorded when it aligned the slit across frames.
They can omit the constant offset for the passband.

.. code-block:: python

    >>> list(iris_sji.meta.axes)  # doctest: +REMOTE_DATA
    ['exposure time', 'observer radial velocity', 'orbital phase', 'image shift flag', 'image x shift', 'image y shift', 'PZT x offset', 'PZT y offset', 'slit x position', 'slit y position', 'exposure FOV center']
    >>> iris_sji.meta["slit x position"][:2]  # doctest: +REMOTE_DATA
    <Quantity [257.75      , 269.74543085] pix>

Use ``rebin`` to average spatial pixels within each frame. Keep the frame bin size at 1.
You can apply radiometric calibration before or after binning.

Visualizing Level 2 data
========================

.. plot::
    :nofigs:
    :context: close-figs
    :show-source-link: False

    # This is here to put raster and sji in the scope of the plot directives.
    # This avoids repeating code in the example source code that is actually displayed.
    # This snippet of code is not visible in the rendered documentation.
    import astropy.units as u

    from irispy.io import read_raster, read_sji
    import irispy.data.sample as sample_data

    raster = read_raster(sample_data.RASTER_TAR)
    iris_sji = read_sji(sample_data.SJI_2832)

Both the raster and slit-jaw cubes can be visualized using the ``plot`` method.

.. plot::
    :include-source:
    :context: close-figs

    import matplotlib.pyplot as plt

    iris_sji.plot()

    plt.show()

For a cube with a time axis, ``plot`` creates an animation.
The image above shows the first frame. Use the slider to select a different time.

By default, all frames share a linear color scale set by the minimum and maximum values in the first frame.
A few bright pixels from cosmic-ray hits can reduce the contrast across the whole animation.
Use ``clip_interval`` to set the color scale separately for each frame.

.. plot::
    :include-source:
    :context: close-figs

    import matplotlib.pyplot as plt

    iris_sji.plot(clip_interval=(1, 99.5) * u.percent)

    plt.show()

The colors now run from the 1st to the 99.5th percentile of each frame.
The same argument works for the raster plot below.

.. note::

    You can customize these plots with `Astropy's WCSAxes <https://docs.astropy.org/en/stable/visualization/wcsaxes/index.html>`__ or `matplotlib`.

By default, slit-jaw images use the IRIS colormap for their passband.
Raster cubes use the colormap for their detector band (FUV or NUV).
Use the sliders to select a scan and a step within that scan.

.. plot::
    :include-source:
    :context: close-figs

    import matplotlib.pyplot as plt

    raster["Mg II k 2796"].plot(fig=plt.figure(figsize=(9, 5)))

    plt.show()

Each spectrogram shows the Mg II k spectral window at one slit position.
The horizontal axis shows wavelength. The vertical axis shows position along the slit, which in this observation corresponds to helioprojective latitude (solar Y).
The cube's coordinates determine the axis labels and ticks, and their colors indicate the axis directions.
Use the sliders to move the slit along solar X within a scan or to select a different scan.

To plot a single image, slice the cube down to two dimensions, here the first frame:

.. plot::
    :include-source:
    :context: close-figs

    import matplotlib.pyplot as plt

    frame = iris_sji[0]
    frame.plot(clip_interval=(1, 99.5) * u.percent)

    plt.show()

Slicing a raster down to one dimension gives a single spectrum, here raster step 0 of the first scan at pixel 274 along the slit:

.. plot::
    :include-source:
    :context: close-figs

    import matplotlib.pyplot as plt

    raster["Mg II k 2796"][0][0, 274].plot()

    plt.show()

The :ref:`irispy-example-index` has more examples of how to visualize the data and customize the plots.
