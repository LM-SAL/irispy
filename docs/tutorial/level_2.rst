.. _irispy-tutorial-lev2:

*****************
IRIS Level 2 Data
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

The technical metadata in the last extension are usually not useful for the end-user.
Their content is only useful for reproducing the exact steps of the data calibration, and contains details such as FRM, FDB, and CRS IDs and the names of the Level 1 files used.

Exposure timestamps
-------------------

The time coordinate of the cubes is the midpoint of each exposure, not its start.
For slit-jaw data, ``STARTOBS`` plus the auxiliary ``TIME`` value is the exposure start :cite:p:`is0211`, and the midpoint adds half of the exposure time.
For spectrograph data, the shared auxiliary ``TIME`` follows the FUV exposure start and is retained as ``meta["auxiliary times"]``.
The NUV exposure starts at a different time and is calculated from its source-filename midpoint minus half its NUV exposure duration.
The time coordinate of the FUV windows is the auxiliary ``TIME`` plus half the FUV exposure time, and that of the NUV windows is the source-filename midpoint.

Full-disk mosaics
-----------------

About once a month IRIS rasters the whole disk, which takes about 18 hours, and the IRIS team rearranges the rasters into one cube per spectral window :cite:p:`irismosaics`.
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
The axes are named ``'Solar X'``, ``'Solar Y'`` and ``'Wavelength'`` and there is no observer.
Positions that no raster covered are 0 in the data, NaN in the time extension and -1 in ``Y_MASK``.

`~irispy.io.read_mosaic` reads a mosaic into a `~irispy.spectrograph.MosaicCube`, masking those positions and putting the observer at Earth at ``DATE_OBS``, the start of the mosaic.
Its array axes are solar X, solar Y and wavelength, as in a Level 2 raster, and `~irispy.spectrograph.MosaicCube` lists the analysis functions that take it.
The mosaic is not derotated.
Use ``mosaic.time`` for the observation time at each position.
You can average wavelength pixels with ``rebin``. Spatial bins would combine positions observed at different times.
`~irispy.spectrograph.MosaicCube.to_map` makes a `sunpy.map.Map` from it; see :ref:`sphx_glr_generated_gallery_how_to_08_full_disk_mosaic.py`.

``AllSDOMaps.tar.gz`` holds SDO pseudo-mosaics, AIA 171, 193, 304, 1600 and 1700 Å and an HMI magnetogram, sampled at the times IRIS observed each part of the disk.
They are plain FITS images that `sunpy.map.Map` opens directly.

Hinode/SOT data
---------------

`~irispy.io.read_sji` reads the Hinode/SOT images and magnetic data supplied with IRIS observations :cite:p:`itn32`.
The returned `~irispy.sji.SOTCube` supports the same slicing and plotting methods as `~irispy.sji.SJICube` and can be converted to SunPy maps with `~irispy.sji.SOTCube.to_maps`.
The data retain their units, and missing pixels are masked.

Reading Level 2 Data
====================

See :ref:`irispy-tutorial-acquiring-data` to find and download an observation.
This section uses sample files from `an observation of active region NOAA 12880
<https://www.lmsal.com/hek/hcr?cmd=view-event&event-id=ivo%3A%2F%2Fsot.lmsal.com%2FVOEvent%23VOEvent_IRIS_20211001_060925_3683602040_2021-10-01T06%3A09%3A252021-10-01T06%3A09%3A25.xml>`__.

.. code-block:: python

    >>> import irispy.data.sample as sample_data  # doctest: +REMOTE_DATA
    >>> from irispy.io import read_raster, read_sji
    >>> raster = read_raster(sample_data.RASTER_TAR)  # doctest: +REMOTE_DATA

.. note::
    By default (``memmap=False``), the readers load scaled data into memory.
    In this mode, set ``uncertainty=True`` to compute uncertainties for IRIS pixels.

    With ``memmap=True``, the readers keep the raw, unscaled pixel values.
    The raster reader memory-maps a single uncompressed file.
    For multiple files, Dask reads only the requested raster steps.
    Keep the files in place and unchanged while using the cube.
    Gzip files are decompressed into memory.
    See :ref:`irispy-known-issues-memory` for ways to reduce memory use.

The raster collection lists the spectral windows and their shared dimensions.

.. code-block:: python

    >>> raster  # doctest: +REMOTE_DATA
    <irispy.spectrograph.RasterCollection object at ...>
    <BLANKLINE>
    Raster Collection
    -----------------
    Spectral Windows (cube keys): ('C II 1336', 'Si IV 1394', 'Mg II k 2796')
    Number of Cubes: 3
    Aligned dimensions: [5 16 548]
    Aligned physical types: [('custom:pos.helioprojective.lon', 'custom:pos.helioprojective.lat', 'time'), ...]
    <BLANKLINE>

Selecting a raster or a fixed step
----------------------------------

Each spectral window is one `~irispy.spectrograph.SpectrogramCube` with array axes (raster, step, slit row, wavelength).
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

Use the 4D cube from ``read_raster(files)[window_name]`` in place of ``SpectrogramCubeSequence``.
To analyze different step ranges, select each scan separately.
For example, ``cube[0]`` selects the first scan and ``cube[1, :2]`` selects the first two steps of the second scan.
Each call to the burst finder numbers scans from 0 and events from 1.
The default Si IV threshold uses the date of the first selected scan.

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
     - ``scan.wcs.pixel_to_world(0, 0, 0)[1].frame``
   * - Give a wavelength limit to ``scan.crop``
     - ``[wave, None]``
     - ``[wave, None, None]``

Both ``cube.time`` and ``cube.exposure_time`` have shape (scan, step).
For the first five exposure midpoints in one scan, use ``cube.time[0, :5]``.
All scans share one wavelength grid.
Use ``cube.spectral_axis.to_value(u.nm)`` and ``cube.spectral_dispersion.to_value(u.nm)`` to get numerical values in nanometers.
The old reader used meters for both.

**Check the order and units of numerical coordinates.**

After slicing, use ``scan.wcs.low_level_wcs`` for ``pixel_shape`` and numerical coordinate transforms.
Use ``scan.spectral_dispersion`` and ``scan.solid_angle`` for the wavelength interval and solid angle per pixel.

``scan.wcs.low_level_wcs.pixel_to_world_values(w, y, step)`` returns wavelength in nm, longitude and latitude in arcsec, then time in seconds.
Previously it returned wavelength in m, then latitude and longitude in degrees.
Selecting one exposure with ``scan[step]`` drops the time axis. Its midpoint is still available as ``scan[step].time``.
To keep the units, use ``wave, sky, time = scan.wcs.pixel_to_world(w, y, step)``.
Use ``sky.Tx`` for longitude and ``sky.Ty`` for latitude.
On raster maps the two axes have swapped order. Refer to them by name with ``ax.coords["longitude"]`` and ``ax.coords["latitude"]``.

Use ``cube[:, 3]`` for the fourth step of each scan or ``cube[:, 3:4]`` to keep the step axis for burst detection.
Keep all four axes when measuring wavelength drift. Use ``raster[:1]`` for one scan.
For exposure correction with SunRaster, select a scan or a fixed step first.
Radiometric calibration accepts the full cube.

Selecting a region on the Sun
------------------------------

The pointing of a fixed step can move between scans.
Use the sky coordinates to select the same region on each visit.
The WCS gives wavelength, sky position and exposure midpoint, in that order.
Give ``crop`` one point or two opposite corners. Use ``None`` at both corners to leave a coordinate unconstrained.
Use finite wavelengths and sky positions. Skip exposures with missing pointing when choosing corners.
A wavelength limit paired with a complete point selects that point's spectrum over the wavelength range.
For example, take a sky box around two measured positions across all five scans.

.. code-block:: python

    >>> from irispy.utils.spectrograph import mask_raster_region
    >>> _, lower, _ = scan.wcs.pixel_to_world(0, 200, 3)  # doctest: +REMOTE_DATA
    >>> _, upper, _ = scan.wcs.pixel_to_world(0, 220, 5)  # doctest: +REMOTE_DATA
    >>> cutout = cube.crop([None, lower, None], [None, upper, None], keepdims=True)  # doctest: +REMOTE_DATA
    >>> region = mask_raster_region(cutout, lower, upper)  # doctest: +REMOTE_DATA
    >>> region.shape == cutout.shape  # doctest: +REMOTE_DATA
    True

The rectangular crop can include spectra outside the box.
Use ``region.mask`` to exclude those spectra and previously masked pixels from a fit.
Pixels that touch the boundary count. A box that misses every slit raises ``ValueError``.

A time interval selects exposures whose shutters were open during any part of the interval, including its endpoints.
The crop can still include steps outside the sky box.
Pass the same interval as ``time_range=(start, stop)`` to `~irispy.utils.spectrograph.mask_raster_region` to enforce both limits.

Use `astropy.time.Time` with ``crop`` to specify absolute times.
``crop_by_values`` takes the longitude and latitude of each corner without a `~astropy.coordinates.SkyCoord` frame.

.. code-block:: python

    >>> import astropy.units as u
    >>> corners = [(None, -325 * u.arcsec, 390 * u.arcsec, None), (None, -315 * u.arcsec, 410 * u.arcsec, None)]
    >>> cube.crop_by_values(*corners).shape  # doctest: +REMOTE_DATA
    (5, 11, 62, 1018)

Pass quantities or use ``units=`` for numeric coordinates.
Time is relative to the original WCS reference time, even after slicing.
Use ``-np.inf * u.s`` or ``np.inf * u.s`` for an open time limit.
Select the region before binning slit rows. Binning in wavelength preserves the slit footprints.

.. warning::

    With ndcube 2.4.3, ``reproject_to()`` can assign the wrong shutter time to a spectrum.
    See :ref:`irispy-raster-reprojection`.

Averaging spectra across scans
------------------------------

Each scan is a separate visit, and each step is a separate exposure.
Use ``cube.rebin((1, 1, 2, 1))`` to average adjacent slit rows in a raster with an even number of rows.
Keep the scan and step bin sizes at 1.
A masked pixel masks the whole bin. Its value and any propagated uncertainty are NaN.
Pass ``propagate_uncertainties=True`` to propagate the standard deviations returned by the readers.
This assumes independent errors and can be slow for large bins.

To average visits, choose what stays fixed.
These examples average unmasked count rates in DN per second at each wavelength.

For the same detector pixels, use step 3 and slit row 200 in every scan.

.. code-block:: python

    >>> import numpy as np
    >>> import astropy.units as u
    >>> row = cube[:, 3, 200]  # doctest: +REMOTE_DATA
    >>> counts = np.ma.array(row.data, mask=row.mask)  # doctest: +REMOTE_DATA
    >>> detector_mean = (counts / row.exposure_time.to_value(u.s)[:, None]).mean(axis=0)  # doctest: +REMOTE_DATA

For the same sky position, keep only slit pixels that cover the lower corner of the box.
Each unmasked pixel has equal weight. A scan that misses the point contributes nothing.
Solar rotation can carry different plasma through this fixed helioprojective position.
Repeat for each position on a common sky grid.

.. code-block:: python

    >>> point = mask_raster_region(cutout, lower, lower)  # doctest: +REMOTE_DATA
    >>> counts = np.ma.array(point.data, mask=point.mask)  # doctest: +REMOTE_DATA
    >>> rates = counts / point.exposure_time.to_value(u.s)[..., None, None]  # doctest: +REMOTE_DATA
    >>> sky_mean = rates.mean(axis=(0, 1, 2))  # doctest: +REMOTE_DATA
    >>> detector_mean.shape, sky_mean.shape  # doctest: +REMOTE_DATA
    ((1018,), (1018,))

Raster metadata
---------------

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
    Spectral Window: C II 1336
    Spectral Range:  [1331.70275015 1358.28579039] Angstrom
    Spectral Band:   FUV
    Dimensions:      [ 16 548 513]
    Date:            2021-10-01T06:09:25.090
    OBS ID:          3683602040
    OBS Description: Very large sparse 16-step raster 15x175 16s   Deep x 0.5 Spatial x 2
    <BLANKLINE>

Both raster and slit-jaw cubes expose the primary FITS header through ``meta.fits_header``.

.. code-block:: python

    >>> raster["C II 1336"][0].meta.fits_header["INSTRUME"]  # doctest: +REMOTE_DATA
    'SPEC'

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
    Bandpass:              1330
    Obs Date:              2021-10-01T06:09:25.270 -- 2021-10-01T06:11:37.830
    Obs ID:                3683602040
    Obs Description:       Very large sparse 16-step raster 15x175 16s   Deep x 0.5 Spatial x 2
    Axis Types:            [('custom:pos.helioprojective.lon', 'custom:pos.helioprojective.lat', 'time'), ('custom:pos.helioprojective.lon', 'custom:pos.helioprojective.lat'), ('custom:pos.helioprojective.lon', 'custom:pos.helioprojective.lat')]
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
    >>> iris_sji.meta.observing_campaign_start.isot  # doctest: +REMOTE_DATA
    '2021-10-01T06:09:24.920'

Selecting a scan gives you its FITS header.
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

For a scanning raster, this cadence describes successive scans.
Use ``raster["C II 1336"].time`` to find the interval between individual exposures.

Compare the percentage of pixels recorded across all windows with the percentage in C II alone.
Both values describe the original file, even after cropping or binning.

.. code-block:: python

    >>> print(meta.file_percent_present, meta.window_percent_present)  # doctest: +REMOTE_DATA
    94.117 94.9619

All 16 steps contain data. The header counts pixels with the fill value (−200 DN) as missing,
including the first 22 slit rows in this C II window.

Automatic exposure compensation can shorten exposures during a flare.
Use ``cube.exposure_time`` for calculations. It gives the detector duration for each exposure.
``cube.meta.exposure_time`` reports the mean recorded in the FITS header (``EXPTIME``).
Here are the first two exposures.

.. code-block:: python

    >>> iris_sji.exposure_time[:2]  # doctest: +REMOTE_DATA
    <Quantity [0.50031197, 0.50025398] s>

The position on the disk is often given as μ, the cosine of the angle between the line of sight and the local vertical (1 at disk center, 0 at the limb, NaN off the disk).
``meta.mu`` gives it at the center of the field of view, and for rasters ``meta.exposure_mu`` gives it at each raster step:

.. code-block:: python

    >>> iris_sji.meta.mu  # doctest: +REMOTE_DATA
    np.float64(0.84930163165469)
    >>> raster["C II 1336"][0].meta.exposure_mu[:4]  # doctest: +REMOTE_DATA
    array([0.84654971, 0.84697349, 0.84739576, 0.8478167 ])

For μ at each pixel, take the cosine of `~sunpy.coordinates.utils.get_heliocentric_angle` of the cube's coordinates, one image at a time:

.. code-block:: python

    >>> import numpy as np
    >>> from sunpy.coordinates.utils import get_heliocentric_angle
    >>> mu = np.cos(get_heliocentric_angle(iris_sji[0].axis_world_coords("lon")[0]))  # doctest: +REMOTE_DATA
    >>> mu.shape, f"{mu.min():.2f} to {mu.max():.2f}"  # doctest: +REMOTE_DATA
    ((548, 555), '0.75 to 0.92')

The cube stores coordinates from the auxiliary data in ``extra_coords``.
Slit positions use zero-based pixels of the original Level 2 image, even after cropping or binning. FITS pixels start at one.

.. code-block:: python

    >>> iris_sji.extra_coords.keys()  # doctest: +REMOTE_DATA
    ('exposure time', 'obs_vrix', 'ophaseix', 'pofffsji', 'poffxsji', 'poffysji', 'pztx', 'pzty', 'slit x position', 'slit y position', 'xcenix', 'ycenix')
    >>> slit_x = iris_sji.axis_world_coords(wcs=iris_sji.extra_coords["slit x position"])[0]  # doctest: +REMOTE_DATA
    >>> slit_x[:2]  # doctest: +REMOTE_DATA
    <Quantity [257.75      , 269.74543085] pix>

Use ``rebin`` to average spatial pixels within each frame. Keep the frame bin size at 1.
For calibrated images, apply radiometric calibration before binning.

Visualizing Level 2 Data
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
