.. _irspy_known_issues:

************
Known Issues
************

This page documents commonly known issues.
"Issues" here is defined broadly and refers to oddities or specifics of how ``irispy`` or the Python ecosystem works that can catch users off guard.

Per-exposure WCS metadata
=========================

The IRIS FITS files contain the per-exposure WCS metadata (reference coordinate and PCij matrix) in an extension, while the primary header has only values averaged over the observation.
For example, in an SJI file of OBS ID 4204700138, ``CRVAL`` in the primary header is (1.93840, 1.96290), but the reference coordinate is (-3.56638378, 1.69258388), which is retrieved from the appropriate index in the ``XCENIX``/``YCENIX`` arrays in the extension.

The slit-jaw and spectrograph readers use the pointing and rotation of each exposure.

Spectrogram coordinates
=======================

The raster WCS uses exposure midpoints to distinguish repeated visits to the same position.
Pass wavelength, sky position and time to ``cube.wcs.world_to_pixel``.
If the position lies outside the slit at that time, the slit row is NaN.

Check that the pixel coordinates are finite and within the cube before indexing the data.
The low-level ``world_to_array_index_values()`` method can convert NaN to index 0 on some platforms.

Use integer scan indices.
At a fractional scan index, ``cube.wcs.pixel_to_world_values`` returns the wavelength and NaN for both sky coordinates and time.
Astropy can warn when it converts an undefined time to UTC.
For pixel corners, select a scan first, for example ``cube[0].axis_world_coords(pixel_corners=True)``.

The WCS interpolates between steps within a scan, even across gaps between slits.
For a single scan (``cube[0]``), times between exposure midpoints give fractional steps.
For a fixed step (``series = cube[:, 3]``), use the midpoints in ``series.time``, to within a millisecond.
At other times the inverse preserves the wavelength pixel but returns NaN for the scan and slit row.

A plot across scans uses scan numbers because there is no observation between visits.
For a light curve with the actual time intervals, plot the measured midpoints directly.
Requesting ``axes_coordinates=["time"]`` can fail because WCSAxes samples fractional scan indices.

A raster map at one wavelength still has a time coordinate.
``ax.plot_coord(sky)`` supplies only the sky position, but the raster WCS also requires the exposure midpoint.
For a map plotted with ``plot_axes=["x", "y"]``, convert the sky position and exposure midpoint to pixels before plotting a marker.

.. code-block:: python

    row, step = image.wcs.world_to_pixel(sky, time)
    ax.plot(step, row, "o")

Crops and masks use the full exposure duration.
Use `~irispy.utils.spectrograph.mask_raster_region` to keep only spectra that overlap a sky region.

Read files from different observations or with different detector grids separately.
The reader does not resample spectra to make them fit a common grid.

Saving a raster WCS
-------------------

ASDF can save the WCS of a full raster cube.
It cannot yet save the WCS of a slice such as ``cube[0]``.
To reproduce a slice, keep the Level 2 files and the indices you used.

.. _irispy-raster-reprojection:

Raster reprojection, binning and exposure correction
----------------------------------------------------

Avoid ``cube.reproject_to()`` on raster spectra with ndcube 2.4.3.
It drops the unit, mask and uncertainty and copies the exposure metadata from the input grid.
For example, ``cube[:, :4].reproject_to(cube[:, 2:6].wcs)`` can pair the spectrum at step 2 with the shutter time of step 0.
This limitation does not affect SunPy maps.

Rebin before selecting a single wavelength or spectrum. The result can lose a fixed wavelength or sky position.
For a single exposure, ``cube.time`` retains its midpoint when you bin slit rows or wavelengths.

SunRaster 0.7.0 expects exposure durations along one axis in ``apply_exposure_time_correction()``.
Call it on a scan (``cube[0]``) or a fixed step (``cube[:, 3]``).
`~irispy.utils.spectrograph.radiometric_calibration` handles the full four-dimensional window directly.

Observation time of the sky frame
=================================

The slit-jaw and raster WCSes each use a single `~sunpy.coordinates.Helioprojective` frame.
The frame's ``obstime`` is fixed at the first exposure for slit-jaw data and the first raster's reference time for spectra.
The WCS uses each exposure’s pointing and returns its midpoint as the time coordinate.
This matters when transforming to frames that depend on the time, such as heliographic coordinates.
A gWCS output frame cannot yet change its ``obstime`` from one pixel to the next (`#43 <https://github.com/LM-SAL/irispy/issues/43>`__).

For a slit-jaw frame at its exposure time, use `sji_cube.fits_wcs[i] <irispy.sji.SJICube.fits_wcs>` or `sji_cube[i].to_maps() <irispy.sji.SJICube.to_maps>`.

.. _irispy-known-issues-memory:

Memory use when reading data
============================

Level 2 files store 16-bit integers with a scale and offset (``BSCALE`` and ``BZERO``).
`irispy.io.read_observation` loads the scaled values into memory as 32-bit floats, so the data take twice the size of the file and the mask of fill values another half of it.
For example, reading every spectral window of a 630 MB raster file holds about 1.6 GB of memory, and briefly about 1.9 GB while reading.
If any pixel saturates, the saturation mask takes one more byte per pixel across the whole spectral window.

To use less memory:

* Use ``spectral_windows`` to read only the windows you need.
* If you need one scan, read just its file.
  With ``memmap=False``, ``cube[i]`` is a view that keeps the full window in memory.
* Leave ``uncertainty=False`` (the default); ``uncertainty=True`` adds an array of the data's type and size.
* Pass ``memmap=True`` to keep the raw IRIS pixel values without applying FITS scaling.
  AIA and Hinode/SOT data keep their original units.
  The reader memory-maps a single uncompressed raster file.
  For multiple raster files, the data and mask are lazy Dask arrays.
  Dask reopens uncompressed files to read individual steps, so keep the files in place and unchanged.
  The mask identifies fill values when you access the pixels.
  Computing the entire mask takes one byte per pixel.
  Plotting a multi-file raster loads the data and mask for the whole selection.
  Use ``cube[i].plot()`` to load just one scan.
  No uncertainty is computed in this mode.
  Most analysis functions refuse these raw IRIS data and need ``memmap=False``, the only mode that marks pixels at the Level 2 clipping ceiling (see :ref:`irispy-tutorial-saturated-data`).

The reader decompresses gzip files into memory, so ``memmap=True`` cannot map their pixels directly from disk.

Loading the scaled and masked data lazily, only when they are used, is tracked in `#14 <https://github.com/LM-SAL/irispy/issues/14>`__.

.. _irispy-known-issues-extracted-archives:

Disk use of extracted archives
==============================

`irispy.io.read_observation` and `irispy.io.read_raster` extract each tarball into a separate folder in the ``irispy`` cache.
The default location is ``~/.cache/irispy`` unless ``XDG_CACHE_HOME`` is set.
Allow up to three times the size of the archive for the extracted files.
For example, a 913 MB raster tarball expands to 2.0 GB.
Moving or renaming an archive creates a new cache folder the next time you read it.

Use a cache that only you can write to.
To keep the extracted files on the same drive as the observation, pass ``extract_dir=folder / "extracted"`` to both readers, where ``folder`` is a `pathlib.Path`.

The extracted files stay on disk until you delete them.
With ``memmap=True``, keep the archive and extracted files unchanged while you use the cubes.
With ``memmap=False`` (the default), you can use a `tempfile.TemporaryDirectory` for ``extract_dir`` and remove it as soon as the reader returns.

Searching the IRIS archive
==========================

Searches of the IRIS archive run in parallel, such as from several threads or processes, can return wrong start and end times; run one at a time.
