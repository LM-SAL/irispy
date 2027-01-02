.. _irspy_known_issues:

************
Known issues
************

This page describes behavior of ``irispy``, or of the packages it uses, that you may not expect.

Per-exposure WCS metadata
=========================

The IRIS FITS files store the reference coordinate and PCij matrix of each exposure in an extension.
The primary header has only their averages over the observation.
For example, in an SJI file of OBS ID 4204700138, ``CRVAL`` in the primary header is (1.93840, 1.96290), but the ``XCENIX`` and ``YCENIX`` arrays in the extension give (-3.56638378, 1.69258388) for one of its exposures.

The slit-jaw and spectrograph readers use the pointing and rotation of each exposure.

Spectrogram coordinates
=======================

A raster can observe the same position several times, so its WCS also has a time coordinate, the midpoint of each exposure.
Pass wavelength, sky position and time to ``cube.wcs.world_to_pixel``.
If the position lies outside the slit at that time, the slit row is NaN.

Check that the pixel coordinates are finite and within the cube before indexing the data.
On some platforms, the low-level ``world_to_array_index_values()`` method converts NaN to index 0.

The scan index must be an integer.
At a fractional scan index, ``cube.wcs.pixel_to_world_values`` returns the wavelength, but NaN for the sky coordinates and the time.
Astropy can then warn about the undefined time.
To get the coordinates of the pixel corners, select a scan first, for example ``cube[0].axis_world_coords(pixel_corners=True)``.

Within a scan, the WCS interpolates between steps, even if there is a gap between the slit positions.
In a single scan (``cube[0]``), a time between two exposure midpoints gives a fractional step.
In a series at a fixed step (``series = cube[:, 3]``), ``world_to_pixel`` needs one of the midpoints in ``series.time``, to within a millisecond.
For any other time, it returns the wavelength pixel, but NaN for the scan and the slit row.

A plot across scans has the scan number on its axis, because the WCS gives no time between two scans.
To plot a light curve against time, use the exposure midpoints in ``series.time``.
The option ``axes_coordinates=["time"]`` can fail, because WCSAxes asks for the time at fractional scan indices.

A raster map at one wavelength still has a time coordinate, so ``ax.plot_coord(sky)`` does not work on it.
To mark a position on a map plotted with ``plot_axes=["x", "y"]``, convert the sky position and the exposure midpoint to pixels first.

.. code-block:: python

    row, step = image.wcs.world_to_pixel(sky, time)
    ax.plot(step, row, "o")

When you crop or mask by time, irispy selects every exposure whose shutter was open during part of the time range.
Use `~irispy.region.mask_outside_region` to keep only spectra that overlap a sky region.

Read files separately if they are from different observations or have different detector grids.
The reader does not resample spectra to a common grid.

Saving a raster WCS
-------------------

ASDF can save the WCS of a full raster cube.
It cannot yet save the WCS of a slice such as ``cube[0]``.
To reproduce a slice, keep the Level 2 files and the indices you used.

.. _irispy-raster-reprojection:

Reprojection and binning
------------------------

Do not use ``cube.reproject_to()`` on raster spectra and slit-jaw cubes with ndcube 2.4.3.
The result has no unit, mask or uncertainty, and its exposure metadata still describe the input grid.
For example, ``cube[:, :4].reproject_to(cube[:, 2:6].wcs)`` can pair the spectrum at step 2 with the shutter time of step 0.
This problem does not affect SunPy maps.

In cubes and in maps, interpolation also spreads the NaN of missing pixels.
Bilinear interpolation spreads them to the neighboring pixels, and bicubic interpolation to most or all of the image.

You can rebin before or after you select a single exposure or wavelength.
The result keeps the time or wavelength of the selection.

.. _irispy-known-issues-frame-time:

Observation time of the sky frame
=================================

The WCS uses the pointing of each exposure and returns its midpoint as the time coordinate.
However, all sky coordinates of a cube share one `~sunpy.coordinates.Helioprojective` frame, ``cube.celestial_frame``, with one ``obstime``.
For slit-jaw data this is the time of the first exposure, for spectra the reference time of the first scan, and for a mosaic the start of its observation.
The difference matters when you transform to frames that depend on time, such as heliographic coordinates.
A gWCS cannot yet have a different ``obstime`` for each pixel (`#43 <https://github.com/LM-SAL/irispy/issues/43>`__).

To get a slit-jaw frame with the ``obstime`` of its own exposure, use `sji_cube[i].to_maps() <irispy.sji.SJICube.to_maps>`.

.. _irispy-known-issues-memory:

Memory use when reading data
============================

IRIS Level 2 files store 16-bit integers with a scale and offset (``BSCALE`` and ``BZERO``).
`irispy.io.read_observation` loads the scaled values into memory as 32-bit floats, so the data take twice the size of the uncompressed file.
The mask takes another half of that size.
For example, reading every spectral window of a 630 MB raster file takes about 1.6 GB of memory, and for a short time about 1.9 GB.
If any pixel saturates, the saturation mask takes one more byte per pixel across the whole spectral window.

To use less memory:

* Use ``spectral_windows`` to read only the windows you need.
* If you need one scan, read just its file.
  After a normal read, ``cube[i]`` is a view that keeps the full window in memory.
* Keep ``uncertainty=False`` (the default), as ``uncertainty=True`` adds an array as large as the data.
* Pass ``lazy=True`` to read the pixels when you use them, in blocks of neighboring exposures of about 4 MB.
  The data, mask, uncertainties and saturation flags are then Dask arrays with the values of a normal read.
  Slice the cube before an analysis: most analysis functions load the data they are given.
  Loading a whole window this way takes about twice the memory of a normal read for a short time.
  To plot one scan, use ``cube[i].plot()``.
  To reproject more slit-jaw frames than fit in one block, use a normal read.

With ``lazy=True``, irispy opens an uncompressed file again each time it reads exposures from it.
Keep the files in place and unchanged while you use the cube.
If the size or modification time of a file changes, using its pixels raises an `OSError`, and you have to read the file again.
The reader decompresses gzip files into memory, so decompress them first to use less memory.

.. _irispy-known-issues-extracted-archives:

Disk use of extracted archives
==============================

`irispy.io.read_observation` and `irispy.io.read_raster` extract each tarball into a separate folder in the ``irispy`` cache.
The default location is ``~/.cache/irispy`` unless ``XDG_CACHE_HOME`` is set.
The files can take several times the size of the archive: a 913 MB raster tarball expands to 2.0 GB.
Moving or renaming an archive creates a new cache folder the next time you read it.

Use a cache folder that only you can write to.
To keep the extracted files on the same drive as the observation, pass ``extract_dir=folder / "extracted"`` to either reader, where ``folder`` is a `pathlib.Path`.

The extracted files stay on disk until you delete them.
With ``lazy=True``, keep the extracted files unchanged while you use the cubes.
With ``lazy=False`` (the default), you can use a `tempfile.TemporaryDirectory` for ``extract_dir`` and remove it as soon as the reader returns.

Searching the IRIS archive
==========================

Run only one search of the IRIS archive at a time.
Searches that run in parallel, for example in several threads or processes, can return wrong start and end times.
