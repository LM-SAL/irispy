.. _irispy-tutorial-acquiring-data:

**************
Acquiring data
**************

Use SunPy's `~sunpy.net.Fido` to search the `IRIS archive <https://iris.lmsal.com/data.html>`__ at LMSAL and download files.
To preview images, see `IRIS data search website`_.

Searching and downloading with ``Fido``
=======================================

To search the archive from Python, install the ``net`` extra with ``pip install "irispy-lmsal[net]"``.

Import `irispy.net` to register `~irispy.net.IRISClient` with ``Fido`` and make the IRIS search attributes available as ``a.iris``.
For an introduction to ``Fido``, see :ref:`sunpy-tutorial-acquiring-data-index`.

.. code-block:: python

    >>> import astropy.units as u
    >>> from sunpy.net import Fido, attrs as a

    >>> import irispy.net

A search needs a time range, `a.Time <sunpy.net.attrs.Time>`, and either ``a.Instrument.iris`` or ``a.Provider("LMSAL")``.
It finds the observations that overlap the time range.
Use the ``a.iris`` attributes below to narrow the search.
This example finds the active region observations between 06:00 and 07:00 on 1 October 2021:

.. code-block:: python

    >>> result = Fido.search(
    ...     a.Time("2021-10-01 06:00", "2021-10-01 07:00"),
    ...     a.Provider("LMSAL"),
    ...     a.iris.Target("AR"),
    ... )  # doctest: +REMOTE_DATA
    >>> result.errors  # doctest: +REMOTE_DATA
    []

Check ``result.errors`` before reading the table. A failed search can return a table with no columns.

By default, each observation has one row for the raster archive and one for each slit-jaw file.
Use ``result["iris"].keys()`` to list the columns and ``show`` to select which ones to display.
The archive gives file sizes in whole MiB. Missing values are shown as dashes.

.. code-block:: python

    >>> print(result["iris"].show("Filename", "Exposure Time", "Cadence", "Rasters", "Steps"))  # doctest: +REMOTE_DATA
                            Filename                         Exposure Time Cadence Rasters Steps
                                                                   s          s
    -------------------------------------------------------- ------------- ------- ------- -----
    iris_l2_20211001_060925_3683602040_SJI_1330_t000.fits.gz      0.500264 6.97684      --    --
    iris_l2_20211001_060925_3683602040_SJI_1400_t000.fits.gz      0.500267 6.97897      --    --
    iris_l2_20211001_060925_3683602040_SJI_2796_t000.fits.gz      0.500259 6.97792      --    --
    iris_l2_20211001_060925_3683602040_SJI_2832_t000.fits.gz      0.500255 6.97871      --    --
            iris_l2_20211001_060925_3683602040_raster.tar.gz           ——— 27.7355       5    16

You can narrow the search or include recent observations with these attributes.

* `a.iris.ObsID <irispy.net.attrs.ObsID>` selects an OBS ID.
* `a.iris.Description <irispy.net.attrs.Description>` matches text in the title, goal or science objectives.
* `a.iris.Target <irispy.net.attrs.Target>` selects a target such as ``"AR"`` or ``"QS"``.
* `a.iris.XCen <irispy.net.attrs.XCen>` and `a.iris.YCen <irispy.net.attrs.YCen>` limit the pointing range.
* `a.iris.Product <irispy.net.attrs.Product>` selects a different product, such as co-aligned AIA cubes (``"sdo"``), in place of the default raster archive and slit-jaw files.
* `a.iris.NearRealTime <irispy.net.attrs.NearRealTime>` includes near-real-time files from the last few days when set to ``True``.

The archive lists near-real-time files for the first few days, then replaces them with final files.
Searches return final files by default. Add ``a.iris.NearRealTime(True)`` and check the ``NRT`` column to identify preliminary files.

Both versions share a filename and the header does not distinguish them.
``Fido.fetch`` saves near-real-time files in a separate folder with ``_nrt`` appended to the observation name.
Search again a few days later to get the final files.

The Virtual Solar Observatory lists the same files with the same instrument and provider, so a search without an ``a.iris`` attribute also returns its table.
To download only the files from the IRIS archive, fetch ``result["iris"]``.

A search of one month takes about a minute, or less if you add ``ObsID``, ``Target``, ``XCen`` or ``YCen``.
Each search finds at most 5000 observations.

This search finds observations made with Hinode near the west limb on 3 March 2020.
Combining the two products with ``|`` returns one table for Hinode/SOT and another for SDO/AIA.

.. code-block:: python

    >>> limb_result = Fido.search(
    ...     a.Time("2020-03-03", "2020-03-04"),
    ...     a.Provider("LMSAL"),
    ...     a.iris.Description("Hinode"),
    ...     a.iris.XCen(700 * u.arcsec, 1000 * u.arcsec),
    ...     a.iris.Product("sot") | a.iris.Product("sdo"),
    ... )  # doctest: +REMOTE_DATA
    >>> limb_result.errors  # doctest: +REMOTE_DATA
    []
    >>> for block in limb_result:  # doctest: +REMOTE_DATA
    ...     print(block["Product"][0], len(block))
    sot 6
    sdo 6

Downloading data
----------------

`Fido.fetch <sunpy.net.fido_factory.UnifiedDownloaderFactory.fetch>` downloads the files of a whole search result, of one of its tables or of one row.
This example downloads the 1400 Å slit-jaw file (3 MiB) from the active region observation.

.. code-block:: python

    >>> table = result["iris"]  # doctest: +REMOTE_DATA
    >>> sji_1400 = table[table["Filename"] == "iris_l2_20211001_060925_3683602040_SJI_1400_t000.fits.gz"]  # doctest: +REMOTE_DATA
    >>> files = Fido.fetch(sji_1400)  # doctest: +REMOTE_DATA
    >>> files.errors  # doctest: +REMOTE_DATA
    []
    >>> files  # doctest: +REMOTE_DATA
    <parfive.results.Results object at ...>
    ['.../20211001_060925_3683602040/iris_l2_20211001_060925_3683602040_SJI_1400_t000.fits.gz']

If a download fails, ``files.errors`` lists the URL and the cause.
To retry, pass the `parfive.Results` object back to `Fido.fetch <sunpy.net.fido_factory.UnifiedDownloaderFactory.fetch>`:

.. code-block:: python

    >>> files = Fido.fetch(files)  # doctest: +SKIP

Organizing downloaded data
--------------------------

``Fido`` downloads into sunpy's download folder, ``~/sunpy/data``, unless you give another folder with ``path``.
It puts the files of each observation in a folder named after the date, time and OBS ID.
Pass this folder to `~irispy.io.read_observation` to read the downloaded files.

.. code-block:: python

    >>> from pathlib import Path
    >>> from irispy.io import read_observation

    >>> folder = Path(files[0]).parent  # doctest: +REMOTE_DATA
    >>> folder.name  # doctest: +REMOTE_DATA
    '20211001_060925_3683602040'
    >>> read_observation(folder)["SJI_1400"].meta.observing_mode_id  # doctest: +REMOTE_DATA
    3683602040

To use the same folders as the archive, ``level2/YYYY/MM/DD/<observation>/``, put the date of the observation in ``path``.
The date comes from the ``Observation Start`` column, which is hidden by default:

.. code-block:: python

    >>> files = Fido.fetch(result, path="~/iris/level2/{observation_start.datetime:%Y/%m/%d}/{file}")  # doctest: +SKIP

This puts the files in ``~/iris/level2/2021/10/01/20211001_060925_3683602040/``.

`~irispy.io.read_observation` extracts the raster, SDO and Hinode/SOT archives into the ``irispy`` cache.
See :ref:`irispy-known-issues-extracted-archives` for disk space requirements and how to change the cache location.

IRIS data search website
========================

On the `IRIS data search webpage <https://iris.lmsal.com/search/>`__, you can filter observations, see their locations on an SDO/AIA image and download datasets.

The page works best in landscape mode at 1280 × 768 pixels or larger.
On smaller screens, use the red and green buttons at the top left of the banner and solar image to hide or show them.
If you have trouble with the page, try a recent version of Firefox, Safari or Chrome.

.. figure:: ../_static/images/tutorial/iris_search.jpg
   :align: center
   :alt: Screenshot of the IRIS search page

**Selection widgets**

Choose the **start** and **end** of the search interval.
The default interval spans the week around today.
Enter a date, select it from the calendar or use the single and double arrows to move by a day or a week.

By default, the search includes only fully processed observations.
To include observations still being processed, clear **only OBS with data** below **count**.
The **count** at the lower left updates as you adjust the filters.

.. figure:: ../_static/images/tutorial/iris_search_widgets.jpg
   :align: center
   :alt: Screenshot of the IRIS search selection widgets

**Raster**

Set the minimum and maximum field of view (arcsec), number of repeats (**count**) and **cadence** (seconds) for the raster.
For the steps within each scan, set the number of steps, step size (arcsec) and **cadence** (seconds).

**Slit-jaw imager (SJI)**

Choose the field of view and cadence for each passband.

**Exposure time**

Filter observations by the minimum and mean exposure times across all images in each dataset.

**Target**

Select a rectangle using **xcen** and **ycen**, or an annulus using its inner and outer radii.
Positions are in arcsec relative to disk center.
You can also filter by OBS ID or **target**.
Green indicates a match with the other filters. Red indicates no match.

Click **Search** to update the results.
You can choose a background SDO/AIA image from the start of the search interval.
**Reset** clears the results and all filters except the dates.

.. figure:: ../_static/images/tutorial/iris_search_selected.jpg
   :align: center
   :alt: Screenshot of the IRIS search with a selected result

**Search results**

By default, the map shows a 193 Å AIA image.
Green rectangles outline the slit-jaw fields of view. Red rectangles outline the rasters.
The sortable table on the right lists observation times, descriptions, pointing, fields of view, cadences and OBS IDs.
Select an observation on the map or in the table to highlight its row and see its details.

.. figure:: ../_static/images/tutorial/iris_search_result.jpg
   :align: center
   :alt: Screenshot of the IRIS inspection widget

**Inspection Widget**:
The inspection widget shows more details of the dataset, including a thumbnail slit-jaw image, pointing information and links to and sizes of the data products (when they become available).
Clicking on the image or title brings up a separate details page with summary movies, paths to the data and links to the AIA cutout service.
Clicking on the data links immediately downloads the corresponding gzipped dataset.

Co-aligned data
---------------

The latest version of the search engine includes the option to find all IRIS observations for which co-aligned SDO and/or Hinode data cubes are available.
To do so, check the appropriate option buttons under the "More" button.
The co-aligned data is explained in detail by `ITN32 <https://iris.lmsal.com/itn32/introduction.html>`__.
``a.iris.Product("sdo")`` and ``a.iris.Product("sot")`` find the same files with ``Fido``.
