.. _irispy-tutorial-acquiring-data:

**************
Acquiring Data
**************

IRIS data are kept in the `IRIS archive <https://iris.lmsal.com/data.html>`__ at LMSAL.
``irispy`` searches the archive and downloads its files with sunpy's `~sunpy.net.Fido`.
The `IRIS data search webpage <https://iris.lmsal.com/search/>`__ browses the same archive, with images of each observation; the second part of this section shows how to use it.

Searching and downloading with ``Fido``
=======================================

To search the archive from Python, install the ``net`` extra with ``pip install "irispy-lmsal[net]"``.

`~sunpy.net.Fido` is sunpy's interface for searching and downloading solar data; :ref:`sunpy-tutorial-acquiring-data-index` introduces it.
Importing `irispy.net` adds `~irispy.net.IRISClient`, which searches the IRIS archive, to ``Fido``, and the IRIS search attributes to ``a.iris``:

.. code-block:: python

    >>> import astropy.units as u
    >>> from sunpy.net import Fido, attrs as a

    >>> import irispy.net

A search needs a time range, `a.Time <sunpy.net.attrs.Time>`, and ``a.Instrument.iris`` or ``a.Provider("LMSAL")``; it finds the observations that overlap the time range, and the ``a.iris`` attributes below narrow it.
Here are the active region observations of the morning of 1 October 2021:

.. code-block:: python

    >>> result = Fido.search(
    ...     a.Time("2021-10-01 06:00", "2021-10-01 07:00"),
    ...     a.Provider("LMSAL"),
    ...     a.iris.Target("AR"),
    ... )  # doctest: +REMOTE_DATA

By default, each observation has one row for the raster archive and one for each slit-jaw file.
Use ``result["iris"].keys()`` to list the columns and ``show`` to select which ones to display.
The archive reports file sizes in whole MiB and missing values appear as dashes.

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

The other search attributes are:

* `a.iris.ObsID <irispy.net.attrs.ObsID>`: an OBS ID.
* `a.iris.Description <irispy.net.attrs.Description>`: text in the title, goal or science objectives.
* `a.iris.Target <irispy.net.attrs.Target>`: the target, such as ``"AR"`` or ``"QS"``.
* `a.iris.XCen <irispy.net.attrs.XCen>` and `a.iris.YCen <irispy.net.attrs.YCen>`: a range of the pointing.
* `a.iris.Product <irispy.net.attrs.Product>`: other files in place of the raster tarball and slit-jaw files, such as the co-aligned AIA cubes (``"sdo"``).
* `a.iris.NearRealTime <irispy.net.attrs.NearRealTime>`: also the near-real-time files of the last few days.

The archive lists an observation's near-real-time files for its first few days and its final files after that.
A search finds only final files unless it has ``a.iris.NearRealTime(True)``, and its ``NRT`` column marks the near-real-time ones.
They have the names of the final files and nothing in their headers tells the two apart, so ``Fido.fetch`` puts them in a folder of their own, the observation's with ``_nrt`` added; search again a few days later for the final files.

The Virtual Solar Observatory lists the same files under the same instrument and provider, so a search without an ``a.iris`` attribute returns its table too; fetch ``result["iris"]`` to download the IRIS archive's files only.
A search of a month takes about a minute and finds at most 5000 observations; ``ObsID``, ``Target``, ``XCen`` and ``YCen`` make it faster.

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
    >>> for block in limb_result:  # doctest: +REMOTE_DATA
    ...     print(block["Product"][0], len(block))
    sot 6
    sdo 6

Failed searches are reported in the returned `~sunpy.net.fido_factory.UnifiedResponse` and in the ``errors`` attribute of each `~sunpy.net.base_client.QueryResponseTable` in it.

Downloading data
----------------

`Fido.fetch <sunpy.net.fido_factory.UnifiedDownloaderFactory.fetch>` downloads the files of a search result, a table of it or one row.
This example downloads the 1400 Å slit-jaw file (3 MiB) from the active region observation.

.. code-block:: python

    >>> table = result["iris"]  # doctest: +REMOTE_DATA
    >>> sji_1400 = table[table["Filename"] == "iris_l2_20211001_060925_3683602040_SJI_1400_t000.fits.gz"]  # doctest: +REMOTE_DATA
    >>> files = Fido.fetch(sji_1400)  # doctest: +REMOTE_DATA
    >>> files  # doctest: +REMOTE_DATA
    <parfive.results.Results object at ...>
    ['.../20211001_060925_3683602040/iris_l2_20211001_060925_3683602040_SJI_1400_t000.fits.gz']

If any files failed to download, the `parfive.Results` object lists the URLs that failed and why in its ``errors`` attribute:

.. code-block:: python

    >>> print(files.errors)  # doctest: +REMOTE_DATA
    []

To retry, pass the `parfive.Results` object back to `Fido.fetch <sunpy.net.fido_factory.UnifiedDownloaderFactory.fetch>`:

.. code-block:: python

    >>> files = Fido.fetch(files)  # doctest: +SKIP

Organizing downloaded data
--------------------------

``Fido`` downloads into sunpy's download folder, ``~/sunpy/data``, unless ``path`` names another.
The files of each observation go into a folder named after the observation, its date, time and OBS ID, such as ``20211001_060925_3683602040``, so `~irispy.io.read_files` reads one observation from its folder:

.. code-block:: python

    >>> from pathlib import Path
    >>> from irispy.io import read_files

    >>> folder = Path(files[0]).parent  # doctest: +REMOTE_DATA
    >>> folder.name  # doctest: +REMOTE_DATA
    '20211001_060925_3683602040'
    >>> read_files(folder).meta.observing_mode_id  # doctest: +REMOTE_DATA
    3683602040

To keep the archive's own layout, ``level2/YYYY/MM/DD/<observation>/``, put the date of the observation, from the hidden ``Observation Start`` column, in ``path``:

.. code-block:: python

    >>> files = Fido.fetch(result, path="~/iris/level2/{observation_start.datetime:%Y/%m/%d}/{file}")  # doctest: +SKIP

which puts the files in ``~/iris/level2/2021/10/01/20211001_060925_3683602040/``.

`~irispy.io.read_files` extracts the raster, SDO and Hinode/SOT tarballs into the ``irispy`` cache folder, not next to the tarballs; :ref:`irispy-known-issues-extracted-archives` says how much space they take and how to extract them elsewhere.

IRIS data search website
========================

The `IRIS data search webpage <https://iris.lmsal.com/search/>`__ is designed to quickly guide researchers to IRIS datasets appropriate for their research.
It consists of five graphical elements and three steps to the data:

#. IRIS Banner
#. Selection widgets
#. Graphical display of search results on an SDO/AIA image
#. Tabular display of search results
#. Dataset browser/inspector with links to download the datasets

The IRIS data search tool is optimized for use on landscape displays of at least 1280x768 pixels.
The banner and the solar image can be hidden (displayed) by clicking on the red (green) buttons in the upper left corners to accommodate smaller screens.
The data search tool has been tested with recent versions of Firefox, Safari and Chrome browsers.
If you have difficulty with the tool, first try one of these browsers to ensure compatibility.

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

**Slit Jaw Imager (SJI)**

Choose the field of view and cadence for each passband.

**Exposure time**

Filter observations by the minimum and mean exposure times across all images in each dataset.

**Target**

Select a rectangle using **xcen** and **ycen**, or an annulus using its inner and outer radii.
Positions are in arcseconds relative to disk center.
You can also filter by OBS ID or **target**.
Green indicates a match with the other filters. Red indicates no match.

Click **Search** to update the results.
You can choose a background SDO/AIA image from the start of the search interval.
**Reset** clears the results and all filters except the dates.

.. figure:: ../_static/images/tutorial/iris_search_selected.jpg
   :align: center
   :alt: Screenshot of the IRIS search with a selected result

**Display Widget**:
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
