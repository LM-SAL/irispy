import sys
import gzip
from pathlib import Path

from astropy.io import fits
from astropy.table import Table

from ndcube import NDCollection

from irispy.io._archive import _extract_tarfile
from irispy.io._level2 import _check_level2, _file_paths, _fits_errors, _window_names
from irispy.io.sji import read_sji
from irispy.io.spectrograph import read_raster
from irispy.meta import _observing_mode_id

__all__ = ["fits_info", "read_observation"]


def fits_info(filename: str) -> None:
    """
    Print what each extension of a raster, slit-jaw, AIA, SOT or mosaic file holds.

    Parameters
    ----------
    filename : str
        Filename to load.

    Examples
    --------
    >>> from irispy.data.test import get_test_filepath
    >>> from irispy.io import fits_info
    >>> fits_info(
    ...     get_test_filepath(
    ...         "sns/iris_l2_20210905_001833_3620258102_raster_t000_r00000_test.fits"
    ...     )
    ... )
    Filename: ...iris_l2_20210905_001833_3620258102_raster_t000_r00000_test.fits
    Observation: Medium sit-and-stare 0.3x60 1s  C II   Si IV   Mg II h/k   Mg II w s
    OBS ID: 3620258102
    No. Name ... Description
    --- ------- ... ...
      0 PRIMARY ... Primary Header (no data)
      1 ... C II 1336 (1333 - 1337 AA)
    ...
      8 ... Mg II k 2796 (2793 - 2807 AA)
      9 ... Auxiliary data
     10 ... Auxiliary data
    """
    with fits.open(filename) as hdulist:
        header = hdulist[0].header
        rows = [list(map(str, row[:-1])) for row in hdulist.info(output=False)]
    # Windows 1 to NWIN are the first HDUs with data. A raster has none in its primary HDU.
    # The header of a mosaic has no INSTRUME, NWIN or OBS_DESC.
    mosaic = ["Mosaic", "Integrated spectrum", "Time of each position", "Y coordinate in the Level 2 frame"]
    descriptions = {"SPEC": ["Primary Header (no data)"], None: mosaic}.get(header.get("INSTRUME"), [])
    for i in range(1, header.get("NWIN", 0) + 1):
        description = header[f"TDESC{i}"].replace("_", " ")
        # AIA and SOT files give no wavelength range.
        if f"TWMIN{i}" in header:
            description += f" ({header[f'TWMIN{i}']:.0f} - {header[f'TWMAX{i}']:.0f} AA)"
        descriptions.append(description)
    descriptions += ["Auxiliary data"] * (len(rows) - len(descriptions))
    table = Table(
        rows=[(*row, description) for row, description in zip(rows, descriptions, strict=True)],
        names=("No.", "Name", "Ver", "Type", "Cards", "Dimensions", "Format", "Description"),
    )
    sys.stdout.write(
        f"Filename: {Path(filename).expanduser().absolute()}\n"
        f"Observation: {header.get('OBS_DESC', 'Full-disk mosaic')}\nOBS ID: {header['OBSID']}\n"
    )
    table.pprint_all()


def _is_level2_file(path):
    return path.name.startswith(("iris_l2_", "aia_l2_", "sot_l2_", "sotsp_l2_")) and path.name.endswith(
        (".fits", ".fits.gz", "_raster.tar.gz", "_SDO.tar.gz", "_SOTFG.tar.gz", "_SOTSP.tar.gz")
    )


def _folder_files(folder):
    # Only search the subfolders of the archive. Other subfolders can hold processed copies.
    for path in folder.iterdir():
        if _is_level2_file(path):
            yield path
        elif (
            path.name in {"raster", "SDO", "SOT", "SOTFG", "SOTSP"}
            or (path.name.startswith("iris_l2_") and path.name.endswith(("_raster", "_SDO", "_SOTFG", "_SOTSP")))
        ) and path.is_dir():
            yield from filter(_is_level2_file, path.iterdir())


def _observation_files(paths, extract_dir):
    files = {}
    for path in paths:
        for file in _folder_files(path) if path.is_dir() else [path]:
            # Keep the name of a symbolic link instead of its target, as archive members are matched by name.
            files.setdefault(file.resolve(), file)

    archives = {p for p in files.values() if p.name.endswith(".tar.gz")}
    loose = set(files.values()) - archives
    # A download folder can contain both compressed and extracted copies.
    loose = {p for p in loose if p.suffix != ".gz" or p.with_suffix("") not in loose}
    present = {p.name.removesuffix(".gz") for p in loose}
    for archive in sorted(archives):
        loose.update(_extract_tarfile(archive, extract_dir, present=present))
    return sorted(loose, key=lambda path: (path.name, path))


def _identify_file(file):
    # fits.getheader seeks past the primary data, inflating an entire gzipped slit-jaw cube.
    header = None
    if file.name.endswith((".fits", ".fits.gz")):
        opener = gzip.open if file.suffix == ".gz" else open
        with _fits_errors(file), opener(file, "rb") as stream:
            header = fits.Header.fromfile(stream)
    product = _check_level2(file, header)
    return product, (header["STARTOBS"], _observing_mode_id(header))


def _image_key(meta, file, products):
    name = meta["TDESC1"]
    if meta["INSTRUME"] == "SOT-SP":
        # SOT-SP maps share a band name. BTYPE identifies the measured quantity.
        name = f"{name} {meta.get('BTYPE', '')}".strip()
    if name not in products:
        return name
    stem = file.name.removesuffix(".gz").removesuffix(".fits")
    key = f"{name} ({stem})"
    suffix = 2
    while key in products:
        key = f"{name} ({stem}, {suffix})"
        suffix += 1
    return key


def read_observation(
    filenames,
    *,
    spectral_windows=None,
    uncertainty=False,
    lazy=False,
    keep_v34_order=False,
    extract_dir=None,
    progress=None,
):
    """
    Read the Level 2 files of one IRIS observation.

    Parameters
    ----------
    filenames : `str`, `pathlib.Path` or a list of either
        An observation folder, individual files or a mix of both. A folder can contain
        FITS files, downloaded archives and extracted raster, SDO and Hinode/SOT folders.
        An extracted file takes precedence over an archive member with the same name.
        If one file cannot be read, the call raises an error. Pass a list of paths to read
        only some of the files. Use `irispy.io.read_mosaic` for full-disk mosaics.
    spectral_windows : `str`, `int` or iterable of them, optional
        One or more raster window names, such as ``"Si IV 1403"`` or ``2832``. The default (``None``) reads all windows.
        This does not affect images.
    uncertainty : `bool`, optional
        Compute uncertainties for IRIS pixels. AIA and Hinode/SOT cubes get none.
        Defaults to `False`.
    lazy : `bool`, optional
        If `True`, pixels are read from the files only when they are used, as in
        `irispy.io.read_raster`. Defaults to `False`.
    keep_v34_order : `bool`, optional
        Keep V34 raster steps in acquisition order. By default, `irispy.io.read_raster`
        reverses them.
    extract_dir : `str` or `pathlib.Path`, optional
        Folder for extracted archives. Defaults to the irispy cache. See
        :ref:`irispy-known-issues-extracted-archives`.
    progress : `callable`, optional
        Pass ``tqdm.tqdm`` to show one progress bar for the raster files and one for the image files,
        as in `irispy.io.read_raster`.

    Returns
    -------
    `ndcube.NDCollection`
        The cubes of the observation. The ``"raster"`` entry holds a
        `~ndcube.NDCollection` keyed by spectral window.
        The key of an image is its passband or measured quantity. If several images
        have the same key, the filename is added to all but the first.

    Raises
    ------
    ValueError
        If the window selection is empty, a requested window or required FITS
        table is missing, or the files do not describe one Level 2 observation.
    EOFError
        If a file ends before all the data can be read.
    tarfile.ReadError
        If a download is not a readable tar archive.
    gzip.BadGzipFile, zlib.error
        If the compressed data are corrupt.

    Examples
    --------
    Read a folder containing a raster and four slit-jaw passbands.

    >>> from pathlib import Path
    >>> from irispy.data.test import get_test_filepath
    >>> from irispy.io import read_observation
    >>> folder = Path(
    ...     get_test_filepath(
    ...         "sns/iris_l2_20210905_001833_3620258102_SJI_1400_t000_test.fits"
    ...     )
    ... ).parent
    >>> obs = read_observation(folder, spectral_windows="Si IV 1403")
    >>> obs["raster"]["Si IV 1403"].shape
    (1, 187, 40, 29)
    >>> obs["SJI_1400"].shape
    (62, 40, 37)
    """
    spectral_windows = _window_names(spectral_windows)
    given = _file_paths(filenames)
    images, scans = [], []
    observation = None
    for file in _observation_files(given, extract_dir):
        if "IRISMosaic_" in file.name:
            msg = f"{file} is a full-disk mosaic. Read it with irispy.io.read_mosaic."
            raise ValueError(msg)
        product, current = _identify_file(file)
        if observation is None:
            observation = current
        elif current != observation:
            msg = (
                f"{file} has OBSID {current[1]} starting at {current[0]}. "
                f"Expected OBSID {observation[1]} starting at {observation[0]}. Read each observation separately."
            )
            raise ValueError(msg)
        if product == "raster":
            scans.append(file)
        else:
            images.append(file)

    products = {}
    if scans:
        products["raster"] = read_raster(
            scans,
            spectral_windows=spectral_windows,
            lazy=lazy,
            uncertainty=uncertainty,
            keep_v34_order=keep_v34_order,
            progress=progress,
        )
    for file in progress(images) if progress and images else images:
        cube = read_sji(file, lazy=lazy, uncertainty=uncertainty)
        products[_image_key(cube.meta, file, products)] = cube
    if not products:
        msg = f"No supported IRIS files were loaded from {', '.join(map(str, given)) or '[]'}."
        raise ValueError(msg)
    return NDCollection(products.items())
