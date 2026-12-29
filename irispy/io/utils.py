import sys
import gzip
from pathlib import Path

from astropy.io import fits
from astropy.table import Table

from ndcube import NDCollection
from sunpy import log

from irispy.io._archive import _extract_tarfile
from irispy.io._level2 import _check_level2, _check_uncertainty, _window_names
from irispy.io.sji import read_sji
from irispy.io.spectrograph import read_raster
from irispy.meta import _observing_mode_id

__all__ = ["fits_info", "read_observation"]


def fits_info(filename: str) -> None:
    """
    Print what each extension of a Level 2 raster, slit-jaw, AIA or SOT file holds.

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

    def get_description(window):
        # Windows 1 to NWIN of the primary header are the data HDUs; the HDUs after them hold auxiliary data.
        if window == 0:
            return "Primary Header (no data)"
        if window > header["NWIN"]:
            return "Auxiliary data"
        description = header[f"TDESC{window}"].replace("_", " ")
        # AIA and SOT files give no wavelength range.
        if f"TWMIN{window}" in header:
            description += f" ({header[f'TWMIN{window}']:.0f} - {header[f'TWMAX{window}']:.0f} AA)"
        return description

    table = Table(
        names=("No.", "Name", "Ver", "Type", "Cards", "Dimensions", "Format", "Description"),
        dtype=("S8", "S32", "S8", "S16", "S8", "S40", "S16", "U200"),
    )
    with fits.open(filename) as hdulist:
        hdu_info = hdulist.info(output=False)
        header = hdulist[0].header
        results = [
            f"Filename: {Path(filename).absolute()}",
            f"Observation: {header['OBS_DESC']}",
            f"OBS ID: {header['OBSID']}",
        ]
        for idx in range(len(hdulist)):
            description = get_description(idx if "SPEC" in header["INSTRUME"] else idx + 1)
            hdu_info[idx] = (*hdu_info[idx][:-1], description)
            table.add_row(list(map(str, hdu_info[idx])))

    sys.stdout.write("\n".join(results) + "\n")
    table.pprint(max_width=-1)
    sys.stdout.flush()


def _is_level2_file(path):
    return path.name.startswith(("iris_l2_", "aia_l2_", "sot_l2_", "sotsp_l2_")) and path.name.endswith(
        (".fits", ".fits.gz", "_raster.tar.gz", "_SDO.tar.gz", "_SOTFG.tar.gz", "_SOTSP.tar.gz")
    )


def _folder_files(folder):
    # Only search the archive layout. Other subfolders can hold processed copies.
    for path in folder.iterdir():
        if _is_level2_file(path):
            yield path
        elif (
            path.name in {"raster", "SDO", "SOT", "SOTFG", "SOTSP"}
            or (path.name.startswith("iris_l2_") and path.name.endswith(("_raster", "_SDO", "_SOTFG", "_SOTSP")))
        ) and path.is_dir():
            yield from filter(_is_level2_file, path.iterdir())


def _observation_files(paths, extract_dir, allow_errors):
    files = {}
    for path in map(Path, paths):
        for file in _folder_files(path) if path.is_dir() else [path]:
            # Match archive members by the download name, even for symbolic links.
            files.setdefault(file.resolve(), file)

    archives = {p for p in files.values() if p.name.endswith(".tar.gz")}
    loose = set(files.values()) - archives
    # A download folder can contain both compressed and extracted copies.
    loose = {p for p in loose if p.suffix != ".gz" or p.with_suffix("") not in loose}
    present = {p.name.removesuffix(".gz") for p in loose}
    for archive in sorted(archives):
        try:
            loose.update(_extract_tarfile(archive, extract_dir, present=present))
        except Exception as error:
            if not allow_errors:
                raise
            log.warning(f"Archive {archive} failed to load with {error}")
    return sorted(loose, key=lambda path: (path.name, path))


def _identify_file(file):
    # fits.getheader seeks past the primary data, inflating an entire gzipped slit-jaw cube.
    header = None
    if file.name.endswith((".fits", ".fits.gz")):
        opener = gzip.open if file.suffix == ".gz" else open
        try:
            with opener(file, "rb") as stream:
                header = fits.Header.fromfile(stream)
        except (OSError, EOFError, ValueError, TypeError):
            _check_level2(file, None)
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
    memmap=False,
    allow_errors=False,
    revert_v34=False,
    extract_dir=None,
):
    """
    Read the Level 2 files of one IRIS observation.

    Parameters
    ----------
    filenames : `str`, `pathlib.Path` or a list of either
        An observation folder, individual files or a mix of both. A folder can contain
        FITS files, downloaded archives and extracted raster, SDO and Hinode/SOT folders.
        An extracted file takes precedence over an archive member with the same name.
        Use `irispy.io.read_mosaic` for full-disk mosaics.
    spectral_windows : `str` or iterable of `str`, optional
        One or more raster window names. The default (``None``) reads all windows.
        Images are unaffected.
    uncertainty : `bool`, optional
        Compute uncertainties for IRIS pixels. Requires ``memmap=False``.
        Defaults to `False`.
    memmap : `bool`, optional
        Read pixels on demand without applying FITS scaling. IRIS data retain their
        raw values. AIA and Hinode/SOT data keep their original units. Keep the files
        in place while using the cubes. Gzip files are decompressed into memory.
        Defaults to `False`.
    allow_errors : `bool`, optional
        Warn and skip unreadable files or archives. If the raster fails to load,
        skip the whole raster. Defaults to `False`.
    revert_v34 : `bool`, optional
        Keep V34 raster steps in acquisition order. By default, `irispy.io.read_raster`
        reverses them.
    extract_dir : `str` or `pathlib.Path`, optional
        Folder for extracted archives. Defaults to the irispy cache. See
        :ref:`irispy-known-issues-extracted-archives`.

    Returns
    -------
    `ndcube.NDCollection`
        A collection even for one product. The ``"raster"`` entry holds a
        `~irispy.spectrograph.RasterCollection` keyed by spectral window.
        Images use the passband or measured quantity, with the filename added
        to distinguish repeated names. Only products present in the files appear.

    Raises
    ------
    ValueError
        If the window selection is empty or both ``memmap`` and ``uncertainty`` are true.
        Also raised for multiple observations, full-disk mosaics or no readable Level 2 data.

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
    # Invalid options must fail before extraction, even with allow_errors=True.
    _check_uncertainty(memmap=memmap, uncertainty=uncertainty)
    spectral_windows = _window_names(spectral_windows)
    given = [filenames] if isinstance(filenames, (str, bytes, Path)) else list(filenames)
    images, scans = [], []
    observation = None
    for file in _observation_files(given, extract_dir, allow_errors):
        if "IRISMosaic_" in file.name:
            msg = f"{file} is a full-disk mosaic. Read it with irispy.io.read_mosaic."
            raise ValueError(msg)
        try:
            product, current = _identify_file(file)
        except Exception as error:
            if not allow_errors:
                raise
            log.warning(f"File {file} failed to load with {error}")
            continue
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
        try:
            products["raster"] = read_raster(
                scans,
                spectral_windows=spectral_windows,
                memmap=memmap,
                uncertainty=uncertainty,
                revert_v34=revert_v34,
            )
        except Exception as error:
            if not allow_errors:
                raise
            log.warning(f"Raster failed to load with {error}")
    for file in images:
        try:
            cube = read_sji(file, memmap=memmap, uncertainty=uncertainty)
            products[_image_key(cube.meta, file, products)] = cube
        except Exception as error:
            if not allow_errors:
                raise
            log.warning(f"File {file} failed to load with {error}")
    if not products:
        msg = f"No supported IRIS files were loaded from {', '.join(map(str, given)) or '[]'}."
        raise ValueError(msg)
    return NDCollection(products.items())
