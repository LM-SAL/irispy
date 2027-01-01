"""
Check Level 2 reader options, identify products from their FITS headers and calculate
exposure midpoints.
"""

import gzip
import zlib
import warnings
from os import SEEK_END, PathLike
from pathlib import Path
from contextlib import ExitStack, contextmanager

import numpy as np

from astropy.io import fits
from astropy.time import Time
from astropy.utils.exceptions import AstropyUserWarning

from irispy.io._archive import _download_error

__all__ = []

_SHORT_FILE_WARNINGS = ("File may have been truncated", "Error validating header for HDU #")


def _file_path(filename):
    # Dask reopens the file without Astropy's automatic expansion of "~".
    return Path(filename).expanduser()


def _file_paths(filenames):
    # Streams and HDU lists are iterable. Reject them without reading their contents.
    if isinstance(filenames, (str, bytes, PathLike, fits.HDUList)) or hasattr(filenames, "read"):
        return [_file_path(filenames)]
    return [_file_path(filename) for filename in filenames]


@contextmanager
def _fits_errors(filename, product=None):
    """
    Replace errors from reading the FITS headers with ones that say what is wrong with
    the file.
    """
    try:
        yield
    except AstropyUserWarning as error:
        if not str(error).startswith(_SHORT_FILE_WARNINGS):
            raise
        msg = _download_error(filename, "has an incomplete FITS header or data array")
        raise EOFError(msg) from error
    except (EOFError, gzip.BadGzipFile, zlib.error) as error:
        msg = _download_error(filename, "is incomplete or corrupt")
        raise type(error)(msg) from error
    except (OSError, ValueError, TypeError):
        _check_level2(filename, None, product)


@contextmanager
def _open_level2(filename, product):
    with ExitStack() as files:
        # Astropy can warn about a short file before it returns the open HDU list.
        with _fits_errors(filename, product), warnings.catch_warnings():
            for message in _SHORT_FILE_WARNINGS:
                warnings.filterwarnings("error", message, AstropyUserWarning)
            stream = files.enter_context(filename.open("rb"))
            hdulist = files.enter_context(
                fits.open(stream, memmap=False, decompress_in_memory=True, lazy_load_hdus=False)
            )
        _check_level2(filename, hdulist[0].header, product)
        # Astropy only checks the length of uncompressed files. The gzip data are already in memory.
        last = hdulist[-1].fileinfo()
        if last["file"].compression:
            last["file"].seek(0, SEEK_END)
            if last["file"].tell() < last["datLoc"] + last["datSpan"]:
                msg = _download_error(filename, "has an incomplete FITS data array")
                raise EOFError(msg)
        # Older Level 2 files contain unquoted NAN values. Read them as the string "NAN", as IDL does.
        hdulist[0].verify("silentfix")
        yield hdulist


def _exposure_midpoints(header, auxiliary, exposure_key):
    """
    Return the midpoint of each exposure: ``STARTOBS`` plus the auxiliary ``TIME`` and
    half of the exposure time.
    """
    data, columns = auxiliary.data, auxiliary.header
    seconds = data[:, columns["TIME"]] + data[:, columns[exposure_key]] / 2
    # TIME does not count leap seconds (irisl12_savespectraldata.pro), and neither does datetime64
    midpoints = np.datetime64(header["STARTOBS"]) + np.rint(seconds * 1e9).astype("timedelta64[ns]")
    return Time(np.datetime_as_string(midpoints))


def _window_names(spectral_windows):
    if spectral_windows is None:
        return None
    # Look up a number, such as 2796, like a name, because the error for an unknown name lists the windows
    names = (spectral_windows,) if isinstance(spectral_windows, (str, int)) else tuple(spectral_windows)
    if not names or "" in names:
        msg = "Pass at least one window name to spectral_windows or use None for all windows."
        raise ValueError(msg)
    return names


def _classify(header):
    """
    Return ``(product, level)`` for the primary header of an IRIS data file.

    Parameters
    ----------
    header : `astropy.io.fits.Header`
        The primary header.

    Returns
    -------
    `tuple`
        ``product`` is ``"SJI"`` for slit-jaw images and the AIA and Hinode/SOT cubes
        supplied with IRIS observations, ``"raster"`` for spectrograph files and `None`
        for anything else, such as a full-disk mosaic. ``level`` is the data level from
        ``DATA_LEV`` (``LVL_NUM`` when missing), `None` when the header has neither.
    """
    instrume = str(header.get("INSTRUME", ""))
    if instrume == "SPEC":
        product = "raster"
    elif instrume in ("SJI", "IRIS") or instrume.startswith(("AIA", "SOT")):
        # Level 3 files also have INSTRUME="IRIS", so the caller must check the level too.
        product = "SJI"
    else:
        product = None
    return product, header.get("DATA_LEV", header.get("LVL_NUM"))


def _check_level2(file, header, product=None):
    """
    Identify the Level 2 product or explain why the file cannot be read.

    Parameters
    ----------
    file : `pathlib.Path`
        Path to the file.
    header : `astropy.io.fits.Header` or `None`
        Its primary header; `None` for a file that is not FITS.
    product : `str`, optional
        ``"SJI"`` or ``"raster"`` when the file must be of that product.
    """
    if header is None and not file.is_dir():
        # Open the file, so that a missing or unreadable path raises its usual error
        with file.open("rb") as stream:
            signature = stream.read(8)
        # Tell an incomplete download apart from a file that is not FITS.
        if file.name.endswith((".fits", ".fits.gz")) and (
            signature in (b"", b"SIMPLE  ") or signature.startswith(b"\x1f\x8b")
        ):
            msg = _download_error(file, "has an incomplete FITS header")
            raise EOFError(msg)
    found, level = _classify(header) if header is not None else (None, None)
    if found is None or level != 2 or product not in (None, found):
        expected = f"{product} file" if product else "file"
        msg = f"{file} is not an IRIS Level 2 {expected}"
        raise ValueError(msg)
    return found
