"""
Check Level 2 reader options and identify products from their FITS headers.
"""

import gzip
import zlib
import warnings
from os import SEEK_END, PathLike
from pathlib import Path
from contextlib import ExitStack, contextmanager

from astropy.io import fits
from astropy.utils.exceptions import AstropyUserWarning

from irispy.io._archive import _download_error

__all__ = []

_SHORT_FILE_WARNINGS = ("File may have been truncated", "Error validating header for HDU #")


def _file_path(filename):
    if not isinstance(filename, (str, PathLike)):
        msg = f"Expected a file path, got {type(filename).__name__}."
        raise TypeError(msg)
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
    Handle file errors only while reading FITS headers.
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
def _open_level2(filename, product, *, memmap):
    with ExitStack() as files:
        # Astropy can warn about a short file before it returns the open HDU list.
        with _fits_errors(filename, product), warnings.catch_warnings():
            for message in _SHORT_FILE_WARNINGS:
                warnings.filterwarnings("error", message, AstropyUserWarning)
            stream = files.enter_context(filename.open("rb"))
            hdulist = files.enter_context(
                fits.open(
                    stream,
                    memmap=memmap,
                    do_not_scale_image_data=memmap,
                    decompress_in_memory=True,
                    lazy_load_hdus=False,
                )
            )
        _check_level2(filename, hdulist[0].header, product)
        # Astropy checks the length of plain FITS files only. The gzip data are already in memory.
        last = hdulist[-1].fileinfo()
        if last["file"].compression:
            last["file"].seek(0, SEEK_END)
            if last["file"].tell() < last["datLoc"] + last["datSpan"]:
                msg = _download_error(filename, "has an incomplete FITS data array")
                raise EOFError(msg)
        # Older Level 2 files contain unquoted NAN values. Read them as the string "NAN", as IDL does.
        hdulist[0].verify("silentfix")
        yield hdulist


def _check_uncertainty(*, memmap, uncertainty):
    if memmap and uncertainty:
        msg = "uncertainty=True requires memmap=False. Use uncertainty=False to read raw data."
        raise ValueError(msg)


def _window_names(spectral_windows):
    if spectral_windows is None:
        return None
    names = (spectral_windows,) if isinstance(spectral_windows, str) else tuple(spectral_windows)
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
        # Level 3 files also have INSTRUME="IRIS"; the level tells them apart.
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
        # A missing or unreadable path raises what opening it raises, as in irispy 0.9.1
        with file.open("rb") as stream:
            signature = stream.read(8)
        # A broken FITS or gzip download needs different advice from an unrelated input.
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
