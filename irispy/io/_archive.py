"""
Cache extracted Level 2 archives for the observation and raster readers.
"""

import os
import gzip
import json
import zlib
import hashlib
import tarfile
from pathlib import Path

from filelock import FileLock

from astropy.config.paths import get_cache_dir

__all__ = []

_MARKER = ".irispy-extracted.json"


def _download_error(filename, reason):
    """
    Name the original download when a cached FITS file is incomplete.
    """
    filename = Path(filename)
    download = "the file"
    for folder in filename.parents:
        if (folder / _MARKER).is_file():
            # Cache folders are named after the archive with a path hash appended.
            download = folder.name.rsplit("-", 1)[0] + ".tar.gz"
            break
    return (
        f"{filename} {reason}. Download {download} again. "
        "If the problem persists, report the observation ID, filename and error to the IRIS team."
    )


def _extract_tarfile(filename, extract_dir=None, *, present=()):
    """
    Extract the members without a loose copy and return their paths.

    Each archive has its own cache folder, even when two have the same name. Reuse files
    only while the archive is unchanged and each file has its full size.
    """

    def needed(name):
        return Path(name).name.removesuffix(".gz") not in present

    def missing_members(archive):
        for member in archive:
            if not member.isfile():
                continue
            # The data filter strips leading slashes from member names.
            name = member.name.lstrip("/" + os.sep)
            if files.get(name) is not None:
                continue
            if needed(name):
                files[name] = member.size
                yield member
            else:
                # A later call may request the archive without the loose copy.
                files[name] = None
        # tarfile stops at the first of two zero blocks. Finish reading to check the gzip checksum.
        if archive.fileobj.read(tarfile.BLOCKSIZE) != bytes(tarfile.BLOCKSIZE):
            msg = "Missing end of tar archive"
            raise tarfile.ReadError(msg)
        while archive.fileobj.read(65536):
            pass

    filename = Path(filename)
    root = Path(get_cache_dir("irispy") if extract_dir is None else extract_dir)
    stem = filename.name.removesuffix(".tar.gz")
    digest = hashlib.sha1(os.fsencode(filename.resolve()), usedforsecurity=False).hexdigest()[:8]
    target = root / f"{stem}-{digest}"
    target.mkdir(parents=True, exist_ok=True)
    # A waiting reader must check the cache after the first reader finishes extracting.
    with FileLock(target / ".irispy-extracted.lock"):
        marker = target / _MARKER
        source = [filename.stat().st_size, filename.stat().st_mtime_ns]
        files = {}
        if marker.is_file():
            try:
                extracted = json.loads(marker.read_text())
            except ValueError:
                extracted = {}
            if extracted.get("source") == source and isinstance(extracted.get("files"), dict):
                files = extracted["files"]
        if any(
            not (target / name).is_file() or (target / name).stat().st_size != size
            for name, size in files.items()
            if size is not None
        ):
            files = {}
        if not files or any(size is None and needed(name) for name, size in files.items()):
            marker.unlink(missing_ok=True)
            try:
                with tarfile.open(filename) as tar:
                    tar.extractall(target, members=missing_members(tar), filter="data")
            except (EOFError, gzip.BadGzipFile, zlib.error, tarfile.ReadError) as error:
                msg = _download_error(filename, "is incomplete or unreadable")
                raise type(error)(msg) from error
            marker.write_text(json.dumps({"source": source, "files": files}))
    return [target / name for name in files if needed(name)]
