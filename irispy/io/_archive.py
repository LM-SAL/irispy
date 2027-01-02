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
    Return the message for an incomplete file, which names the file to download again.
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
    Extract a tar archive and return the paths of its files.

    Files named in ``present`` are skipped, as there is already an extracted copy. Each
    archive has its own cache folder, even when two have the same name. Extracted files
    are reused if the archive has not changed and each file has its full size.
    """

    def needed(name):
        return Path(name).name.removesuffix(".gz") not in present

    def missing(name):
        file = target / name
        return needed(name) and not (file.is_file() and file.stat().st_size == files.get(name))

    def missing_members(archive):
        for member in archive:
            if not member.isfile():
                continue
            if missing(member.name):
                files[member.name] = member.size
                yield member
            # List the skipped files too, as a later call may need them.
            files.setdefault(member.name)
        # tarfile stops at the first of two zero blocks. Finish reading to check the gzip checksum.
        if archive.fileobj.read(tarfile.BLOCKSIZE) != bytes(tarfile.BLOCKSIZE):
            msg = "Missing end of tar archive"
            raise tarfile.ReadError(msg)
        while archive.fileobj.read(65536):
            pass

    filename = Path(filename)
    root = Path(get_cache_dir("irispy") if extract_dir is None else extract_dir).expanduser()
    stem = filename.name.removesuffix(".tar.gz")
    digest = hashlib.sha1(os.fsencode(filename.resolve()), usedforsecurity=False).hexdigest()[:8]
    target = root / f"{stem}-{digest}"
    target.mkdir(parents=True, exist_ok=True)
    # Check the cache only after taking the lock, as another process may be extracting the same archive.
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
        if not files or any(map(missing, files)):
            marker.unlink(missing_ok=True)
            try:
                with tarfile.open(filename) as tar:
                    tar.extractall(target, members=missing_members(tar), filter="data")
            except (EOFError, gzip.BadGzipFile, zlib.error, tarfile.ReadError) as error:
                msg = _download_error(filename, "is incomplete or unreadable")
                raise type(error)(msg) from error
            marker.write_text(json.dumps({"source": source, "files": files}))
    return [target / name for name in files if needed(name)]
