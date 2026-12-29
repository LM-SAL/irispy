"""
Cache extracted Level 2 archives for the observation and raster readers.
"""

import os
import json
import hashlib
import tarfile
from pathlib import Path

from filelock import FileLock

from astropy.config.paths import get_cache_dir

__all__ = []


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

    filename = Path(filename)
    root = Path(get_cache_dir("irispy") if extract_dir is None else extract_dir)
    stem = filename.name.removesuffix(".tar.gz")
    digest = hashlib.sha1(os.fsencode(filename.resolve()), usedforsecurity=False).hexdigest()[:8]
    target = root / f"{stem}-{digest}"
    target.mkdir(parents=True, exist_ok=True)
    # A waiting reader must check the cache after the first reader finishes extracting.
    with FileLock(target / ".irispy-extracted.lock"):
        marker = target / ".irispy-extracted.json"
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
            except (EOFError, tarfile.ReadError) as error:
                msg = f"Cannot read archive {filename}: {error}"
                raise type(error)(msg) from error
            marker.write_text(json.dumps({"source": source, "files": files}))
    return [target / name for name in files if needed(name)]
