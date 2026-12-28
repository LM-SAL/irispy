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
        if not files or not all(
            (target / name).is_file() and (target / name).stat().st_size == size
            for name, size in files.items()
            if needed(name)
        ):
            marker.unlink(missing_ok=True)
            with tarfile.open(filename) as tar:
                members = (member for member in tar if needed(member.name))
                tar.extractall(target, members=members, filter="data")
                # Record skipped files with no size so a later request for the full archive extracts them.
                # The data filter strips leading slashes from member names.
                files = {
                    member.name.lstrip("/" + os.sep): member.size if needed(member.name) else None
                    for member in tar.getmembers()
                    if member.isfile()
                }
            marker.write_text(json.dumps({"source": source, "files": files}))
    return [target / name for name in files if needed(name)]
