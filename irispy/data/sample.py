"""
This module provides the following sample data files.

When a sample shortname is accessed, the corresponding file is downloaded if needed.
All files can be downloaded by calling :func:`~irispy.data.sample.download_all`.

Sample shortnames
-----------------
.. list-table::
   :widths: auto
   :header-rows: 1

   * - Sample shortname
     - Name of downloaded file
"""

import os
from pathlib import Path

import sunpy
from sunpy.util.parfive_helpers import Downloader

_BASE_URLS = (
    "https://github.com/sunpy/data/raw/main/irispy-lmsal/",
    "http://data.sunpy.org/irispy-lmsal/",
)
_SAMPLE_DATA = {
    "RASTER_FITS": "iris_l2_20211001_060925_3683602040_raster_t000_r00000.fits",
    "RASTER_TAR": "iris_l2_20211001_060925_3683602040_raster.tar.gz",
    "SJI_1330": "iris_l2_20211001_060925_3683602040_SJI_1330_t000.fits.gz",
    "SJI_1400": "iris_l2_20211001_060925_3683602040_SJI_1400_t000.fits.gz",
    "SJI_2796": "iris_l2_20211001_060925_3683602040_SJI_2796_t000.fits.gz",
    "SJI_2832": "iris_l2_20211001_060925_3683602040_SJI_2832_t000.fits.gz",
}
# Add a table row to the module docstring for each sample file
for _keyname, _filename in _SAMPLE_DATA.items():
    __doc__ += f"   * - ``{_keyname}``\n     - {_filename}\n"

__all__ = ["download_all", *_SAMPLE_DATA]  # NOQA: PLE0604


# See PEP 562 (https://peps.python.org/pep-0562/) for module-level __dir__() and __getattr__()
def __dir__():
    return __all__


def __getattr__(name):
    if name not in _SAMPLE_DATA:
        msg = f"module '{__name__}' has no attribute '{name}'"
        raise AttributeError(msg)
    return _get_sample_files([name])[0]


def _get_sample_files(names):
    # SUNPY_SAMPLEDIR is sunpy's override for tox, not a user option
    folder = Path(os.environ.get("SUNPY_SAMPLEDIR") or sunpy.config.get("downloads", "sample_dir")).expanduser()
    paths = [folder / _SAMPLE_DATA[name] for name in names]
    errors = []
    for base_url in _BASE_URLS:
        if missing := [path.name for path in paths if not path.exists()]:
            downloader = Downloader(progress=True)
            for filename in missing:
                downloader.enqueue_file(base_url + filename, path=folder, filename=filename)
            errors += [f"{error.url}: {error.exception}" for error in downloader.download().errors]
    if missing := [path.name for path in paths if not path.exists()]:
        msg = f"Could not download {', '.join(missing)}:\n" + "\n".join(errors)
        raise RuntimeError(msg)
    return paths


def download_all():
    """
    Download the sample files that are not on disk yet.
    """
    _get_sample_files(_SAMPLE_DATA)
