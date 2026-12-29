import logging
import importlib
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pooch
import pytest
from scipy.io import readsav

from astropy.config.paths import temporary_cache_dir_path
from astropy.io import fits

from irispy.data.test import get_test_filepath
from irispy.io.sji import read_sji
from irispy.io.spectrograph import _RasterFile, read_raster
from irispy.utils.constants import SATURATION_LIMIT
from irispy.utils.response import _record_to_dict

console_logger = logging.getLogger()
console_logger.setLevel("INFO")
# Don't import pytest_remotedata because that can do things to the
# entrypoints code in pytest.
remotedata_spec = importlib.util.find_spec("pytest_remotedata")
HAVE_REMOTEDATA = remotedata_spec is not None
# Force MPL to use non-gui backends for testing.
mpl.use("Agg")


def pytest_runtest_setup(item):
    """
    Pytest hook to skip all tests that have the mark 'remotedata' if the
    pytest_remotedata plugin is not installed.
    """
    if isinstance(item, pytest.Function) and "remote_data" in item.keywords and not HAVE_REMOTEDATA:
        pytest.skip("skipping remotedata tests as pytest-remotedata is not installed")

    # Confirm that the pyplot figure stack is empty before the test
    if plt.get_fignums():
        msg = f"There are stale pyplot figures prior to running {item.name}"
        raise UserWarning(msg)


def pytest_runtest_teardown(item):
    # Clear the pyplot figure stack if it is not empty after the test
    # Passing "-o log_cli=true" to pytest on the command line shows these log messages
    if plt.get_fignums():
        msg = f"Removing {len(plt.get_fignums())} pyplot figure(s) left open by {item.name}"
        console_logger.info(msg)
        plt.close("all")


@pytest.fixture(autouse=True)
def _temp_irispy_cache(tmp_path):
    # Tar files are extracted into the irispy cache folder: keep the tests out of the user's.
    with temporary_cache_dir_path(tmp_path, namespace="irispy"):
        yield


@pytest.fixture(scope="session")
def idl_environment():
    hissw = pytest.importorskip("hissw.environment", reason="Live comparisons require hissw.Environment")
    try:
        env = hissw.Environment(ssw_packages=["iris", "hinode/eis"], ssw_paths=["iris", "eis"])
        env.run("")
    except Exception as exc:  # NOQA: BLE001
        pytest.skip(f"SolarSoft IDL is unavailable: {exc}")
    return env


@pytest.fixture
def idl_response():
    """
    Read the IDL response file and return it as a dictionary.

    This file was created from the IDL code calling:
    ``iris_get_response('2025-08-05T22:25:04.723')``
    on 05/08/2025 using response version 9.
    """
    idl_response = readsav(
        get_test_filepath("iris_response_2025_08_05T22_25_04_723.sav"), python_dict=True, verbose=False
    )
    return _record_to_dict(idl_response["iris_response"][0])


@pytest.fixture
def remote_raster_scanning_tar():
    return pooch.retrieve(
        "https://github.com/LM-SAL/irispy-data/releases/download/v1/iris_l2_20250613_123658_3620107423_raster.tar.gz",
        known_hash="756ca99cbdfafca2a97c3e357a9e8ab1bc897bca6991f6e0fa42ac2717d5b05a",
    )


@pytest.fixture
def sns_sg_file():
    return get_test_filepath("sns/iris_l2_20210905_001833_3620258102_raster_t000_r00000_test.fits")


@pytest.fixture
def clipped_raster(tmp_path, sns_sg_file):
    filename = tmp_path / "clipped.fits"
    with fits.open(sns_sg_file, memmap=False) as hdul:
        hdul[1].data[0, 20, 12] = SATURATION_LIMIT.value  # A measured pixel near C II 1335.71 Å.
        hdul.writeto(filename)
    return read_raster(filename, uncertainty=True)


@pytest.fixture
def unscaled_si_iv(bursts_si_iv_file):
    return read_raster(bursts_si_iv_file, memmap=True)["Si IV 1403"][0]


@pytest.fixture
def si_iv_scans(raster_sg_files):
    raster = read_raster(raster_sg_files[:2], spectral_windows="Si IV 1403", uncertainty=True)
    return raster["Si IV 1403"][:, :2, 60:62, 6:23]


@pytest.fixture
def sns_sji_1330_file():
    return get_test_filepath("sns/iris_l2_20210905_001833_3620258102_SJI_1330_t000_test.fits")


@pytest.fixture
def sns_sji_1400_file():
    return get_test_filepath("sns/iris_l2_20210905_001833_3620258102_SJI_1400_t000_test.fits")


@pytest.fixture
def sns_sji_2796_file():
    return get_test_filepath("sns/iris_l2_20210905_001833_3620258102_SJI_2796_t000_test.fits")


@pytest.fixture
def sns_sji_2832_file():
    return get_test_filepath("sns/iris_l2_20210905_001833_3620258102_SJI_2832_t000_test.fits")


@pytest.fixture
def sns_sjicube_1330():
    return read_sji(get_test_filepath("sns/iris_l2_20210905_001833_3620258102_SJI_1330_t000_test.fits"))


@pytest.fixture
def sns_sjicube_1400():
    return read_sji(get_test_filepath("sns/iris_l2_20210905_001833_3620258102_SJI_1400_t000_test.fits"))


@pytest.fixture
def sns_sjicube_2796():
    return read_sji(get_test_filepath("sns/iris_l2_20210905_001833_3620258102_SJI_2796_t000_test.fits"))


@pytest.fixture
def sns_sjicube_2832():
    return read_sji(get_test_filepath("sns/iris_l2_20210905_001833_3620258102_SJI_2832_t000_test.fits"))


@pytest.fixture
def raster_sg_file():
    return get_test_filepath(
        "raster/iris_l2_20140329_140938_3860258481_raster/iris_l2_20140329_140938_3860258481_raster_t000_r00000_test.fits"
    )


@pytest.fixture
def raster_step_reads(monkeypatch):
    reads = []
    getitem = _RasterFile.__getitem__

    def record_read(self, step):
        reads.append((self.filename.name, step))
        return getitem(self, step)

    monkeypatch.setattr(_RasterFile, "__getitem__", record_read)
    return reads


@pytest.fixture
def raster_sg_files():
    from irispy.data.test import ROOTDIR  # NOQA: PLC0415

    files = (Path(ROOTDIR) / "raster/iris_l2_20140329_140938_3860258481_raster").glob(
        "iris_l2_20140329_140938_3860258481_raster_t000_*.fits"
    )
    return sorted([get_test_filepath(file) for file in files])


@pytest.fixture
def raster_sji_1400_file():
    return get_test_filepath("raster/iris_l2_20230408_110821_3880012095_SJI_1400_t000_test.fits")


@pytest.fixture
def raster_sji_2796_file():
    return get_test_filepath("raster/iris_l2_20230408_110821_3880012095_SJI_2796_t000_test.fits")


@pytest.fixture
def raster_sji_2832_file():
    return get_test_filepath("raster/iris_l2_20230408_110821_3880012095_SJI_2832_t000_test.fits")


@pytest.fixture
def dust_sji_2796_file():
    return get_test_filepath("dust/iris_l2_20190408_043006_3882010194_SJI_2796_t000_test.fits")


@pytest.fixture
def dust_sji_2832_file():
    return get_test_filepath("dust/iris_l2_20190112_053116_3882010194_SJI_2832_t000_test.fits")


@pytest.fixture
def dust_sji_2796_summed_file():
    return get_test_filepath("dust/iris_l2_20150613_103915_3660067330_SJI_2796_t000_test.fits")


@pytest.fixture
def bursts_si_iv_file():
    return get_test_filepath("bursts/iris_l2_20130902_182935_4000005156_raster_t000_r00000_si_iv_test.fits")


@pytest.fixture
def bursts_sji_1400_file():
    return get_test_filepath("bursts/iris_l2_20130902_163935_4000255147_SJI_1400_t000_test.fits")


@pytest.fixture(scope="module")
def bursts_si_iv_raster():
    return read_raster(
        get_test_filepath("bursts/iris_l2_20130902_182935_4000005156_raster_t000_r00000_si_iv_test.fits")
    )["Si IV 1403"]


@pytest.fixture(scope="module")
def bursts_sjicube_1400():
    return read_sji(get_test_filepath("bursts/iris_l2_20130902_163935_4000255147_SJI_1400_t000_test.fits"))


@pytest.fixture
def sot_fg_file():
    return get_test_filepath("sot/sot_l2_20150830_070953_3603259402_20150830100400_Gband4305_FG_test.fits")


@pytest.fixture
def sot_mg_file():
    return get_test_filepath("sot/sot_l2_20160108_191211_3680100932_20160108181400_TFNaI5896_MG_test.fits")


@pytest.fixture
def sot_sp_file():
    return get_test_filepath("sot/sotsp_l2_20160108_191211_3680100932_20160108_185006_blapp_index_test.fits")


@pytest.fixture
def aia_1700_file():
    return get_test_filepath("aia/aia_l2_20170305_164021_3620106076_1700_test.fits")


@pytest.fixture
def v34_sg_file():
    return get_test_filepath("v34/iris_l2_20260206_210853_3460104433_raster_t000_r00000_test.fits")
