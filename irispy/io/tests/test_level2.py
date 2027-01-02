import io
import os
import re
import shutil
from pathlib import Path

import pytest

from astropy.io import fits

from irispy.data.test import get_test_filepath
from irispy.io import read_observation, read_sji
from irispy.io._level2 import _classify
from irispy.io.spectrograph import read_raster

# The cards of a Level 3 file made by iris_make_fits_level3: INSTRUME stays "IRIS", the level is 3.
LEVEL3_CARDS = {"INSTRUME": "IRIS", "DATA_LEV": 3.0, "LVL_NUM": 3.0, "OBSID": "3630104144"}


@pytest.fixture
def level3_file(tmp_path):
    filename = tmp_path / "iris_l3_20150917_073915_3630104144_t000_HI6563_im.fits"
    fits.PrimaryHDU(header=fits.Header(LEVEL3_CARDS)).writeto(filename)
    return filename


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        ("sns_sji_1330_file", ("SJI", 2.0)),
        ("aia_1700_file", ("SJI", 2.0)),
        ("sot_sp_file", ("SJI", 2.0)),
        ("raster_sg_file", ("raster", 2.0)),
        ("level3_file", ("SJI", 3.0)),
    ],
)
def test_classify(request, fixture, expected):
    assert _classify(fits.getheader(request.getfixturevalue(fixture))) == expected


def test_classify_other_files():
    mosaic = get_test_filepath("mosaic/IRISMosaic_20150222_MgIIk_test.fits")
    assert _classify(fits.getheader(mosaic)) == (None, None)
    assert _classify(fits.Header()) == (None, None)
    assert _classify(fits.Header({"TELESCOP": "SDO/AIA", "INSTRUME": "AIA_3", "LVL_NUM": 1.0})) == ("SJI", 1.0)


@pytest.mark.parametrize("kind", ["text file", "level 3 file"])
def test_read_observation_not_level_2(tmp_path, level3_file, kind):
    path = {"text file": tmp_path / "notes.txt", "level 3 file": level3_file}[kind]
    if kind == "text file":
        path.write_text("not a FITS file")

    with pytest.raises(ValueError, match=re.escape(f"{path} is not an IRIS Level 2 file")):
        read_observation(path)


@pytest.mark.parametrize(
    ("reader", "product", "wrong_fixture"),
    [(read_sji, "SJI", "sns_sg_file"), (read_raster, "raster", "sns_sji_1330_file")],
)
def test_readers_other_products_and_levels(request, level3_file, reader, product, wrong_fixture):
    wrong_file = request.getfixturevalue(wrong_fixture)
    for path in (wrong_file, level3_file):
        message = re.escape(f"{path} is not an IRIS Level 2 {product} file")
        with pytest.raises(ValueError, match=message):
            reader(path)


@pytest.mark.parametrize(
    ("reader", "file_fixture"),
    [(read_sji, "sns_sji_1400_file"), (read_raster, "sns_sg_file"), (read_observation, "sns_sg_file")],
)
def test_readers_not_a_path(request, reader, file_fixture):
    filename = request.getfixturevalue(file_fixture)
    data = Path(filename).read_bytes()
    with fits.open(filename) as hdus, io.BytesIO(data) as stream:
        for source in (hdus, stream, data):
            with pytest.raises(TypeError, match=type(source).__name__):
                reader(source)
        if reader is not read_sji:  # The other readers also take a list of paths.
            with pytest.raises(TypeError, match="HDUList"):
                reader([filename, hdus])
        assert stream.tell() == 0
        assert not hdus.fileinfo(0)["file"].closed


def test_read_raster_empty_list():
    with pytest.raises(ValueError, match="filenames is empty"):
        read_raster([])


# read_observation reads a folder, so only the single-file readers reject one
@pytest.mark.parametrize(
    ("reader", "product", "kind"),
    [
        (read_observation, "file", "text file"),
        (read_sji, "SJI file", "directory"),
        (read_sji, "SJI file", "text file"),
        (read_raster, "raster file", "directory"),
        (read_raster, "raster file", "text file"),
    ],
)
def test_readers_not_fits(tmp_path, sns_sg_file, reader, product, kind):
    # The reader opens this path because it has the suffix of a FITS file
    path = tmp_path / "x.fits"
    if kind == "directory":
        path.mkdir()
    else:
        path.write_text("not a FITS file")
    message = re.escape(f"{path} is not an IRIS Level 2 {product}")

    with pytest.raises(ValueError, match=message) as excinfo:
        reader(path)
    # The error from opening it is chained
    assert isinstance(excinfo.value.__context__, (OSError, ValueError))
    if reader is read_raster:
        # Several files are opened first, to order them by DATE_OBS
        with pytest.raises(ValueError, match=message):
            reader([sns_sg_file, path])


@pytest.mark.parametrize("reader", [read_observation, read_sji, read_raster])
@pytest.mark.parametrize(
    ("kind", "error"),
    [("missing file", FileNotFoundError), ("missing folder", FileNotFoundError), ("unreadable file", PermissionError)],
)
def test_readers_os_error(tmp_path, sns_sg_file, reader, kind, error):
    path = tmp_path / ("obs" if kind == "missing folder" else Path(sns_sg_file).name)
    if kind == "unreadable file":
        if os.name == "nt" or os.geteuid() == 0:
            pytest.skip("Windows and root read a file without read permission")
        shutil.copy(sns_sg_file, path)
        path.chmod(0)

    with pytest.raises(error):
        reader(path)
    if reader is read_raster:
        # Several files are opened first, to order them by DATE_OBS
        with pytest.raises(error):
            reader([sns_sg_file, path])


def test_read_raster_wrong_file_in_list(sns_sg_file, sns_sji_1330_file):
    with pytest.raises(ValueError, match=re.escape(f"{sns_sji_1330_file} is not an IRIS Level 2 raster file")):
        read_raster([sns_sg_file, sns_sji_1330_file])
