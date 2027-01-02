import io
import os
import re
import gzip
import time
import shutil
import tarfile
from pathlib import Path
from functools import partial
from concurrent.futures import ThreadPoolExecutor

import dask.array as da
import numpy as np
import pytest

from astropy.config.paths import get_cache_dir_path
from astropy.io import fits

from ndcube import NDCollection

from irispy.data.test import ROOTDIR, get_test_filepath
from irispy.io._archive import _extract_tarfile
from irispy.io.observation import fits_info, read_observation
from irispy.io.sji import read_sji
from irispy.io.spectrograph import read_raster
from irispy.sji import SOTCube


def _write_archive(path, members):
    path.parent.mkdir(exist_ok=True)
    with tarfile.open(path, "w:gz", compresslevel=1) as tar:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return path


@pytest.mark.parametrize(
    ("reader", "file_fixture"),
    [
        (partial(read_sji, lazy=True), "bursts_sji_1400_file"),
        (read_observation, "bursts_sji_1400_file"),
        (read_raster, "v34_sg_file"),
    ],
)
def test_read_gzip_once(request, tmp_path, monkeypatch, reader, file_fixture):
    data = Path(request.getfixturevalue(file_fixture)).read_bytes()
    filename = tmp_path / "compressed.fits.gz"
    filename.write_bytes(gzip.compress(data, compresslevel=1))
    inflated = []
    read = gzip._GzipReader.read

    def tracked_read(self, size=-1):
        inflated.append(read(self, size))
        return inflated[-1]

    monkeypatch.setattr(gzip._GzipReader, "read", tracked_read)
    monkeypatch.setattr(gzip._GzipReader, "_rewind", lambda _: pytest.fail("decompressed the file again"))
    reader(filename)
    # read_observation reads the primary header before decompressing the full file.
    assert sum(map(len, inflated)) < 1.5 * len(data)


@pytest.mark.parametrize(
    ("file_fixture", "description"),
    [
        ("sns_sji_1330_file", "SJI 1330 (1310 - 1350 AA)"),
        ("aia_1700_file", "1700"),
        ("sot_fg_file", "G band 4305"),
        ("sot_sp_file", "6302A"),
    ],
)
def test_fits_info_narrow_terminal(capsys, monkeypatch, request, file_fixture, description):
    monkeypatch.setenv("COLUMNS", "40")
    fits_info(request.getfixturevalue(file_fixture))
    out = capsys.readouterr().out
    image, auxiliary = out.splitlines()[5:7]
    assert image.endswith(f" {description}")
    assert auxiliary.endswith(" Auxiliary data")
    assert "..." not in out


def test_fits_info_short_terminal(capsys, monkeypatch, raster_sg_files):
    file = Path(raster_sg_files[0])
    for variable, value in {"LINES": "10", "HOME": file.parent, "USERPROFILE": file.parent}.items():
        monkeypatch.setenv(variable, str(value))
    fits_info(f"~/{file.name}")
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"Filename: {file}"
    with fits.open(file) as hdulist:
        assert len(out) == 5 + len(hdulist)


def test_read_observation_keep_v34_order(v34_sg_file):
    flipped, observed = (
        read_observation(v34_sg_file, keep_v34_order=keep)["raster"]["C II 1336"] for keep in (False, True)
    )
    assert (observed.time[:, 0] < observed.time[:, -1]).all()
    np.testing.assert_array_equal(flipped.data, observed.data[:, ::-1])


def test_read_observation_options(sns_sg_file, sns_sji_1400_file):
    # An iterator of window names can be read only once.
    options = {"spectral_windows": iter(["Si IV 1403"]), "lazy": True, "uncertainty": True}
    file_counts = []
    options["progress"] = lambda files: file_counts.append(len(files)) or files
    obs = read_observation([sns_sg_file, sns_sji_1400_file], **options)
    assert file_counts == [1, 1]
    assert isinstance(obs, NDCollection)
    assert list(obs["raster"]) == ["Si IV 1403"]
    for cube in (obs["raster"]["Si IV 1403"], obs["SJI_1400"]):
        assert isinstance(cube.data, da.Array)
        assert isinstance(cube.uncertainty.array, da.Array)


def test_read_observation_duplicate_paths(tmp_path, monkeypatch, sns_sg_file):
    # These four paths lead to one file. Reading it more than once would raise for duplicate exposure times.
    link = tmp_path / "link.fits"
    link.symlink_to(sns_sg_file)
    monkeypatch.chdir(Path(sns_sg_file).parent)
    obs = read_observation([sns_sg_file, Path(sns_sg_file), Path(sns_sg_file).name, link])
    assert obs["raster"]["Si IV 1403"].shape[0] == 1


@pytest.fixture
def downloaded_observation(tmp_path, sns_sg_file, sns_sji_1330_file, sns_sji_1400_file):
    folder = tmp_path / "obs"
    _write_archive(
        folder / "iris_l2_20210905_001833_3620258102_raster.tar.gz",
        {Path(sns_sg_file).name: Path(sns_sg_file).read_bytes()},
    )
    for filename in (sns_sji_1330_file, sns_sji_1400_file):
        image = Path(filename)
        (folder / f"{image.name}.gz").write_bytes(gzip.compress(image.read_bytes(), compresslevel=1))
    # An archive download folder also holds the quick-look movies
    (folder / "iris_l2_20210905_001833_3620258102_movies.tar").touch()
    return folder


def test_read_observation_folder(downloaded_observation):
    assert set(read_observation(downloaded_observation)) == {"raster", "SJI_1330", "SJI_1400"}


def test_read_observation_invalid_spectral_windows(tmp_path, downloaded_observation):
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match=r"spectral_windows.*None"):
        read_observation(downloaded_observation, extract_dir=cache, spectral_windows=[])
    assert not cache.exists()


@pytest.mark.parametrize(
    ("pattern", "damage", "error"),
    [
        ("*.tar.gz", lambda data: data[:0], tarfile.ReadError),
        ("*.tar.gz", lambda data: data[: len(data) // 2], EOFError),
        ("*.tar.gz", lambda data: data[:-8] + bytes(8), gzip.BadGzipFile),
        ("*1330*.fits.gz", lambda data: data[:200], EOFError),
        ("*1330*.fits.gz", lambda data: data[: len(data) // 2], EOFError),
        ("*1330*.fits.gz", lambda data: data[:-8] + bytes(8), gzip.BadGzipFile),
    ],
    ids=["tar-empty", "tar-half", "tar-checksum", "image-start", "image-half", "image-checksum"],
)
def test_read_observation_damaged_download(downloaded_observation, pattern, damage, error):
    path = next(downloaded_observation.glob(pattern))
    path.write_bytes(damage(path.read_bytes()))
    with pytest.raises(error, match=rf"{re.escape(path.name)}.*Download.*IRIS team"):
        read_observation(downloaded_observation)


@pytest.mark.parametrize(
    ("folder", "fixture", "key"),
    [("raster", "sns_sg_file", "raster"), ("SDO", "aia_1700_file", "1700"), ("SOT", "sot_fg_file", "G band 4305")],
)
def test_read_observation_extracted_folders(tmp_path, request, folder, fixture, key):
    filename = Path(request.getfixturevalue(fixture))
    (tmp_path / folder).mkdir()
    # A symlink keeps the FITS name even when the target is named by its content hash.
    (tmp_path / folder / filename.name).symlink_to(shutil.copy(filename, tmp_path / "blob"))
    # A separate analysis folder can contain unrelated products.
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "iris_l2_other.fits").touch()
    assert list(read_observation(tmp_path)) == [key]


def test_read_observation_deconvolved_and_compressed(tmp_path, sns_sji_2796_file):
    image = Path(shutil.copy(sns_sji_2796_file, tmp_path))
    with gzip.open(image.with_suffix(".fits.gz"), "wb") as compressed:
        compressed.write(image.read_bytes())
    deconvolved = image.with_stem(f"{image.stem}_deconvolved")
    shutil.copy(image.with_suffix(".fits.gz"), deconvolved.with_suffix(".fits.gz"))
    keys = {"SJI_2796", f"SJI_2796 ({deconvolved.stem})"}
    assert set(read_observation(tmp_path)) == keys
    shutil.copy(image, deconvolved)
    assert set(read_observation(tmp_path)) == keys


@pytest.fixture
def raster_archive(tmp_path, raster_sg_files):
    members = {Path(filename).name: Path(filename).read_bytes() for filename in raster_sg_files}
    return _write_archive(tmp_path / "iris_l2_20140329_140938_3860258481_raster.tar.gz", members)


def test_read_observation_truncated_archive(tmp_path, raster_archive):
    with tarfile.open(raster_archive) as tar:
        end = tar.getmembers()[1].offset
    # The first scan and the gzip checksum are both valid.
    raster_archive.write_bytes(gzip.compress(gzip.decompress(raster_archive.read_bytes())[:end]))
    with pytest.raises(tarfile.ReadError, match=rf"{re.escape(raster_archive.name)}.*Download"):
        read_observation(raster_archive, extract_dir=tmp_path)


def test_read_raster_extract_in_home_folder(tmp_path, raster_archive, monkeypatch):
    for variable in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(variable, str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert read_raster(raster_archive, extract_dir="~/cache")["Si IV 1403"].shape[0] == 3
    assert (tmp_path / "cache").is_dir()


def test_read_raster_version_of_incomplete_scan(caplog):
    files = [
        get_test_filepath(f"data_gap/iris_l2_20150622_212524_3620104038_raster_t000_r000{n}_test.fits")
        for n in (48, 49)
    ]
    # A missing version in the incomplete scan should not trigger a version mismatch.
    assert fits.getval(files[0], "IPRPVER") > 0
    assert fits.getval(files[1], "IPRPVER") == 0
    with caplog.at_level("WARNING", logger="sunpy"):
        read_raster(files)
    assert "processing versions" not in caplog.text


def test_read_observation_loose_and_archived_scans(tmp_path, caplog):
    # The standalone sample and the archive contain the same scan processed with different versions.
    folder = ROOTDIR / "processing_versions"
    first = folder / "iris_l2_20211001_060925_3683602040_raster_t000_r00000.fits"
    archive = folder / "iris_l2_20211001_060925_3683602040_raster.tar.gz"
    with caplog.at_level("WARNING", logger="sunpy"):
        cube = read_observation(folder, extract_dir=tmp_path)["raster"]["Mg II k 2796"]

    assert cube.shape[0] == 2
    assert cube[0].meta.fits_header["IPRPVER"] == fits.getval(first, "IPRPVER")
    assert caplog.text.count("IPRPVER = 2.55, 2.67") == 1
    assert not list(tmp_path.rglob(first.name))

    archived = read_raster(archive, extract_dir=tmp_path)["Mg II k 2796"]
    assert archived.shape == cube.shape
    assert archived[0].meta.fits_header["IPRPVER"] == cube[1].meta.fits_header["IPRPVER"]


def test_read_observation_folder_without_iris_files(tmp_path):
    (tmp_path / "notes.fits").touch()

    with pytest.raises(ValueError, match=re.escape(f"No supported IRIS files were loaded from {tmp_path}.")):
        read_observation(tmp_path)


@pytest.mark.parametrize("file_fixture", ["raster_sg_file", "bursts_sji_1400_file"])
def test_read_observation_mixed_observations(request, sns_sji_1400_file, file_fixture):
    with pytest.raises(ValueError, match="Read each observation separately"):
        read_observation([request.getfixturevalue(file_fixture), sns_sji_1400_file])


def test_read_observation_damaged_scan_in_archive(tmp_path, raster_sg_file):
    name = Path(raster_sg_file).name
    header = fits.getheader(raster_sg_file).tostring().encode()
    members = {"r00000.fits": Path(raster_sg_file).read_bytes(), name: header}
    archive = _write_archive(tmp_path / "obs_raster.tar.gz", members)
    with pytest.raises(ValueError, match=rf"{re.escape(name)}.*missing.*Download {archive.name}.*IRIS team"):
        read_observation(archive)


@pytest.mark.parametrize(("offset", "error"), [(-2880, EOFError), (0, ValueError), (80, EOFError), (2880, EOFError)])
def test_read_observation_incomplete_image(tmp_path, sns_sji_1400_file, sns_sg_file, offset, error):
    image = tmp_path / Path(sns_sji_1400_file).name
    # Cut before the auxiliary header, at its start, or after its first card or block.
    with fits.open(sns_sji_1400_file) as hdus:
        end = hdus[1].fileinfo()["hdrLoc"] + offset
    image.write_bytes(Path(sns_sji_1400_file).read_bytes()[:end])
    with pytest.raises(error, match=rf"{re.escape(image.name)}.*Download.*IRIS team"):
        read_observation([sns_sg_file, image])


def test_read_sji_incomplete_table_gzip(tmp_path, sns_sji_1400_file):
    image = tmp_path / (Path(sns_sji_1400_file).name + ".gz")
    with fits.open(sns_sji_1400_file) as hdus:
        end = hdus[1].fileinfo()["datLoc"]
    image.write_bytes(gzip.compress(Path(sns_sji_1400_file).read_bytes()[:end]))
    with pytest.raises(EOFError, match=rf"{re.escape(image.name)}.*Download"):
        read_sji(image)


def test_read_observation_sot(tmp_path, sot_mg_file, sot_sp_file):
    # A SOT-SP archive can hold more than one map of a quantity, even with the same filename.
    archive = tmp_path / "iris_l2_20160108_191211_3680100932_SOTSP.tar.gz"
    _write_archive(archive, {f"{i}/sotsp.fits": Path(sot_sp_file).read_bytes() for i in range(4)})
    obs = read_observation([sot_mg_file, str(archive)], extract_dir=tmp_path / "extracted")
    maps = {"6302A B_LOS", "6302A B_LOS (sotsp)", "6302A B_LOS (sotsp, 2)", "6302A B_LOS (sotsp, 3)"}
    assert set(obs) == {"TF Na I 5896", *maps}
    assert all(isinstance(cube, SOTCube) for cube in obs.values())
    assert set(read_observation(sorted((tmp_path / "extracted").rglob("sotsp.fits")))) == maps


def test_read_raster_archive(raster_sg_files, raster_archive):
    expected = read_raster(raster_sg_files)
    for raster in (read_raster(raster_archive), read_observation(raster_archive)["raster"]):
        assert list(raster) == list(expected)
        np.testing.assert_array_equal(raster["Si IV 1403"].data, expected["Si IV 1403"].data)
        np.testing.assert_array_equal(raster["Si IV 1403"].mask, expected["Si IV 1403"].mask)


@pytest.mark.remote_data
def test_read_observation_raster_scanning(remote_raster_scanning_tar):
    returns = read_observation(remote_raster_scanning_tar)["raster"]
    assert len(returns) == 8  # spectral windows
    np.testing.assert_array_equal(
        returns["C II 1336"].shape, (29, 4, 388, 186)
    )  # 29 scans, 4 raster steps, 388 slit rows, 186 wavelengths
    np.testing.assert_array_equal(returns.aligned_dimensions, [29, 4, 388])


def test_extract_tarfile_missing_or_damaged_files(tmp_path):
    archive = _write_archive(tmp_path / "obs_raster.tar.gz", {"a.fits": b"abc", "b.fits": b"abc"})
    files = _extract_tarfile(archive)
    assert [file.name for file in files] == ["a.fits", "b.fits"]
    # An intact file must not be extracted again, because a lazy reader may be using it.
    files[0].write_bytes(b"new")
    for damage in (files[1].touch, files[1].unlink, lambda: files[1].write_bytes(b"ab")):
        damage()
        assert _extract_tarfile(archive) == files
        assert [file.read_bytes() for file in files] == [b"new", b"abc"]
    # Without a readable record, all files are extracted again.
    files[0].with_name(".irispy-extracted.json").write_text("{")
    assert _extract_tarfile(archive) == files
    assert files[0].read_bytes() == b"abc"


def test_extract_tarfile_replaced_archive(tmp_path):
    archive = _write_archive(tmp_path / "obs_raster.tar.gz", {"a.fits": b"old", "b.fits": b"old"})
    files = _extract_tarfile(archive)
    # A reprocessed scan can have the same size and an older modification time.
    _write_archive(archive, {"a.fits": b"new", "b.fits": b"new"})
    os.utime(archive, (1000000000, 1000000000))
    assert _extract_tarfile(archive, present={"a.fits"}) == files[1:]
    assert [file.read_bytes() for file in files] == [b"old", b"new"]
    # Without the loose copy, the outdated file must not be reused.
    assert _extract_tarfile(archive) == files
    assert [file.read_bytes() for file in files] == [b"new", b"new"]


def test_extract_tarfile_archives_of_one_name(tmp_path):
    archives = [
        _write_archive(tmp_path / folder / "obs_raster.tar.gz", {"a.fits": folder.encode()})
        for folder in ("first", "second")
    ]
    files = [_extract_tarfile(archive)[0] for archive in archives]
    assert [file.read_bytes() for file in files] == [b"first", b"second"]
    # The files go to the cache, because the folder of the archive can be read-only.
    assert all(file.is_relative_to(get_cache_dir_path("irispy")) for file in files)


def test_extract_tarfile_concurrent(tmp_path, monkeypatch):
    archive = _write_archive(tmp_path / "obs_raster.tar.gz", {"a.fits": b"abc"})
    extractions = []
    extractall = tarfile.TarFile.extractall

    def slow_extractall(self, *args, **kwargs):
        extractions.append(self.name)
        time.sleep(0.2)
        extractall(self, *args, **kwargs)

    monkeypatch.setattr(tarfile.TarFile, "extractall", slow_extractall)
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(_extract_tarfile, [archive, archive])
    assert first == second
    assert first[0].read_bytes() == b"abc"
    assert len(extractions) == 1
