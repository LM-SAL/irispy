import io
import os
import re
import gzip
import time
import shutil
import tarfile
from pathlib import Path
from collections import Counter
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

import dask.array as da
import numpy as np
import pytest

from astropy.config.paths import get_cache_dir_path
from astropy.io import fits
from astropy.io.fits import file as fits_file

from ndcube import NDCollection

from irispy.data.test import get_test_filepath
from irispy.io._archive import _extract_tarfile
from irispy.io.sji import read_sji
from irispy.io.spectrograph import read_raster
from irispy.io.utils import fits_info, read_observation
from irispy.sji import SOTCube


@pytest.mark.parametrize("memmap", [False, True])
@pytest.mark.parametrize(
    ("source", "reader"),
    [
        ("bursts/iris_l2_20130902_163935_4000255147_SJI_1400_t000_test.fits", read_observation),
        ("bursts/iris_l2_20130902_163935_4000255147_SJI_1400_t000_test.fits", read_sji),
        (
            "raster/iris_l2_20140329_140938_3860258481_raster/iris_l2_20140329_140938_3860258481_raster_t000_r00000_test.fits",
            read_observation,
        ),
        (
            "raster/iris_l2_20140329_140938_3860258481_raster/iris_l2_20140329_140938_3860258481_raster_t000_r00000_test.fits",
            read_raster,
        ),
        # Scaled integers, as most rasters are
        ("v34/iris_l2_20260206_210853_3460104433_raster_t000_r00000_test.fits", read_raster),
    ],
    ids=["sji-observation", "sji-reader", "raster-observation", "raster-reader", "raster-scaled"],
)
def test_decompresses_file_once(tmp_path, monkeypatch, memmap, source, reader):
    source = get_test_filepath(source)
    filename = tmp_path / "compressed.fits.gz"
    with Path(source).open("rb") as original, gzip.open(filename, "wb") as compressed:
        compressed.write(original.read())

    def first_cube(result):
        if isinstance(result, NDCollection):
            if "SJI_1400" in result:
                return result["SJI_1400"]
            return result.get("raster", result)["C II 1336"][0]
        return result

    expected = first_cube(read_observation(source, memmap=memmap))
    inflated = []
    real_read = gzip._GzipReader.read

    def tracked_read(self, size=-1):
        chunk = real_read(self, size)
        inflated.append(len(chunk))
        return chunk

    def unexpected_rewind(_self):
        pytest.fail("The gzip stream was rewound and decompressed again")

    monkeypatch.setattr(gzip._GzipReader, "read", tracked_read)
    monkeypatch.setattr(gzip._GzipReader, "_rewind", unexpected_rewind)

    cube = first_cube(reader(filename, memmap=memmap))

    # read_observation reads the primary header before decompressing the full file.
    assert sum(inflated) < 2 * Path(source).stat().st_size
    np.testing.assert_array_equal(cube.data, expected.data)
    np.testing.assert_array_equal(cube.mask, expected.mask)
    assert cube.unit == expected.unit


@pytest.mark.parametrize(
    ("file_fixture", "description"),
    [
        ("sns_sji_1330_file", "SJI 1330 (1310 - 1350 AA)"),
        ("aia_1700_file", "1700"),
        ("sot_fg_file", "G band 4305"),
        ("sot_sp_file", "6302A"),
    ],
)
def test_fits_info_describes_images_in_a_narrow_terminal(capsys, monkeypatch, request, file_fixture, description):
    monkeypatch.setenv("COLUMNS", "40")
    fits_info(request.getfixturevalue(file_fixture))
    out = capsys.readouterr().out
    image, auxiliary = out.splitlines()[5:7]
    assert image.endswith(f" {description}")
    assert auxiliary.endswith(" Auxiliary data")
    assert "..." not in out


@pytest.mark.parametrize("revert_v34", [False, True])
def test_read_observation_revert_v34(v34_sg_file, revert_v34):
    returns = read_observation(v34_sg_file, spectral_windows="C II 1336", revert_v34=revert_v34)
    cube = returns["raster"]["C II 1336"][0]
    reference = read_raster(v34_sg_file, spectral_windows="C II 1336", revert_v34=revert_v34)
    np.testing.assert_array_equal(cube.data, reference["C II 1336"][0].data)
    np.testing.assert_array_equal(cube.time.jd, reference["C II 1336"][0].time.jd)


def test_read_observation_window_lookup_is_independent_of_images(sns_sg_file, sns_sji_1400_file):
    single = read_observation(sns_sg_file, spectral_windows="Si IV 1403")
    mixed = read_observation([sns_sg_file, sns_sji_1400_file], spectral_windows="Si IV 1403")
    assert list(single["raster"]) == list(mixed["raster"]) == ["Si IV 1403"]
    assert single["raster"]["Si IV 1403"].shape == mixed["raster"]["Si IV 1403"].shape == (1, 187, 40, 29)
    assert mixed["SJI_1400"].shape == (62, 40, 37)
    with pytest.raises(ValueError, match="Si IV 1404"):
        read_observation([sns_sg_file, sns_sji_1400_file], spectral_windows="Si IV 1404")


def test_read_observation_passes_memmap_and_uncertainty(sns_sg_file, sns_sji_1400_file):
    obs = read_observation([sns_sg_file, sns_sji_1400_file], memmap=True, uncertainty=True)
    for cube in (obs["raster"]["Si IV 1403"], obs["SJI_1400"]):
        assert isinstance(cube.data, da.Array)
        assert isinstance(cube.uncertainty.array, da.Array)


@pytest.mark.parametrize(
    "file_fixture", ["sns_sg_file", "sns_sji_1330_file", "sns_sji_1400_file", "sns_sji_2796_file", "sns_sji_2832_file"]
)
@pytest.mark.parametrize("as_list", [False, True])
def test_read_observation_single_file(request, file_fixture, as_list):
    filename = request.getfixturevalue(file_fixture)
    obs = read_observation([filename] if as_list else filename)
    assert isinstance(obs, NDCollection)
    assert list(obs) == (["raster"] if file_fixture == "sns_sg_file" else [fits.getheader(filename)["TDESC1"]])


def test_read_observation_accepts_mixed_types_and_reads_duplicates_once(
    tmp_path, monkeypatch, sns_sji_1330_file, sns_sji_1400_file
):
    # The same file as a str, a Path, a relative path and a symlink is read once.
    link = tmp_path / "link.fits"
    link.symlink_to(sns_sji_1330_file)
    monkeypatch.chdir(Path(sns_sji_1330_file).parent)
    filenames = [Path(sns_sji_1330_file), sns_sji_1330_file, Path(sns_sji_1330_file).name, link, sns_sji_1400_file]

    with patch("irispy.io.utils.read_sji", wraps=read_sji) as reader:
        returns = read_observation(filenames)

    assert reader.call_count == 2
    assert set(returns.keys()) == {"SJI_1330", "SJI_1400"}


@pytest.fixture
def downloaded_observation(tmp_path, sns_sg_file, sns_sji_1330_file, sns_sji_1400_file):
    folder = tmp_path / "obs"
    folder.mkdir()
    with tarfile.open(folder / "iris_l2_20210905_001833_3620258102_raster.tar.gz", "w:gz", compresslevel=1) as tar:
        tar.add(sns_sg_file, arcname=Path(sns_sg_file).name)
    for filename in (sns_sji_1330_file, sns_sji_1400_file):
        image = Path(filename)
        (folder / f"{image.name}.gz").write_bytes(gzip.compress(image.read_bytes(), compresslevel=1))
    # An archive download folder also holds the quick-look movies
    (folder / "iris_l2_20210905_001833_3620258102_movies.tar").touch()
    return folder


def test_read_observation_folder(tmp_path, downloaded_observation):
    returns = read_observation(downloaded_observation, extract_dir=tmp_path / "extracted", revert_v34=True)

    assert set(returns.keys()) == {"raster", "SJI_1330", "SJI_1400"}


def test_read_observation_checks_options_before_extraction(tmp_path, downloaded_observation):
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match=r"spectral_windows.*None"):
        read_observation(downloaded_observation, extract_dir=cache, spectral_windows=[])
    assert not cache.exists()


@pytest.mark.parametrize(
    ("pattern", "size", "error"),
    [
        ("*.tar.gz", 0, tarfile.ReadError),
        ("*.tar.gz", None, EOFError),
        ("*1330*.fits.gz", 200, EOFError),
        ("*1330*.fits.gz", None, EOFError),
    ],
)
def test_read_observation_names_incomplete_download(downloaded_observation, pattern, size, error):
    incomplete = next(downloaded_observation.glob(pattern))
    with incomplete.open("r+b") as stream:
        stream.truncate(incomplete.stat().st_size // 2 if size is None else size)

    with pytest.raises(error, match=rf"{re.escape(incomplete.name)}.*Download.*IRIS team"):
        read_observation(downloaded_observation)


@pytest.mark.parametrize("pattern", ["*.tar.gz", "*1330*.fits.gz"])
def test_read_observation_checks_gzip_checksum(downloaded_observation, pattern):
    path = next(downloaded_observation.glob(pattern))
    data = bytearray(path.read_bytes())
    data[-8] ^= 1  # Damage the checksum without changing any FITS data.
    path.write_bytes(data)
    with pytest.raises(gzip.BadGzipFile, match=rf"{re.escape(path.name)}.*Download"):
        read_observation(downloaded_observation)


def test_read_observation_extracted_folder(tmp_path, sns_sg_file, sns_sji_1400_file):
    (tmp_path / "raster").mkdir()
    # A symlink keeps the FITS name even when the target is named by its content hash.
    stored = shutil.copy(sns_sg_file, tmp_path / "blob")
    (tmp_path / "raster" / Path(sns_sg_file).name).symlink_to(stored)
    (tmp_path / Path(sns_sji_1400_file).name).symlink_to(sns_sji_1400_file)
    # A separate analysis folder can contain unrelated products.
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "iris_l2_other.fits").touch()

    obs = read_observation(tmp_path)

    assert set(obs) == {"raster", "SJI_1400"}
    assert obs["raster"]["Si IV 1403"].shape[0] == 1


@pytest.mark.parametrize(
    ("folder", "fixture", "key"),
    [("SDO", "aia_1700_file", "1700"), ("SOT", "sot_fg_file", "G band 4305")],
)
def test_read_observation_aligned_image_subfolders(tmp_path, request, folder, fixture, key):
    filename = Path(request.getfixturevalue(fixture))
    (tmp_path / folder).mkdir()
    (tmp_path / folder / filename.name).symlink_to(filename)
    assert list(read_observation(tmp_path)) == [key]


def test_read_observation_keeps_deconvolved_images_but_skips_compressed_copies(tmp_path, sns_sji_2796_file):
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
    archive = tmp_path / "iris_l2_20140329_140938_3860258481_raster.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for filename in raster_sg_files:
            tar.add(filename, arcname=Path(filename).name)
    return archive


def test_read_observation_rejects_archive_ending_between_scans(tmp_path, raster_archive):
    with tarfile.open(raster_archive) as tar:
        end = tar.getmembers()[1].offset
    # The first scan and the gzip checksum are both valid.
    raster_archive.write_bytes(gzip.compress(gzip.decompress(raster_archive.read_bytes())[:end]))
    with pytest.raises(tarfile.ReadError, match=rf"{re.escape(raster_archive.name)}.*Download"):
        read_observation(raster_archive, extract_dir=tmp_path)


def test_read_observation_prefers_loose_scans_and_fills_gaps_from_archive(
    tmp_path, raster_sg_files, raster_archive, caplog
):
    (tmp_path / "raster").mkdir()
    first = Path(shutil.copy(raster_sg_files[0], tmp_path / "raster"))
    # The standalone sample scan was processed with a newer pipeline than the archive.
    fits.setval(first, "IPRPVER", value=2.67000007629)

    with caplog.at_level("WARNING", logger="sunpy"):
        obs = read_observation(tmp_path, extract_dir=tmp_path / "cache")

    cube = obs["raster"]["Si IV 1403"]
    assert cube.shape[0] == 3
    assert cube[0].meta.fits_header["IPRPVER"] == 2.67000007629
    assert caplog.text.count("IPRPVER = 2.65, 2.67") == 1
    assert not list((tmp_path / "cache").rglob(first.name))

    archived = read_raster(raster_archive, extract_dir=tmp_path / "cache")["Si IV 1403"]
    assert archived.shape == cube.shape
    assert archived[0].meta.fits_header["IPRPVER"] == cube[1].meta.fits_header["IPRPVER"]


def test_read_observation_names_a_folder_with_no_iris_files(tmp_path):
    (tmp_path / "notes.fits").touch()

    with pytest.raises(ValueError, match=re.escape(f"No supported IRIS files were loaded from {tmp_path}.")):
        read_observation(tmp_path)


def test_read_observation_raster_file_list(raster_sg_files):
    returns = read_observation(raster_sg_files)["raster"]
    assert set(returns.keys()) == {
        "C II 1336",
        "1343",
        "Fe XII 1349",
        "O I 1356",
        "Si IV 1403",
        "2832",
        "2826",
        "2814",
        "Mg II k 2796",
    }
    assert returns["Si IV 1403"].shape[0] == len(raster_sg_files)


@pytest.mark.parametrize("source", ["files", "tarballs", "images", "mixed"])
def test_read_observation_rejects_mixed_observations(
    tmp_path, raster_sg_file, sns_sg_file, sns_sji_1400_file, raster_sji_1400_file, source
):
    filenames = [raster_sg_file, sns_sg_file]
    if source == "images":
        filenames = [raster_sji_1400_file, sns_sji_1400_file]
    elif source == "mixed":
        filenames = [raster_sg_file, sns_sji_1400_file]
    elif source == "tarballs":
        tarballs = [tmp_path / f"{i}_raster.tar.gz" for i in range(len(filenames))]
        for path, filename in zip(tarballs, filenames, strict=True):
            with tarfile.open(path, "w:gz") as tar:
                tar.add(filename, arcname=Path(filename).name)
        filenames = tarballs

    with pytest.raises(ValueError, match="Read each observation separately"):
        read_observation(filenames, extract_dir=tmp_path / "cache")


def test_read_observation_opens_each_scan_twice_after_classification(monkeypatch, raster_sg_files):
    opens = []
    real_init = fits_file._File.__init__

    def tracked_init(self, fileobj=None, *args, **kwargs):
        opens.append(Path(getattr(fileobj, "name", fileobj)).name)
        return real_init(self, fileobj, *args, **kwargs)

    monkeypatch.setattr(fits_file._File, "__init__", tracked_init)

    assert list(read_observation(raster_sg_files)) == ["raster"]
    # One FITS open to order the scans and one to read the data.
    expected = {Path(filename).name: 2 for filename in raster_sg_files}
    assert Counter(opens) == expected


def test_read_observation_names_damaged_scan_in_archive(tmp_path, raster_sg_files):
    first, middle, last = map(Path, raster_sg_files)
    truncated = tmp_path / middle.name
    fits.getheader(middle).tofile(truncated)
    archive = tmp_path / "obs_raster.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for file in (first, truncated, last):
            tar.add(file, arcname=file.name)
    with pytest.raises(ValueError, match=rf"{re.escape(middle.name)}.*missing.*Download.*IRIS team") as exc:
        read_observation(archive, extract_dir=tmp_path / "cache")
    assert archive.name in str(exc.value)


@pytest.mark.parametrize(("offset", "error"), [(-2880, EOFError), (0, ValueError), (80, EOFError), (2880, EOFError)])
def test_read_observation_names_incomplete_image(tmp_path, sns_sji_1400_file, sns_sg_file, offset, error):
    image = tmp_path / Path(sns_sji_1400_file).name
    # Cut before the auxiliary header, at its start, or after its first card or block.
    with fits.open(sns_sji_1400_file) as hdus:
        end = hdus[1].fileinfo()["hdrLoc"] + offset
    image.write_bytes(Path(sns_sji_1400_file).read_bytes()[:end])
    with pytest.raises(error, match=rf"{re.escape(image.name)}.*Download.*IRIS team"):
        read_observation([sns_sg_file, image])


def test_read_sji_names_short_table_in_intact_gzip(tmp_path, sns_sji_1400_file):
    image = tmp_path / (Path(sns_sji_1400_file).name + ".gz")
    with fits.open(sns_sji_1400_file) as hdus:
        end = hdus[1].fileinfo()["datLoc"]
    image.write_bytes(gzip.compress(Path(sns_sji_1400_file).read_bytes()[:end]))
    with pytest.raises(EOFError, match=rf"{re.escape(image.name)}.*Download"):
        read_sji(image)


def test_read_observation_sot(tmp_path, sot_mg_file, sot_sp_file):
    # A SOT-SP tar file can hold more than one map of a quantity
    tar_path = tmp_path / "iris_l2_20160108_191211_3680100932_SOTSP.tar.gz"
    # Store each map as a regular file even when uv hard-links the fixture to its cache.
    with tarfile.open(tar_path, "w:gz", dereference=True) as tar:
        tar.add(sot_sp_file, arcname="sotsp_a.fits")
        tar.add(sot_sp_file, arcname="sotsp_b.fits")

    returns = read_observation([sot_mg_file, str(tar_path)], extract_dir=tmp_path / "extracted")

    assert set(returns.keys()) == {"TF Na I 5896", "6302A B_LOS", "6302A B_LOS (sotsp_b)"}
    assert all(isinstance(cube, SOTCube) for cube in returns.values())
    assert list((tmp_path / "extracted").rglob("sotsp_b.fits"))


@pytest.mark.parametrize("source", ["files", "archive"], ids=["same-stem-files", "same-stem-members"])
def test_read_observation_sot_repeated_names(tmp_path, sot_sp_file, source):
    # Four files with the same stem in different directories
    if source == "archive":
        tar_path = tmp_path / "obs_SOTSP.tar.gz"
        with tarfile.open(tar_path, "w:gz", dereference=True) as tar:
            for i in range(4):
                tar.add(sot_sp_file, arcname=f"{i}/sotsp.fits")
        filenames = [tar_path]
    else:
        filenames = []
        for i in range(4):
            (tmp_path / str(i)).mkdir()
            filenames.append(shutil.copy(sot_sp_file, tmp_path / str(i) / "sotsp.fits"))

    returns = read_observation(filenames)

    assert len(returns) == 4


def test_read_observation_raster_tarball_matches_the_loose_files(tmp_path, raster_sg_files, raster_archive):
    expected = read_raster(raster_sg_files)

    returns = read_observation(raster_archive, extract_dir=tmp_path)["raster"]
    direct = read_raster(raster_archive, extract_dir=tmp_path)
    np.testing.assert_array_equal(direct["Si IV 1403"].data, returns["Si IV 1403"].data)

    assert list(returns.keys()) == list(expected.keys())
    np.testing.assert_array_equal(returns.aligned_dimensions, expected.aligned_dimensions)
    for key in expected:
        assert returns[key].shape[0] == expected[key].shape[0] == len(raster_sg_files)
        for cube, reference in zip(returns[key], expected[key], strict=True):
            np.testing.assert_array_equal(cube.data, reference.data)
            np.testing.assert_array_equal(cube.mask, reference.mask)
            assert cube.meta["DATE_OBS"] == reference.meta["DATE_OBS"]
            assert (cube.time == reference.time).all()


@pytest.mark.remote_data
def test_read_observation_raster_scanning(remote_raster_scanning_tar):
    returns = read_observation(remote_raster_scanning_tar)["raster"]
    assert len(returns) == 8  # spectral windows
    np.testing.assert_array_equal(
        returns["C II 1336"].shape, (29, 4, 388, 186)
    )  # 29 time steps, 4 steps, 388 spatial pixels, 186 spectral pixels
    np.testing.assert_array_equal(returns.aligned_dimensions, [29, 4, 388])


def _write_archive(path, members):
    path.parent.mkdir(exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return path


def test_extract_tarfile_replaces_only_missing_or_damaged_files(tmp_path):
    archive = _write_archive(tmp_path / "obs_raster.tar.gz", {"a.fits": b"abc", "b.fits": b"abc"})
    files = _extract_tarfile(archive)
    assert [file.name for file in files] == ["a.fits", "b.fits"]
    # Extracting this file again would restore "abc" while a lazy reader may be using it.
    files[0].write_bytes(b"new")
    for damage in (files[1].touch, files[1].unlink, lambda: files[1].write_bytes(b"ab")):
        damage()
        assert _extract_tarfile(archive) == files
        assert [file.read_bytes() for file in files] == [b"new", b"abc"]
    # Without a readable record, no cached file can be trusted.
    files[0].with_name(".irispy-extracted.json").write_text("{")
    assert _extract_tarfile(archive) == files
    assert files[0].read_bytes() == b"abc"


def test_extract_tarfile_updates_a_replaced_archive_but_skips_loose_copies(tmp_path):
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


def test_extract_tarfile_keeps_same_named_archives_apart_in_the_cache(tmp_path):
    archives = [
        _write_archive(tmp_path / folder / "obs_raster.tar.gz", {"a.fits": folder.encode()})
        for folder in ("first", "second")
    ]
    files = [_extract_tarfile(archive)[0] for archive in archives]
    assert [file.read_bytes() for file in files] == [b"first", b"second"]
    # The folder of an archive can be read-only.
    assert all(file.is_relative_to(get_cache_dir_path("irispy")) for file in files)


def test_extract_tarfile_extracts_once_for_concurrent_callers(tmp_path, monkeypatch):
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


def test_read_observation_reads_the_windows_of_a_generator(sns_sg_file):
    obs = read_observation(sns_sg_file, spectral_windows=(w for w in ["Mg II k 2796"]))
    assert list(obs["raster"]) == ["Mg II k 2796"]
