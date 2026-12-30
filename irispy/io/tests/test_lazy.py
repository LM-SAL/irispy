import os
import gzip
from pathlib import Path

import dask.array as da
import numpy as np
import pytest

import astropy.units as u
from astropy.io import fits
from astropy.table import Table

from ndcube import NDCollection

from irispy.data.test import get_test_filepath
from irispy.io import read_raster, read_sji
from irispy.io._lazy import _StoredImage
from irispy.utils.bursts import find_bright_image_events, find_bright_spectral_events
from irispy.utils.dust import remove_dust
from irispy.utils.mg_features import calculate_mg_features
from irispy.utils.moments import average_window, calculate_moments
from irispy.utils.red_blue import calculate_red_blue_asymmetry
from irispy.utils.spectrograph import radiometric_calibration, subtract_background

SI_IV = {"rest_wavelength": 1402.77 * u.AA}


@pytest.fixture
def reads(monkeypatch):
    reads = []
    getitem = _StoredImage.__getitem__

    def record_read(self, step):
        reads.append((self.filename.name, step))
        return getitem(self, step)

    monkeypatch.setattr(_StoredImage, "__getitem__", record_read)
    return reads


def assert_same_cube(lazy, loaded):
    assert isinstance(lazy.data, da.Array)
    assert isinstance(lazy.mask, da.Array)
    assert lazy.unit == loaded.unit
    np.testing.assert_array_equal(lazy.data, loaded.data)
    np.testing.assert_array_equal(lazy.mask, loaded.mask)
    # A normal read has the flags only if a pixel is saturated
    np.testing.assert_array_equal(lazy.meta.get("saturated", False), loaded.meta.get("saturated", False))
    if loaded.uncertainty is None:
        assert lazy.uncertainty is None
    else:
        assert isinstance(lazy.uncertainty.array, da.Array)
        np.testing.assert_array_equal(lazy.uncertainty.array, loaded.uncertainty.array)
    for key in ("BITPIX", "BSCALE", "BZERO"):
        assert lazy.meta.get(key) == loaded.meta.get(key)


@pytest.mark.parametrize(
    ("file_fixture", "uncertainty"),
    [("bursts_sji_1400_file", True), ("aia_1700_file", False), ("sot_fg_file", False)],
)
def test_memmap_images_have_the_values_of_a_normal_read(request, reads, file_fixture, uncertainty):
    filename = request.getfixturevalue(file_fixture)
    lazy, loaded = (read_sji(filename, memmap=memmap, uncertainty=uncertainty) for memmap in (True, False))
    assert reads == []
    assert_same_cube(lazy[1:2], loaded[1:2])
    assert {step for _, step in reads} == {1}
    assert_same_cube(lazy, loaded)


@pytest.mark.parametrize("compressed", [False, True])
def test_memmap_rasters_have_the_values_of_a_normal_read(tmp_path, v34_sg_file, reads, compressed):
    # Scaled integers, and the reader reverses the steps
    filename = Path(v34_sg_file)
    if compressed:
        filename = tmp_path / f"{filename.name}.gz"
        filename.write_bytes(gzip.compress(Path(v34_sg_file).read_bytes(), compresslevel=1))
    lazy, loaded = (read_raster(filename, memmap=memmap, uncertainty=True) for memmap in (True, False))
    assert reads == []
    for window, cube in loaded.items():
        assert_same_cube(lazy[window], cube)
        assert "saturated" in lazy[window].meta


def test_memmap_reads_only_the_selected_step_of_each_scan(raster_sg_files, reads, monkeypatch):
    # Dask does not expand "~" when it opens the files later
    folder = Path(raster_sg_files[0]).parent
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.setenv("USERPROFILE", str(folder))
    files = [Path("~") / Path(file).name for file in raster_sg_files]
    window = "Si IV 1403"
    series = read_raster(files, memmap=True, spectral_windows=window)[window][:, 3]
    da.compute(series.data, series.mask)
    assert sorted(reads) == [(file.name, 3) for file in files]
    assert_same_cube(series, read_raster(files, spectral_windows=window)[window][:, 3])


def test_memmap_rebin_reads_only_the_pixels_used(raster_sg_files, reads):
    lazy, loaded = (read_raster(raster_sg_files, memmap=memmap)["Si IV 1403"] for memmap in (True, False))
    lazy, loaded = (cube.rebin((1, 1, 1, -1))[1, 3] for cube in (lazy, loaded))
    assert reads == []
    np.testing.assert_array_equal(lazy.data, loaded.data)
    np.testing.assert_array_equal(lazy.meta["saturated"], loaded.meta.get("saturated", np.zeros(loaded.shape)))
    assert {step for _, step in reads} == {3}


def test_memmap_cubes_of_one_shape_read_their_own_files(raster_sg_files):
    cubes = [read_raster(files, memmap=True)["C II 1336"] for files in (raster_sg_files[:2], raster_sg_files[1:])]
    for data, filename in zip(da.compute(*(cube.data[0, 3] for cube in cubes)), raster_sg_files, strict=False):
        np.testing.assert_array_equal(data, fits.getdata(filename, 1)[3])


@pytest.mark.skipif(os.name == "nt", reason="Windows has no /dev/fd")
def test_memmap_keeps_no_file_open(raster_sg_files):
    # Thousands of scans would otherwise exceed the limit on open files
    before = len(list(Path("/dev/fd").iterdir()))
    raster = read_raster(raster_sg_files, memmap=True)
    raster["C II 1336"].data[1, 3].compute()
    # Files left by earlier tests can close in the meantime
    assert len(list(Path("/dev/fd").iterdir())) <= before


@pytest.mark.parametrize(("added_bytes", "added_seconds"), [(2880, 0), (0, 1)], ids=["size", "time"])
def test_memmap_reports_a_changed_file(raster_sg_file, tmp_path, monkeypatch, added_bytes, added_seconds):
    filename = tmp_path / "scan.fits"
    filename.write_bytes(Path(raster_sg_file).read_bytes())
    monkeypatch.chdir(tmp_path)
    cube = read_raster("scan.fits", memmap=True)["C II 1336"]
    # The files are found after a change of folder
    monkeypatch.chdir(tmp_path.parent)
    cube.data[0, 3].compute()
    modified = filename.stat().st_mtime_ns + added_seconds * 10**9
    filename.write_bytes(filename.read_bytes() + bytes(added_bytes))
    os.utime(filename, ns=(modified, modified))
    with pytest.raises(OSError, match=r"scan\.fits has changed since it was read with memmap=True"):
        cube.data[0, 3].compute()


def arrays(result):
    """
    Every array in the result of an analysis step.
    """
    if isinstance(result, tuple):
        return [array for part in result for array in arrays(part)]
    if isinstance(result, NDCollection):
        return arrays(tuple(result.values()))
    if isinstance(result, Table):
        return [result[name].value for name in result.colnames if isinstance(result[name], u.Quantity)]
    return [result.data, result.mask]


@pytest.mark.parametrize(
    "analyze",
    [
        lambda cube: average_window(cube, [1402.6, 1402.9] * u.AA),
        lambda cube: calculate_moments(cube, velocity_range=(-100, 100) * u.km / u.s, **SI_IV),
        lambda cube: calculate_red_blue_asymmetry(cube, velocity_range=(20, 60) * u.km / u.s, **SI_IV),
        lambda cube: find_bright_spectral_events(cube, threshold=20 * u.DN / u.s, **SI_IV),
        lambda cube: subtract_background(cube, [1402.5, 1402.6] * u.AA),
        lambda cube: cube.apply_exposure_time_correction(),
        radiometric_calibration,
        lambda cube: cube.rebin((1, 1, -1)),
    ],
    ids=["average", "moments", "red-blue", "bursts", "background", "exposure", "calibration", "rebin"],
)
def test_raster_analysis_accepts_memmap(bursts_si_iv_file, reads, analyze):
    lazy, loaded = (
        read_raster(bursts_si_iv_file, memmap=memmap, uncertainty=True)["Si IV 1403"][0] for memmap in (True, False)
    )
    result = analyze(lazy)
    assert len(reads) == len(set(reads))
    for actual, expected in zip(arrays(result), arrays(analyze(loaded)), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_mg_features_accept_memmap():
    file = get_test_filepath("mg_features/iris_l2_20130902_182935_4000005156_raster_t000_r00000_mg_features_test.fits")
    lazy, loaded = (
        calculate_mg_features(read_raster(file, memmap=memmap)["Mg II k 2796"][0]) for memmap in (True, False)
    )
    for actual, expected in zip(arrays(lazy), arrays(loaded), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("analyze", [find_bright_image_events, remove_dust, radiometric_calibration])
def test_slit_jaw_analysis_accepts_memmap(bursts_sji_1400_file, reads, analyze):
    lazy, loaded = (read_sji(bursts_sji_1400_file, memmap=memmap) for memmap in (True, False))
    result = analyze(lazy)
    assert len(reads) == len(set(reads))
    for actual, expected in zip(arrays(result), arrays(analyze(loaded)), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("file_fixture", ["bursts_sji_1400_file", "aia_1700_file", "sot_fg_file"])
def test_memmap_frames_give_the_same_maps(request, reads, file_fixture):
    filename = request.getfixturevalue(file_fixture)
    uncertainty = file_fixture == "bursts_sji_1400_file"
    lazy, loaded = (read_sji(filename, memmap=memmap, uncertainty=uncertainty)[1].to_maps() for memmap in (True, False))
    assert {step for _, step in reads} == {1}
    assert type(lazy) is type(loaded)
    assert isinstance(lazy.data, np.ndarray)
    assert lazy.meta == loaded.meta
    np.testing.assert_array_equal(lazy.data, loaded.data)
    np.testing.assert_array_equal(lazy.mask, loaded.mask)
    if uncertainty:
        np.testing.assert_array_equal(lazy.uncertainty.array, loaded.uncertainty.array)


@pytest.mark.parametrize(("lazy_data", "lazy_mask"), [(False, True), (True, False)])
def test_shared_mask_follows_raster_slice_and_rebin(raster_sg_files, lazy_data, lazy_mask):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403", memmap=lazy_data)["Si IV 1403"]
    mask = np.arange(cube.shape[-1]) == 5
    cube.mask = da.from_array(mask) if lazy_mask else mask

    cut = cube[1, 2:4, 10:12, 3:7]

    assert isinstance(cut.mask, da.Array) == lazy_mask
    np.testing.assert_array_equal(cut.mask, np.broadcast_to(mask[3:7], cut.shape))
    binned = cube.rebin((1, 1, 1, -1))
    assert isinstance(binned.data, da.Array) == lazy_data
    assert binned.mask.all()
    assert np.isnan(binned.data).all()
    assert cube.mask.shape == mask.shape
