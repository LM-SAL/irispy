import gc
import mmap
import weakref
from pathlib import Path

import dask.array as da
import numpy as np
import pytest

from astropy.io import fits

from irispy.io._mask import _MappedArray
from irispy.io.sji import read_sji
from irispy.io.spectrograph import read_raster


@pytest.fixture
def reads(monkeypatch):
    reads = []
    getitem = _MappedArray.__getitem__

    def record_read(self, item):
        reads.append(item)
        return getitem(self, item)

    monkeypatch.setattr(_MappedArray, "__getitem__", record_read)
    return reads


@pytest.mark.parametrize("reader", ["sji", "raster", "sot"])
def test_memmap_mask_reads_only_the_requested_frame(reader, request, reads):
    filename = request.getfixturevalue(
        {"sji": "bursts_sji_1400_file", "raster": "sns_sg_file", "sot": "sot_fg_file"}[reader]
    )
    cube = (
        read_sji(filename, memmap=True)
        if reader != "raster"
        else read_raster(filename, spectral_windows="C II 1336", memmap=True)["C II 1336"][0]
    )
    assert isinstance(cube.mask, da.Array)
    assert cube.mask.dtype == bool
    assert cube.mask.shape == cube.data.shape
    assert reads == []

    with fits.open(filename, do_not_scale_image_data=True) as hdulist:
        header = hdulist[1 if reader == "raster" else 0].header
    fill = (np.array([-200, -199]) - header.get("BZERO", 0)) / header.get("BSCALE", 1)
    expected = np.isnan(cube.data[:1]) if reader == "sot" else np.isin(cube.data[:1], fill)
    np.testing.assert_array_equal(cube.mask[:1].compute(), expected)
    assert len(reads) == 1
    assert reads[0][0] == slice(0, 1)


def test_memmap_one_raster_keeps_the_fits_view(raster_sg_file):
    data = read_raster(raster_sg_file, memmap=True, spectral_windows="C II 1336")["C II 1336"].data
    assert isinstance(data, np.ndarray)
    while isinstance(data, np.ndarray):
        data = data.base
    assert isinstance(data, mmap.mmap)


def test_memmap_releases_raster_files_before_computing(raster_sg_files, monkeypatch):
    # An array view keeps the FITS memory map open even after the HDU list closes.
    first = []
    open_fits = fits.open

    def track_maps(filename, *args, **kwargs):
        if filename == Path(raster_sg_files[-1]):
            gc.collect()
            assert first
            assert all(ref() is None for ref in first)
        hdus = open_fits(filename, *args, **kwargs)
        if filename == Path(raster_sg_files[0]):
            first.extend(weakref.ref(hdus[i].data.base) for i in (1, -2))
        return hdus

    monkeypatch.setattr(fits, "open", track_maps)
    cube = read_raster(raster_sg_files, memmap=True)["C II 1336"]
    assert first
    expected = fits.getdata(raster_sg_files[1], 1, do_not_scale_image_data=True)
    np.testing.assert_array_equal(cube.data[1, 3].compute(), expected[3])


def test_lazy_raster_reopens_home_relative_paths(raster_sg_files, monkeypatch):
    home = Path(raster_sg_files[0]).parent
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    files = [Path("~") / Path(filename).name for filename in raster_sg_files]
    cube = read_raster(files, memmap=True, spectral_windows="C II 1336")["C II 1336"]
    expected = fits.getdata(raster_sg_files[1], 1, do_not_scale_image_data=True)
    np.testing.assert_array_equal(cube.data[1, 3].compute(), expected[3])


def test_lazy_rasters_with_the_same_shape_read_their_own_scans(raster_sg_files):
    scans = [read_raster(files, memmap=True)["C II 1336"] for files in (raster_sg_files[:2], raster_sg_files[1:])]
    first, second = da.compute(*(cube.data[0, 3] for cube in scans))
    for data, filename in zip((first, second), raster_sg_files[:2], strict=True):
        np.testing.assert_array_equal(data, fits.getdata(filename, 1, do_not_scale_image_data=True)[3])


@pytest.fixture
def integer_rasters(raster_sg_files, tmp_path):
    # Restore the Level 2 integer scaling on two floating-point cutouts.
    files = []
    for source in raster_sg_files[:2]:
        filename = tmp_path / Path(source).name
        with fits.open(source) as hdus:
            hdus[1].data = hdus[1].data.clip(min=-200)
            hdus[1].scale("int16", bscale=0.25, bzero=7992)
            hdus.writeto(filename)
        files.append(filename)
    return files


def test_memmap_masks_raw_raster_fill_values(integer_rasters):
    window = "C II 1336"
    expected = np.isin(fits.getdata(integer_rasters[0], 1), [-200, -199])
    assert expected.any()
    raw = read_raster(integer_rasters, memmap=True, spectral_windows=window)[window]
    np.testing.assert_array_equal(raw.mask[0].compute(), expected)
    np.testing.assert_array_equal(
        raw.data[0].compute(), fits.getdata(integer_rasters[0], 1, do_not_scale_image_data=True)
    )


def test_memmap_rejects_mixed_pixel_units(integer_rasters, raster_sg_files):
    files = [integer_rasters[0], raster_sg_files[1]]
    with pytest.raises(ValueError, match="Cannot combine scaled DN and raw FITS integers in C II 1336"):
        read_raster(files, memmap=True, spectral_windows="C II 1336")


def test_memmap_reports_a_short_read(integer_rasters):
    cube = read_raster(integer_rasters, memmap=True, spectral_windows="C II 1336")["C II 1336"]
    integer_rasters[0].write_bytes(b"")  # Truncate the temporary copy before Dask reads it.
    with pytest.raises(OSError, match="Could not read all pixels for step 3"):
        cube.data[0, 3].compute()


def test_memmap_v34_reads_the_same_step_from_plain_and_compressed_files(raster_sg_files, tmp_path):
    # Use the scan direction of V34 and retain the measured pointing and times.
    files = [tmp_path / "scan.fits", tmp_path / "scan.fits.gz"]
    for source, target in zip(raster_sg_files[:2], files, strict=True):
        with fits.open(source, do_not_scale_image_data=True) as hdus:
            hdus[0].header["STEPS_AV"] = -abs(hdus[0].header["STEPS_AV"])
            hdus.writeto(target)

    window = "C II 1336"
    cube = read_raster(files, memmap=True, spectral_windows=window)[window]
    expected = [fits.getdata(path, 1, do_not_scale_image_data=True)[-1] for path in files]
    np.testing.assert_array_equal(cube.data[:, 0].compute(), expected)


def test_memmap_reads_only_the_selected_step_across_rasters(raster_sg_files, raster_step_reads):
    window = "Si IV 1403"
    cube = read_raster(raster_sg_files[::-1], memmap=True, spectral_windows=window)[window]
    series = cube[:, 3]
    assert isinstance(series.data, da.Array)
    assert isinstance(series.mask, da.Array)
    assert raster_step_reads == []
    data, mask = da.compute(series.data, series.mask)
    assert sorted(raster_step_reads) == [(Path(file).name, 3) for file in raster_sg_files]
    for i, filename in enumerate(raster_sg_files):
        scan = read_raster(filename, memmap=True, spectral_windows=window)[window][0]
        np.testing.assert_array_equal(data[i], scan.data[3])
        np.testing.assert_array_equal(mask[i], scan.mask[3].compute())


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
