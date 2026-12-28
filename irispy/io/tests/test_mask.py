import gc
import weakref
from pathlib import Path

import dask.array as da
import numpy as np
import pytest

from astropy.io import fits

from irispy.io._mask import _MappedArray
from irispy.io.sji import read_sji_lvl2
from irispy.io.spectrograph import read_spectrograph_lvl2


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
        read_sji_lvl2(filename, memmap=True)
        if reader != "raster"
        else read_spectrograph_lvl2(filename, spectral_windows="C II 1336", memmap=True)["C II 1336"][0]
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
    with fits.open(raster_sg_file, memmap=True, do_not_scale_image_data=True) as hdulist:
        window = hdulist[0].header["TDESC1"]
        cube = read_spectrograph_lvl2(hdulist, memmap=True, spectral_windows=window)[window]
        assert isinstance(cube.data, np.ndarray)
        assert np.shares_memory(cube.data, hdulist[1].data)


def test_memmap_releases_raster_files_before_computing(raster_sg_files, monkeypatch):
    # An array view keeps the FITS memory map open even after the HDU list closes.
    first = []
    open_fits = fits.open

    def track_maps(filename, *args, **kwargs):
        if filename == raster_sg_files[-1]:
            gc.collect()
            assert first
            assert all(ref() is None for ref in first)
        hdus = open_fits(filename, *args, **kwargs)
        if filename == raster_sg_files[0]:
            first.extend(weakref.ref(hdus[i].data.base) for i in (1, -2))
        return hdus

    monkeypatch.setattr(fits, "open", track_maps)
    cube = read_spectrograph_lvl2(raster_sg_files, memmap=True)["C II 1336"]
    expected = fits.getdata(raster_sg_files[1], 1, do_not_scale_image_data=True)
    np.testing.assert_array_equal(cube.data[1, 3].compute(), expected[3])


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


def test_memmap_masks_the_values_returned_by_open_fits_files(integer_rasters):
    window = "C II 1336"
    with fits.open(integer_rasters[0]) as first, fits.open(integer_rasters[1]) as second:
        cube = read_spectrograph_lvl2([first, second], memmap=True, spectral_windows=window)[window]
        expected = np.isin(first[1].data, [-200, -199])
        assert expected.any()
        np.testing.assert_array_equal(cube.mask[0].compute(), expected)
    raw = read_spectrograph_lvl2(integer_rasters, memmap=True, spectral_windows=window)[window]
    np.testing.assert_array_equal(raw.mask[0].compute(), expected)
    np.testing.assert_array_equal(
        raw.data[0].compute(), fits.getdata(integer_rasters[0], 1, do_not_scale_image_data=True)
    )


@pytest.mark.parametrize("opened", [0, 1])
def test_memmap_rejects_mixed_pixel_units(integer_rasters, opened):
    with fits.open(integer_rasters[opened]) as scaled:
        files = [scaled, integer_rasters[1 - opened]]
        with pytest.raises(ValueError, match="Cannot combine scaled DN and raw FITS integers in C II 1336"):
            read_spectrograph_lvl2(files, memmap=True, spectral_windows="C II 1336")


def test_memmap_reports_a_short_read(integer_rasters):
    cube = read_spectrograph_lvl2(integer_rasters, memmap=True, spectral_windows="C II 1336")["C II 1336"]
    integer_rasters[0].write_bytes(b"")  # Truncate the temporary copy before Dask reads it.
    with pytest.raises(OSError, match="Could not read all pixels for step 3"):
        cube.data[0, 3].compute()


def test_memmap_keeps_edits_to_open_raster_separate_from_disk(integer_rasters):
    class Pixels(np.ndarray):
        def __reduce_ex__(self, protocol):
            pytest.fail("Creating Dask tasks serialized the pixels of an open FITS file")

    window = "C II 1336"
    original = read_spectrograph_lvl2(integer_rasters, memmap=True, spectral_windows=window)[window]
    with fits.open(integer_rasters[0], memmap=False, do_not_scale_image_data=True) as hdus:
        hdus[1].data = hdus[1].data.view(Pixels)
        hdus[1].data[3] = -32768  # Raw fill value.
        edited = read_spectrograph_lvl2([hdus, integer_rasters[1]], memmap=True, spectral_windows=window)[window]
        # Computing both at once exercises the task names of two identical grids.
        before, after = da.compute(original.mask[0, 3], edited.mask[0, 3])
        assert not before.all()
        assert after.all()
        assert not hdus.fileinfo(0)["file"].closed


def test_memmap_v34_reads_the_same_step_from_plain_and_compressed_files(raster_sg_files, tmp_path):
    # Use the scan direction of V34 and retain the measured pointing and times.
    files = [tmp_path / "scan.fits", tmp_path / "scan.fits.gz"]
    for source, target in zip(raster_sg_files[:2], files, strict=True):
        with fits.open(source, do_not_scale_image_data=True) as hdus:
            hdus[0].header["STEPS_AV"] = -abs(hdus[0].header["STEPS_AV"])
            hdus.writeto(target)

    window = "C II 1336"
    cube = read_spectrograph_lvl2(files, memmap=True, spectral_windows=window)[window]
    expected = [fits.getdata(path, 1, do_not_scale_image_data=True)[-1] for path in files]
    np.testing.assert_array_equal(cube.data[:, 0].compute(), expected)


def test_memmap_reads_only_the_selected_step_across_rasters(raster_sg_files, raster_step_reads):
    window = "Si IV 1403"
    cube = read_spectrograph_lvl2(raster_sg_files[::-1], memmap=True, spectral_windows=window)[window]
    series = cube[:, 3]
    assert isinstance(series.data, da.Array)
    assert isinstance(series.mask, da.Array)
    assert raster_step_reads == []
    data, mask = da.compute(series.data, series.mask)
    assert sorted(raster_step_reads) == [(Path(file).name, 3) for file in raster_sg_files]
    for i, filename in enumerate(raster_sg_files):
        scan = read_spectrograph_lvl2(filename, memmap=True, spectral_windows=window)[window][0]
        np.testing.assert_array_equal(data[i], scan.data[3])
        np.testing.assert_array_equal(mask[i], scan.mask[3].compute())


@pytest.mark.parametrize("lazy", [False, True])
def test_shared_mask_follows_raster_slice(raster_sg_files, lazy):
    cube = read_spectrograph_lvl2(raster_sg_files, spectral_windows="Si IV 1403")["Si IV 1403"]
    mask = np.arange(cube.shape[-1]) == 5
    cube.mask = da.from_array(mask) if lazy else mask

    cut = cube[1, 2:4, 10:12, 3:7]

    assert isinstance(cut.mask, da.Array) == lazy
    np.testing.assert_array_equal(cut.mask, np.broadcast_to(mask[3:7], cut.shape))
    assert cube.mask.shape == mask.shape
