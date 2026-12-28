import dask.array as da
import numpy as np
import pytest

from astropy.io import fits

from irispy.io._mask import _MappedArray
from irispy.io.sji import read_sji_lvl2
from irispy.io.spectrograph import _read_spectrograph_lvl2, read_spectrograph_lvl2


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
        cube = _read_spectrograph_lvl2(hdulist, use_gwcs=True, memmap=True, spectral_windows=window)[window]
        assert isinstance(cube.data, np.ndarray)
        assert np.shares_memory(cube.data, hdulist[1].data)


def test_memmap_reads_only_the_selected_step_across_rasters(raster_sg_files, reads):
    window = "Si IV 1403"
    cube = _read_spectrograph_lvl2(raster_sg_files[::-1], use_gwcs=True, memmap=True, spectral_windows=window)[window]
    series = cube[:, 3]
    assert isinstance(series.data, da.Array)
    assert isinstance(series.mask, da.Array)
    assert reads == []
    data, mask = da.compute(series.data, series.mask)
    assert [item[0] for item in reads] == [slice(3, 4)] * len(raster_sg_files)
    for i, filename in enumerate(raster_sg_files):
        scan = read_spectrograph_lvl2(filename, memmap=True, spectral_windows=window)[window][0]
        np.testing.assert_array_equal(data[i], scan.data[3])
        np.testing.assert_array_equal(mask[i], scan.mask[3].compute())


@pytest.mark.parametrize("lazy", [False, True])
def test_shared_mask_follows_raster_slice(raster_sg_files, lazy):
    cube = _read_spectrograph_lvl2(raster_sg_files, use_gwcs=True, spectral_windows="Si IV 1403")["Si IV 1403"]
    mask = np.arange(cube.shape[-1]) == 5
    cube.mask = da.from_array(mask) if lazy else mask

    cut = cube[1, 2:4, 10:12, 3:7]

    assert isinstance(cut.mask, da.Array) == lazy
    np.testing.assert_array_equal(cut.mask, np.broadcast_to(mask[3:7], cut.shape))
    assert cube.mask.shape == mask.shape
