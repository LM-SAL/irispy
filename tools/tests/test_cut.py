import sys
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from astropy.io import fits

from irispy.data.test import ROOTDIR
from irispy.io import read_raster, read_sji

CUT = Path(__file__).parents[1] / "cut.py"
GAPS = ROOTDIR / "data_gap"


def run_cut(*args, check=True):
    return subprocess.run(  # noqa: S603 - only the local tool and test paths are passed.
        [sys.executable, CUT, *args], check=check, capture_output=True, text=True
    )


def test_compress_preserves_slit_positions(tmp_path):
    source = next((ROOTDIR / "v34").glob("*.fits"))
    shutil.copyfile(source, tmp_path / "reverse.fits")
    subprocess.run([sys.executable, CUT.with_name("compress.py"), tmp_path], check=True)  # NOQA: S603
    window = "Mg II k 2796"
    original = read_raster(source)[window][0]
    sample = read_raster(tmp_path / "reverse_test.fits")[window][0]
    np.testing.assert_array_equal(sample.data, original.data[:, ::10, ::10])
    step, row = np.indices(sample.shape[:2])
    expected = original.wcs.pixel_to_world(0, row * 10, step)[1]
    actual = sample.wcs.pixel_to_world(0, row, step)[1]
    np.testing.assert_allclose(actual.separation(expected).arcsec, 0, atol=1e-6)


def test_compress_scales_slit_jaw_slit_position(tmp_path):
    source = next((ROOTDIR / "bursts").glob("*SJI_1400*.fits"))
    shutil.copyfile(source, tmp_path / "sji.fits")
    subprocess.run([sys.executable, CUT.with_name("compress.py"), tmp_path], check=True)  # NOQA: S603
    original, sample = read_sji(source), read_sji(tmp_path / "sji_test.fits")
    np.testing.assert_array_equal(sample.data[0], original.data[0, ::10, ::10])
    # Every tenth pixel is kept from the first, so pixel 10 of the whole image is pixel 1 of the sample.
    for axis in ("x", "y"):
        position = f"slit {axis} position"
        np.testing.assert_allclose(sample.meta[position][0].value, original.meta[position][0].value / 10)


def test_stride_preserves_slit_positions(tmp_path):
    source = next(GAPS.glob("*20150622*r00049*.fits"))
    output = tmp_path / source.name
    run_cut(source, output, "--exposures", "0:8:2")
    window = "C II 1336"
    original = read_raster(source)[window][0]
    cut = read_raster(output)[window][0]
    np.testing.assert_array_equal(cut.data, original.data[:8:2])
    steps = np.arange(cut.shape[0])
    for row in (0, cut.shape[1] - 1):
        _, sky, time = original.wcs.pixel_to_world(0, row, 2 * steps)
        _, kept_sky, kept_time = cut.wcs.pixel_to_world(0, row, steps)
        np.testing.assert_allclose(sky.separation(kept_sky).arcsec, 0, atol=1e-6)
        assert (time == kept_time).all()


@pytest.mark.parametrize("scan", ["66", "67"])
def test_gap_raster_keeps_filename_table(tmp_path, scan):
    source = next(GAPS.glob(f"*20140329*r000{scan}*.fits"))
    output = tmp_path / source.name
    run_cut(source, output, "--rows", "10:15")
    with fits.open(source) as original, fits.open(output) as cut:
        assert len(cut) == len(original)
        assert cut[-1].header == original[-1].header
        np.testing.assert_array_equal(cut[-3].data, original[-3].data[:, 10:15])
    original, sample = read_raster(source), read_raster(output)
    assert set(sample) == set(original)
    for key in original:
        assert (sample[key].time == original[key].time).all()


def test_cut_rejects_slicing_empty_filename_columns(tmp_path):
    source = next(GAPS.glob("*20140329*r00067*.fits"))
    output = tmp_path / source.name
    result = run_cut(source, output, "--exposures", "1:3", check=False)
    assert result.returncode != 0
    assert "A0 filename columns" in result.stderr
    assert not output.exists()


def test_cut_rejects_source_as_output(tmp_path):
    source = shutil.copy(next(GAPS.glob("*20150622*r00049*.fits")), tmp_path)
    result = run_cut(source, source, "--rows", "1:3", check=False)
    assert result.returncode != 0
    assert "same file" in result.stderr


def test_negative_exposure_index(tmp_path):
    source = next((ROOTDIR / "v34").glob("*.fits"))
    run_cut(source, tmp_path / "negative.fits", "--exposures=-8,1")
    run_cut(source, tmp_path / "positive.fits", "--exposures", "0,1")
    assert (tmp_path / "negative.fits").read_bytes() == (tmp_path / "positive.fits").read_bytes()
