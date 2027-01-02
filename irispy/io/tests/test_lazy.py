import os
import gzip
from pathlib import Path
from importlib.util import find_spec

import dask
import dask.array as da
import numpy as np
import pytest

import astropy.units as u
from astropy.io import fits
from astropy.modeling.fitting import TRFLSQFitter, parallel_fit_dask
from astropy.table import Table

from ndcube import NDCollection

from irispy.bright_events import find_bright_image_events, find_bright_spectral_events
from irispy.calibration import apply_radiometric_calibration, subtract_background
from irispy.cosmic_rays import remove_cosmic_rays
from irispy.data.test import get_test_filepath
from irispy.dust import remove_dust
from irispy.fitting import estimate_starting_values, make_fit_maps, make_line_model
from irispy.io import read_raster, read_sji
from irispy.io._lazy import _StoredImage
from irispy.mg_features import calculate_mg_features
from irispy.moments import calculate_intensity, calculate_moments
from irispy.red_blue import calculate_red_blue_asymmetry
from irispy.rgb import calculate_rgb
from irispy.wavelength_drift import calculate_wavelength_drift
from irispy.wobble import generate_wobble_movie


def needs(package):
    return pytest.mark.skipif(find_spec(package) is None, reason=f"needs {package}")


SI_IV = {"rest_wavelength": 1402.77 * u.AA}


@pytest.fixture
def reads(monkeypatch):
    """
    Record the exposures that are read.

    Each chunk holds one exposure.
    """
    reads = []
    getitem = _StoredImage.__getitem__

    def record_read(self, steps):
        reads.extend((self.filename.name, self.offset, step) for step in self.steps[steps])
        return getitem(self, steps)

    monkeypatch.setattr(_StoredImage, "__getitem__", record_read)
    monkeypatch.setattr("irispy.io._lazy._CHUNK_BYTES", 1)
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
def test_lazy_sji_and_maps(request, reads, file_fixture, uncertainty):
    filename = request.getfixturevalue(file_fixture)
    lazy, loaded = (read_sji(filename, lazy=lazy, uncertainty=uncertainty) for lazy in (True, False))
    assert reads == []
    lazy_map, loaded_map = (cube[1].to_maps() for cube in (lazy, loaded))
    assert {step for *_, step in reads} == {1}
    assert_same_cube(lazy[1:2], loaded[1:2])
    assert {step for *_, step in reads} == {1}
    assert isinstance(lazy_map.data, np.ndarray)
    assert lazy_map.meta == loaded_map.meta
    np.testing.assert_array_equal(lazy_map.data, loaded_map.data)
    np.testing.assert_array_equal(lazy_map.mask, loaded_map.mask)
    if uncertainty:
        np.testing.assert_array_equal(lazy_map.uncertainty.array, loaded_map.uncertainty.array)
    assert_same_cube(lazy, loaded)


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("chunk_bytes", [1, 400_000])  # one exposure or a few of the 8
def test_lazy_raster(tmp_path, monkeypatch, v34_sg_file, reads, compressed, chunk_bytes):
    # This file has scaled integers, and the reader reverses its steps
    monkeypatch.setattr("irispy.io._lazy._CHUNK_BYTES", chunk_bytes)
    filename = Path(v34_sg_file)
    if compressed:
        filename = tmp_path / f"{filename.name}.gz"
        filename.write_bytes(gzip.compress(Path(v34_sg_file).read_bytes(), compresslevel=1))
    lazy, loaded = read_raster(filename, lazy=True, uncertainty=True), read_raster(v34_sg_file, uncertainty=True)
    assert reads == []
    for window, cube in loaded.items():
        assert_same_cube(lazy[window], cube)
        assert "saturated" in lazy[window].meta
    # Exposures are scaled to 32-bit floats only when they are used, also from a gzip file
    assert {step for *_, step in reads} == set(range(8))


def test_lazy_selected_step(raster_sg_files, reads, monkeypatch):
    # Dask does not expand "~" when it opens the files later
    folder = Path(raster_sg_files[0]).parent
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.setenv("USERPROFILE", str(folder))
    files = [Path("~") / Path(file).name for file in raster_sg_files]
    window = "Si IV 1403"
    series = read_raster(files, lazy=True, spectral_windows=window)[window][:, 3]
    da.compute(series.data, series.mask)
    assert sorted((name, step) for name, _, step in reads) == [(file.name, 3) for file in files]
    assert_same_cube(series, read_raster(files, spectral_windows=window)[window][:, 3])


def test_lazy_rebin(raster_sg_files, reads):
    lazy, loaded = (read_raster(raster_sg_files, lazy=lazy)["Si IV 1403"] for lazy in (True, False))
    lazy, loaded = (cube.rebin((1, 1, 1, -1))[1, 3] for cube in (lazy, loaded))
    assert reads == []
    np.testing.assert_array_equal(lazy.data, loaded.data)
    np.testing.assert_array_equal(lazy.meta["saturated"], loaded.meta.get("saturated", np.zeros(loaded.shape)))
    assert {step for *_, step in reads} == {3}


def test_lazy_cubes_of_one_shape(raster_sg_files):
    cubes = [read_raster(files, lazy=True)["C II 1336"] for files in (raster_sg_files[:2], raster_sg_files[1:])]
    for data, filename in zip(da.compute(*(cube.data[0, 3] for cube in cubes)), raster_sg_files, strict=False):
        expected = fits.getdata(filename, 1)[3]
        np.testing.assert_array_equal(data, np.where(np.isin(expected, [-200, -199]), np.nan, expected))


@pytest.mark.skipif(os.name == "nt", reason="Windows has no /dev/fd")
def test_lazy_open_files(raster_sg_files):
    # Thousands of scans would otherwise exceed the limit on open files
    before = len(list(Path("/dev/fd").iterdir()))
    raster = read_raster(raster_sg_files, lazy=True)
    raster["C II 1336"].data[1, 3].compute()
    # Files left by earlier tests can close in the meantime
    assert len(list(Path("/dev/fd").iterdir())) <= before


@pytest.mark.parametrize(("added_bytes", "added_seconds"), [(2880, 0), (0, 1)], ids=["size", "time"])
def test_lazy_changed_file(raster_sg_file, tmp_path, monkeypatch, added_bytes, added_seconds):
    filename = tmp_path / "scan.fits"
    filename.write_bytes(Path(raster_sg_file).read_bytes())
    monkeypatch.chdir(tmp_path)
    cube = read_raster("scan.fits", lazy=True)["C II 1336"]
    # The file must be found after a change of folder
    monkeypatch.chdir(tmp_path.parent)
    cube.data[0, 3].compute()
    modified = filename.stat().st_mtime_ns + added_seconds * 10**9
    filename.write_bytes(filename.read_bytes() + bytes(added_bytes))
    os.utime(filename, ns=(modified, modified))
    with pytest.raises(OSError, match=r"scan\.fits has changed since it was read with lazy=True"):
        cube.data[0, 3].compute()


def arrays(result):
    """
    Return the data and mask of each cube and the Quantity columns of each table.
    """
    if isinstance(result, tuple):
        return [array for part in result for array in arrays(part)]
    if isinstance(result, NDCollection):
        return arrays(tuple(result.values()))
    if isinstance(result, np.ndarray):
        return [result]
    if isinstance(result, Table):
        return [result[name].value for name in result.colnames if isinstance(result[name], u.Quantity)]
    return [result.data, result.mask]


RASTER_ANALYSES = {
    "intensity": lambda cube: calculate_intensity(cube, [1402.6, 1402.9] * u.AA),
    "moments": lambda cube: calculate_moments(cube, velocity_range=(-100, 100) * u.km / u.s, **SI_IV),
    "red-blue": lambda cube: calculate_red_blue_asymmetry(cube, wing_range=(20, 60) * u.km / u.s, **SI_IV),
    "bursts": lambda cube: find_bright_spectral_events(cube, threshold=20 * u.DN / u.s, **SI_IV),
    "background": lambda cube: subtract_background(cube, [1402.5, 1402.6] * u.AA),
    "exposure": lambda cube: cube.apply_exposure_time_correction(),
    "calibration": apply_radiometric_calibration,
    "rebin": lambda cube: cube.rebin((1, 1, -1)),
    "cosmic-rays": pytest.param(remove_cosmic_rays, marks=needs("rsliding")),
    "rgb": pytest.param(calculate_rgb, marks=needs("colorsynth")),
}


@pytest.mark.parametrize("analyze", RASTER_ANALYSES.values(), ids=RASTER_ANALYSES)
def test_raster_analysis_lazy(bursts_si_iv_file, reads, analyze):
    lazy, loaded = (
        read_raster(bursts_si_iv_file, lazy=lazy, uncertainty=True)["Si IV 1403"][0] for lazy in (True, False)
    )
    result = dask.compute(*arrays(analyze(lazy)))
    assert len(reads) == len(set(reads)) == lazy.shape[0]
    for actual, expected in zip(result, arrays(analyze(loaded)), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "analyze",
    [
        lambda raster: calculate_moments(raster["Si IV 1403"], velocity_range=(50, -50) * u.km / u.s),
        lambda raster: find_bright_spectral_events(raster["C II 1336"]),
        lambda raster: calculate_mg_features(raster["Mg II k 2796"][0], velocity_range=(-0.1, 0.1) * u.km / u.s),
        lambda raster: subtract_background(raster["Si IV 1403"], [500, 501] * u.AA),
        lambda raster: estimate_starting_values(make_line_model(["Si IV 1394"]), raster["Si IV 1403"]),
        pytest.param(lambda raster: calculate_rgb(raster["Si IV 1403"], vmax=3 * u.K), marks=needs("colorsynth")),
    ],
    ids=["moments", "bursts", "mg-features", "background", "fit-starts", "rgb"],
)
def test_analysis_lazy_invalid_arguments(raster_sg_files, reads, analyze):
    raster = read_raster(raster_sg_files, lazy=True)
    with pytest.raises(
        ValueError, match=r"increasing|threshold|Too few|no wavelength in any|the cube covers|convertible"
    ):
        analyze(raster)
    assert reads == []


@pytest.mark.parametrize(("degree", "error"), [(-1, ValueError), (1.5, TypeError)])
def test_invalid_background_degree_reads_no_pixels(raster_sg_file, reads, degree, error):
    cube = read_raster(raster_sg_file, lazy=True)["Si IV 1403"]
    with pytest.raises(error, match="deg"):
        subtract_background(cube, cube.spectral_axis[[0, -1]], degree=degree)
    assert reads == []


# The three scans are too short for the drift itself
@pytest.mark.filterwarnings("ignore:Too few shifts to fit:UserWarning")
def test_wavelength_drift_lazy(raster_sg_files, reads):
    # Three of the lines are in the Mg II window, which must be read only once
    calculate_wavelength_drift(read_raster(raster_sg_files, lazy=True))
    assert len(reads) == len(set(reads)) > 0


def test_make_fit_maps_lazy(bursts_si_iv_file, reads):
    lazy, loaded = (read_raster(bursts_si_iv_file, lazy=lazy)["Si IV 1403"][0, :2, 40:43] for lazy in (True, False))
    fitter = TRFLSQFitter()
    fitted = parallel_fit_dask(
        model=estimate_starting_values(make_line_model(["Si IV 1403"]), loaded),
        fitter=fitter,
        data=loaded.data,
        data_unit=loaded.unit,
        world=(loaded.spectral_axis.to(u.AA),),
        fitting_axes=2,
        scheduler="single-threaded",
        fit_info=True,
    )
    with pytest.raises(ValueError, match="no line named"):
        make_fit_maps(fitted, lazy, fitter=fitter, rest_wavelength={"Si IV 1394": 1393.76 * u.AA})
    assert reads == []
    maps, expected = (make_fit_maps(fitted, cube, fitter=fitter) for cube in (lazy, loaded))
    assert [step for *_, step in sorted(reads)] == [0, 1]
    np.testing.assert_array_equal(maps["residual"].data, expected["residual"].data)


def test_mg_features_lazy(reads):
    file = get_test_filepath("mg_features/iris_l2_20130902_182935_4000005156_raster_t000_r00000_mg_features_test.fits")
    lazy, loaded = (calculate_mg_features(read_raster(file, lazy=lazy)["Mg II k 2796"][0]) for lazy in (True, False))
    assert len(reads) == len(set(reads)) > 0
    for actual, expected in zip(arrays(lazy), arrays(loaded), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_wobble_movie_lazy(bursts_sji_1400_file, reads, tmp_path):
    generate_wobble_movie(read_sji(bursts_sji_1400_file, lazy=True), output_dir=tmp_path)
    assert len(reads) == len(set(reads)) > 0


@pytest.mark.parametrize("analyze", [find_bright_image_events, remove_dust, apply_radiometric_calibration])
def test_sji_analysis_lazy(bursts_sji_1400_file, reads, analyze):
    lazy, loaded = (read_sji(bursts_sji_1400_file, lazy=lazy) for lazy in (True, False))
    result = dask.compute(*arrays(analyze(lazy)))
    assert len(reads) == len(set(reads)) == lazy.shape[0]
    for actual, expected in zip(result, arrays(analyze(loaded)), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(("lazy_data", "lazy_mask"), [(False, True), (True, False)])
def test_broadcast_mask_slice_and_rebin(raster_sg_files, lazy_data, lazy_mask):
    cube = read_raster(raster_sg_files, spectral_windows="Si IV 1403", lazy=lazy_data)["Si IV 1403"]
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
