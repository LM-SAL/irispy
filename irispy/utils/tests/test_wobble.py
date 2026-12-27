import shutil
import subprocess

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import animation

import astropy.units as u

from irispy.data.test import get_test_filepath
from irispy.io import read_files
from irispy.utils.wobble import generate_wobble_movie

# Frames 2 to 4 are empty.
DATA_GAP_FILE = "data_gap/iris_l2_20150622_212524_3620104038_SJI_2832_t000_test.fits"


@pytest.fixture
def figures(monkeypatch):
    # Keep references to the figures so tests can inspect them after the movie is saved.
    figures = []
    figure = plt.figure
    monkeypatch.setattr(plt, "figure", lambda: figures.append(figure()) or figures[-1])
    return figures


def count_frames(movie):
    ffmpeg = shutil.which(animation.FFMpegWriter.bin_path())
    decoded = subprocess.run(  # noqa: S603 - decode a movie created in this test's temporary directory.
        [ffmpeg, "-v", "error", "-i", str(movie), "-vf", "scale=1:1", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        capture_output=True,
        check=True,
    )
    # Each decoded frame is one grayscale pixel, so one byte represents one frame.
    return len(decoded.stdout)


# A step of 2.5 rounds up to 3, 2.2 rounds down to 2, and the minimum step is 1.
@pytest.mark.parametrize(
    ("frames_per_cadence", "frames"), [(2.5, [0, 3, 6, 9]), (2.2, [0, 2, 4, 6, 8]), (0.1, range(10))]
)
@pytest.mark.parametrize(("trim", "spatial"), [(False, np.s_[:, :]), (True, np.s_[1:38, 1:36])])
def test_generate_wobble_movie(sns_sjicube_2832, tmp_path, figures, trim, spatial, frames_per_cadence, frames):
    times = sns_sjicube_2832.time
    time_between_frames = np.median((times[1:] - times[:-1]).to_value("s")) * u.s
    movie = generate_wobble_movie(
        sns_sjicube_2832, outdir=tmp_path, trim=trim, wobble_cadence=frames_per_cadence * time_between_frames
    )

    assert movie.parent == tmp_path
    assert count_frames(movie) == len(frames)
    (figure,) = figures
    ax = figure.axes[0]
    assert ax.texts[0].get_text() == sns_sjicube_2832.time[frames[-1]].isot
    np.testing.assert_array_equal(ax.images[0].get_array(), sns_sjicube_2832[(frames[-1], *spatial)].data)
    # Solar X and Y follow the trim
    np.testing.assert_allclose(
        ax.wcs.pixel_to_world_values(0, 0),
        sns_sjicube_2832[(0, *spatial)].wcs.low_level_wcs.pixel_to_world_values(0, 0),
    )


def test_generate_wobble_movie_one_frame(sns_sjicube_2832, tmp_path, figures):
    assert generate_wobble_movie(sns_sjicube_2832[:1], outdir=tmp_path).exists()
    # The figure is closed, so making more than 20 movies does not trip matplotlib's open-figure warning
    assert not plt.get_fignums()
    np.testing.assert_array_equal(figures[0].axes[0].images[0].get_array(), sns_sjicube_2832[0].data)


def test_generate_wobble_movie_overwrites_clips_from_same_observation(sns_sjicube_2832, tmp_path):
    # The fourth frame was taken at 01:53:35, but the observation began at 00:18:33.
    movie = generate_wobble_movie(sns_sjicube_2832[3:4], outdir=tmp_path)
    assert movie == tmp_path / "iris_l2_20210905_001833_3620258102_SJI_2832_wobble.mp4"
    assert count_frames(movie) == 1

    second = generate_wobble_movie(sns_sjicube_2832[:2], outdir=tmp_path, wobble_cadence=1 * u.s)
    assert second == movie
    assert count_frames(movie) == 2


def test_generate_wobble_movie_without_ffmpeg(sns_sjicube_2832, tmp_path):
    with mpl.rc_context({"animation.ffmpeg_path": str(tmp_path / "ffmpeg")}), pytest.raises(FileNotFoundError):
        generate_wobble_movie(sns_sjicube_2832[:1], outdir=tmp_path)
    assert not plt.get_fignums()


def test_generate_wobble_movie_trim_without_common_data(sns_sjicube_2832, tmp_path):
    # A moving field of view can leave no overlap between frames.
    half = sns_sjicube_2832.shape[1] // 2
    sns_sjicube_2832.mask[::2, :half] = True
    sns_sjicube_2832.mask[1::2, half:] = True
    with pytest.raises(ValueError, match="The nonempty frames have no pixels in common"):
        generate_wobble_movie(sns_sjicube_2832, outdir=tmp_path, trim=True)


@pytest.mark.parametrize(("trim", "spatial"), [(False, np.s_[:, :]), (True, np.s_[7:60, 23:80])])
def test_generate_wobble_movie_skips_empty_frames(tmp_path, figures, trim, spatial):
    # SolarSoft's iris_check_wobble.pro gives the same crop for the five nonempty frames.
    cube = read_files(get_test_filepath(DATA_GAP_FILE))

    movie = generate_wobble_movie(cube, outdir=tmp_path, trim=trim, wobble_cadence=1 * u.s)

    assert count_frames(movie) == 5
    (figure,) = figures
    assert figure.axes[0].texts[0].get_text() == cube.time[7].isot
    np.testing.assert_array_equal(figure.axes[0].images[0].get_array(), cube[(7, *spatial)].data)


def test_generate_wobble_movie_uses_first_nonempty_frame_wcs(tmp_path, figures):
    cube = read_files(get_test_filepath(DATA_GAP_FILE))[2:7]
    generate_wobble_movie(cube, outdir=tmp_path)
    np.testing.assert_allclose(
        figures[0].axes[0].wcs.pixel_to_world_values(0, 0), cube[3].wcs.low_level_wcs.pixel_to_world_values(0, 0)
    )


def test_generate_wobble_movie_cadence_across_gap(tmp_path, figures):
    cube = read_files(get_test_filepath(DATA_GAP_FILE))[1:7]
    # The three nonempty frames are 50.32 s and 12.59 s apart, so a 50 s cadence selects every second frame.
    movie = generate_wobble_movie(cube, outdir=tmp_path, wobble_cadence=50 * u.s)
    assert count_frames(movie) == 2
    assert figures[0].axes[0].texts[0].get_text() == cube.time[-1].isot


@pytest.mark.parametrize("trim", [False, True])
def test_generate_wobble_movie_without_data(tmp_path, figures, trim):
    cube = read_files(get_test_filepath(DATA_GAP_FILE))[2:5]
    with pytest.raises(ValueError, match="No frames contain data"):
        generate_wobble_movie(cube, outdir=tmp_path, trim=trim)
    assert not figures
    assert not any(tmp_path.glob("*.mp4"))
