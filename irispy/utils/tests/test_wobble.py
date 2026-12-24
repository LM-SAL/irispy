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

# Frames 2, 3 and 4 of 8 hold no data
DATA_GAP_FILE = "data_gap/iris_l2_20150622_212524_3620104038_SJI_2832_t000_test.fits"


@pytest.fixture
def figures(monkeypatch):
    # The figures generate_wobble_movie draws, which it closes once the movie is saved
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


# The wobble cadence as a number of frames: a half rounds up, 2.2 down, and less than one frame shows every frame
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


def test_generate_wobble_movie_without_ffmpeg(sns_sjicube_2832, tmp_path):
    with mpl.rc_context({"animation.ffmpeg_path": str(tmp_path / "ffmpeg")}), pytest.raises(FileNotFoundError):
        generate_wobble_movie(sns_sjicube_2832[:1], outdir=tmp_path)
    assert not plt.get_fignums()


def test_generate_wobble_movie_trim_without_common_data(sns_sjicube_2832, tmp_path):
    # The frames share no pixel, as when the field of view moves
    half = sns_sjicube_2832.shape[1] // 2
    sns_sjicube_2832.mask[::2, :half] = True
    sns_sjicube_2832.mask[1::2, half:] = True
    with pytest.raises(ValueError, match="No pixel has data in every frame"):
        generate_wobble_movie(sns_sjicube_2832, outdir=tmp_path, trim=True)


@pytest.mark.parametrize(("trim", "spatial"), [(False, np.s_[:, :]), (True, np.s_[7:60, 23:80])])
def test_generate_wobble_movie_leaves_out_frames_without_data(tmp_path, figures, trim, spatial):
    # SolarSoft's read_iris_l2.pro drops the three frames, and iris_check_wobble.pro trims the other five to the
    # same rows and columns
    cube = read_files(get_test_filepath(DATA_GAP_FILE))

    movie = generate_wobble_movie(cube, outdir=tmp_path, trim=trim, wobble_cadence=1 * u.s)

    assert count_frames(movie) == 5
    (figure,) = figures
    assert figure.axes[0].texts[0].get_text() == cube.time[7].isot
    np.testing.assert_array_equal(figure.axes[0].images[0].get_array(), cube[(7, *spatial)].data)


def test_generate_wobble_movie_takes_its_coordinates_from_the_first_frame_with_data(tmp_path, figures):
    cube = read_files(get_test_filepath(DATA_GAP_FILE))[2:7]
    generate_wobble_movie(cube, outdir=tmp_path)
    np.testing.assert_allclose(
        figures[0].axes[0].wcs.pixel_to_world_values(0, 0), cube[3].wcs.low_level_wcs.pixel_to_world_values(0, 0)
    )


def test_generate_wobble_movie_trim_without_data(tmp_path):
    with pytest.raises(ValueError, match="No pixel has data in every frame"):
        generate_wobble_movie(read_files(get_test_filepath(DATA_GAP_FILE))[2:5], outdir=tmp_path, trim=True)
