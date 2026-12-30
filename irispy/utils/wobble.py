import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation, patheffects

import astropy.units as u
from astropy.time import Time
from astropy.visualization import AsinhStretch, AsymmetricPercentileInterval, ImageNormalize

from sunpy.visualization.colormaps.color_tables import iris_sji_color_table

from .utils import _boolean_mask, _in_memory, _missing_pixels

__all__ = ["generate_wobble_movie"]


@u.quantity_input
def generate_wobble_movie(
    cube,
    *,
    outdir: str | Path = "./",
    trim: bool = False,
    timestamp: bool = True,
    wobble_cadence: u.s = 180 * u.s,
) -> Path:
    """
    Create a wobble movie from a slit-jaw cube.

    Empty frames are skipped before trimming and sampling. The axes are in pixels of the images shown.

    .. note::

        This requires FFmpeg. If matplotlib does not find it, set
        ``matplotlib.rcParams["animation.ffmpeg_path"]`` to the path of the FFmpeg executable.

    Parameters
    ----------
    cube : `~irispy.sji.SJICube`
        Slit-jaw images.
    outdir : Union[str, pathlib.Path], optional
        Directory for the movie. Defaults to the current working directory.
        Saving another clip from the same observation and passband in this directory
        overwrites the previous movie.
    trim : `bool`, optional
        Crop the movie to the image area shared by all nonempty frames.
        Defaults to `False`.
    timestamp : `bool`, optional
        Show the observation time on each frame.
        Defaults to `True`.
    wobble_cadence : `astropy.units.Quantity`, optional
        Target interval between observations shown in the movie.
        The frame step is ``wobble_cadence`` divided by the median time between nonempty frames,
        rounded to the nearest integer (half up) with a minimum of 1.
        Defaults to 180 seconds.

    Returns
    -------
    `pathlib.Path`
        Path to the saved movie. The filename uses the observation start time
        (``STARTOBS``), OBS ID and passband, for example
        ``iris_l2_20210905_001833_3620258102_SJI_2832_wobble.mp4``.

    Raises
    ------
    ValueError
        If all frames are empty, or if ``trim=True`` and the nonempty frames
        have no pixels in common.

    Notes
    -----
    `iris_check_wobble.pro <https://sohoftp.nascom.nasa.gov/solarsoft/iris/idl/ucar/iris_check_wobble.pro>`__
    recommends the 2832 passband for wobble movies.
    Its axes multiply the pixel numbers by the summing (2 for 2x2) to count detector pixels; here they
    count the pixels of the cube, so that they match its indices unless ``trim=True``.
    """
    cube = _in_memory(cube)
    mask = _boolean_mask(cube)
    no_data = _missing_pixels(cube)
    empty = no_data.all(axis=(1, 2))
    with_data = np.flatnonzero(~empty)
    if not with_data.size:
        msg = "No frames contain data."
        raise ValueError(msg)
    if trim:
        has_data = ~no_data.any(axis=0, where=~empty[:, np.newaxis, np.newaxis])
        if not has_data.any():
            msg = "The nonempty frames have no pixels in common. Use trim=False."
            raise ValueError(msg)
        rows, columns = has_data.sum(axis=1), has_data.sum(axis=0)
        (rows,) = np.where(rows > rows.max() * 0.8)
        (columns,) = np.where(columns > columns.max() * 0.8)
        trimmed = np.s_[:, rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
        cube, mask = cube[trimmed], mask[trimmed]
    del no_data  # Free the full-size mask before encoding the movie.
    times = cube.time
    # Downsample in time to accentuate the wobble
    step = 1
    if len(with_data) > 1:
        valid_times = times[with_data]
        cadence = np.median((valid_times[1:] - valid_times[:-1]).to_value("s"))
        # Halves round up, as IDL's ROUND does in iris_check_wobble.pro (Python's round gives round(2.5) == 2)
        step = max(1, int(wobble_cadence.to_value(u.s) / cadence + 0.5))
    frames = with_data[::step]

    start = Time(cube.meta["STARTOBS"]).strftime("%Y%m%d_%H%M%S")
    name = f"iris_l2_{start}_{cube.meta['OBSID']}_{cube.meta['TDESC1']}_wobble.mp4"
    # Keep header values from introducing path separators.
    filename = Path(outdir) / re.sub(r"[^\w\-_\. ]", "_", name)

    fig = plt.figure()
    ax = fig.add_subplot()
    colormap = iris_sji_color_table(str(int(cube.meta["TWAVE1"])))
    # 0.15% at each end, the default cutoff of the image_clipping irispy used here before (V. Hansteen's
    # port of an IDL routine by P. Suetterlin)
    vmin, vmax = AsymmetricPercentileInterval(0.15, 99.85).get_limits(cube.data[~mask])
    image = ax.imshow(
        cube.data[frames[0]],
        origin="lower",
        cmap=colormap,
        norm=ImageNormalize(vmin=vmin, vmax=vmax, stretch=AsinhStretch()),
    )
    # Not solar coordinates, as each image has its own pointing
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    if timestamp:
        title = ax.text(
            0.5,
            0.95,
            str(times[frames[0]]),
            color="w",
            transform=ax.transAxes,
            ha="center",
            path_effects=[patheffects.withStroke(linewidth=3, foreground="black")],
        )
    else:
        title = ax.text(0.5, 0.95, "")

    def update(i):
        image.set_array(cube.data[i])
        if timestamp:
            title.set_text(str(times[i]))
        return image, title

    anim = animation.FuncAnimation(fig, func=update, frames=frames, blit=True, repeat=False)
    try:
        anim.save(filename, writer=animation.FFMpegWriter(fps=12))
    finally:
        plt.close(fig)
    return filename
