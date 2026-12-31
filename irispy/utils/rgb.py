"""
False-color (RGB) rendering of IRIS spectrogram cubes.

Each spectrum is treated as a spectral power distribution and converted to one sRGB
color. Brightness and hue depend on both intensity and spectral shape, so Doppler shifts
and line asymmetries show up as color.
"""

import warnings

import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np

import astropy.units as u

from irispy._visualization import LAT_AXIS_LABEL, LON_AXIS_LABEL
from irispy.spectrograph import _wavelength_indices
from irispy.utils._spectral import _to_unit, check_velocity_range, resolve_rest_wavelength
from irispy.utils.utils import _boolean_mask, _import_optional, _in_memory

__all__ = ["calculate_rgb", "plot_rgb"]

# The fraction of the grid cell of the image that the colorbar takes
_COLORBAR_FRACTION = 0.1


def _colorbar_axes(ax):
    """
    Split the grid cell of ``ax`` to make space for the colorbar.

    The layout engine ignores a colorbar from `mpl_toolkits.axes_grid1`, so neighboring
    panels overlap it. Constrained layout moves one from
    `matplotlib.colorbar.make_axes_gridspec` into a margin.
    """
    figure = ax.get_figure()
    # Without a layout engine, the gap must be wide enough for the tick labels.
    pad = 0.08 if figure.get_layout_engine() is not None else 0.5
    widths = [1 - _COLORBAR_FRACTION, _COLORBAR_FRACTION]
    gridspec = ax.get_subplotspec().subgridspec(1, 2, width_ratios=widths, wspace=pad)
    ax.set_subplotspec(gridspec[0])
    return figure.add_subplot(gridspec[1])


def _wavelength_limits(wavelength, rest_wavelength, velocity_range):
    """
    Return the wavelengths that are mapped to the ends of the visible range.

    These are the ends of ``velocity_range``, or of ``wavelength`` if ``velocity_range``
    is `None`.
    """
    wavelength = u.Quantity(wavelength).to(u.AA)
    if velocity_range is None:
        return wavelength.min(), wavelength.max()
    check_velocity_range(velocity_range)
    lower, upper = velocity_range.to(u.AA, equivalencies=u.doppler_optical(rest_wavelength))
    if not _wavelength_indices(wavelength, (lower, upper), allow_empty=True).size:
        msg = (
            f"No wavelength of the window, {wavelength.min():.3f} to {wavelength.max():.3f}, lies within "
            f"velocity_range={velocity_range} of rest_wavelength={rest_wavelength.to(u.AA):.3f}; "
            "pass velocity_range=None to map the whole window"
        )
        raise ValueError(msg)
    return lower, upper


@u.quantity_input
def calculate_rgb(
    cube,
    *,
    velocity_range: u.Quantity[u.km / u.s] | None = (-100, 100) * u.km / u.s,
    rest_wavelength: u.AA = None,
    velocity_norm=None,
    vmin=None,
    vmax=None,
    stretch=None,
):
    """
    Convert the spectra in a spectrogram cube into a false-color RGB image.

    Wavelengths are converted to optical Doppler velocities from the rest wavelength
    and transformed by ``velocity_norm`` before they are mapped to the visible range.

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube`
        Spectra of any shape, such as one exposure, one scan or several scans.
    velocity_range : `astropy.units.Quantity` or `None`, optional
        ``(lower, upper)`` Doppler velocities from ``rest_wavelength`` mapped to the blue
        and red ends of the visible range, or `None` to map the whole window. Wavelengths
        outside contribute no color. A range with no wavelength of the window raises a
        `ValueError`. Defaults to ``(-100, 100) * u.km / u.s``.
    rest_wavelength : `astropy.units.Quantity`, optional
        Rest wavelength for ``velocity_range`` and ``velocity_norm``. Pass it if the
        :ref:`default rest wavelength <irispy-default-rest-wavelength>` is ambiguous or unavailable.
    velocity_norm : `callable`, optional
        Increasing function of the velocity. It gets a scalar or array
        `~astropy.units.Quantity` and must return plain numbers. Defaults to a linear mapping
        of the velocity. For example, ``lambda v: np.arcsinh(v.to_value(u.km / u.s) / 25)``
        makes small shifts easier to see and compresses large ones.
    vmin : `astropy.units.Quantity`, optional
        Intensity mapped to black. Defaults to zero. ``u.DN`` means the DN of the data.
    vmax : `astropy.units.Quantity`, optional
        Intensity mapped to full brightness. Defaults to the 99.9th percentile of the
        finite data of all spectra in ``cube``. ``u.DN`` means the DN of the data.
    stretch : `callable`, optional
        Function applied to the intensity after it is scaled so that ``vmin`` is 0 and
        ``vmax`` is 1, for example `numpy.sqrt` to brighten faint structures. Pixels
        brighter than ``vmax`` are above 1.

    Returns
    -------
    rgb : `numpy.ndarray`
        Shape ``(*spatial_shape, 3)``, values in [0, 1], spatial axes in cube order.
        NaN for a spectrum with no unmasked, finite pixel within ``velocity_range``,
        which `plot_rgb` leaves blank.
    colorbar : `tuple`
        ``(intensity, wavelength, rgb)`` for the two dimensional colorbar, ready for
        `matplotlib.pyplot.pcolormesh`. Each color is that of a spectrum with signal in
        only one wavelength pixel. Real lines are wider and can have other colors at the
        same peak intensity, so the colorbar does not give their intensity or velocity.
    """
    colorsynth = _import_optional("colorsynth", "rgb")
    axis_wavelength = cube.wavelength_axis
    wavelength = u.Quantity(cube.spectral_axis).to(u.AA)
    if rest_wavelength is not None or velocity_range is not None or velocity_norm is not None:
        rest_wavelength = resolve_rest_wavelength(cube, rest_wavelength)
    wavelength_min, wavelength_max = _wavelength_limits(wavelength, rest_wavelength, velocity_range)
    mapped = _wavelength_indices(wavelength, (wavelength_min, wavelength_max))
    vmin = 0 if vmin is None else _to_unit(vmin, cube.unit, "vmin").value
    vmax = None if vmax is None else _to_unit(vmax, cube.unit, "vmax").value
    cube = _in_memory(cube)
    data = np.ma.filled(np.ma.MaskedArray(cube.data, mask=_boolean_mask(cube), dtype=float), np.nan)
    data[np.isinf(data)] = np.nan  # blank like a masked pixel
    mapped_slice = [slice(None)] * data.ndim
    mapped_slice[axis_wavelength] = slice(mapped[0], mapped[-1] + 1)
    no_data = ~np.isfinite(data[tuple(mapped_slice)]).any(axis=axis_wavelength)

    def wavelength_norm(w):
        doppler = u.doppler_optical(rest_wavelength)
        # A SpectralCoord does not convert to velocity without its own Doppler settings.
        return velocity_norm(u.Quantity(w).to(u.km / u.s, equivalencies=doppler))

    shape = [1] * data.ndim
    shape[axis_wavelength] = wavelength.size
    wavelength = wavelength.reshape(shape)
    if vmax is None:
        if not np.any(np.isfinite(data)):
            msg = "Every pixel is masked or non-finite, so there is no intensity range to map"
            raise ValueError(msg)
        vmax = np.nanpercentile(data, 99.9)
    # Subtract vmin, as the colorbar labels from colorsynth always start at 0 (sun-data/colorsynth#27)
    rgb, (intensity, *colorbar) = colorsynth.rgb_and_colorbar(
        spd=data - vmin,
        wavelength=wavelength,
        axis=axis_wavelength,
        spd_min=0,
        spd_max=vmax - vmin,
        # Data below vmin are negative here, which a stretch such as sqrt would turn into NaN.
        spd_norm=None if stretch is None else (lambda x: stretch(np.clip(x, 0, None))),
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
        wavelength_norm=None if velocity_norm is None else wavelength_norm,
    )
    rgb = np.moveaxis(rgb, axis_wavelength, -1)
    rgb[no_data] = np.nan
    return rgb, (intensity + vmin, *colorbar)


def plot_rgb(
    cube,
    *,
    ax=None,
    velocity_range=(-100, 100) * u.km / u.s,
    velocity_norm=None,
    vmin=None,
    vmax=None,
    stretch=None,
    aspect=None,
    rest_wavelength=None,
):
    """
    Plot a spectrogram cube as a false-color image.

    The horizontal axis is longitude for a raster and time for a sit-and-stare, whose
    longitude would only show solar rotation. For another layout, plot the output of `calculate_rgb`.

    Leading and trailing steps without pointing are omitted. A gap between
    measured steps raises `ValueError`. Plot each continuous slice separately
    with the same ``vmax`` to compare colors.

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube`
        A three dimensional cube with one wavelength axis.
    ax : `matplotlib.axes.Axes`, optional
        Axes to draw on. The two dimensional colorbar takes part of their space, so they must be in a
        gridspec, as axes from `matplotlib.pyplot.subplots` are. By default, a new figure is created.
    velocity_range : `astropy.units.Quantity` or `None`, optional
        Doppler velocities mapped to the blue and red ends of the visible range, or `None`
        to map the whole window, as in `calculate_rgb`.
    velocity_norm : `callable`, optional
        Transform of the Doppler velocity, as in `calculate_rgb`. Defaults to a linear
        mapping of the velocity.
    vmin, vmax : `astropy.units.Quantity`, optional
        Intensities mapped to black and to full brightness, as in `calculate_rgb`.
    stretch : `callable`, optional
        Function applied to the scaled intensity, as in `calculate_rgb`, for example `numpy.sqrt`.
    aspect : `str` or `float`, optional
        Aspect ratio of the image axes. Defaults to ``"equal"`` for a raster and ``"auto"`` for a
        sit-and-stare; use ``"auto"`` for a raster with few steps too.
    rest_wavelength : `astropy.units.Quantity` or `False`, optional
        Rest wavelength for the color mapping and the optical Doppler velocity axis,
        with the same default as in `calculate_rgb`. `False` hides the velocity axis and
        keeps the default color mapping. To plot spectra without a rest wavelength, use
        ``False`` with ``velocity_range=None`` and ``velocity_norm=None``.

    Returns
    -------
    `matplotlib.axes.Axes`
        The axes the image was drawn on.

    Notes
    -----
    The colorbar shows the colors of spectra with signal in only one wavelength pixel. The
    colors of the image also depend on the width and asymmetry of the line, so the colorbar
    does not give the intensity or velocity of a line.
    """
    if len(cube.shape) != 3:
        msg = (
            f"plot_rgb draws one scan, not a cube of shape {cube.shape}. "
            "Select a scan, such as cube[0], or use calculate_rgb for the colors alone."
        )
        raise ValueError(msg)
    show_velocity = rest_wavelength is not False
    mapping_rest = rest_wavelength if show_velocity else None
    if mapping_rest is None and (show_velocity or velocity_range is not None):
        mapping_rest = resolve_rest_wavelength(cube)
    # calculate_rgb checks the units of the arguments, so it comes before _wavelength_limits
    rgb, (intensity, wavelength, rgb_colorbar) = calculate_rgb(
        cube,
        velocity_range=velocity_range,
        rest_wavelength=mapping_rest,
        velocity_norm=velocity_norm,
        vmin=vmin,
        vmax=vmax,
        stretch=stretch,
    )
    wavelength_min, wavelength_max = _wavelength_limits(cube.spectral_axis, mapping_rest, velocity_range)
    coords = cube.axis_world_coords("custom:pos.helioprojective.lon")[0]
    latitude = coords.Ty.to_value(u.arcsec)
    sit_and_stare = (cube.meta or {}).get("NRASTERP") == 1
    if sit_and_stare:
        time = matplotlib.dates.date2num(cube.time.to_datetime())
        horizontal = np.broadcast_to(time[:, np.newaxis], latitude.shape)
    else:
        horizontal = coords.Tx.to_value(u.arcsec)
    # pcolormesh estimates cell edges from neighboring positions, even across gaps.
    steps = np.flatnonzero(np.isfinite(horizontal).all(axis=1) & np.isfinite(latitude).all(axis=1))
    if steps.size < 2 or latitude.shape[1] < 2 or np.any(np.diff(steps) > 1):
        msg = (
            "To determine pixel spacing, select one continuous range with pointing and at least "
            "two pixels along each axis. Use `calculate_rgb` for the colors alone."
        )
        raise ValueError(msg)
    span = slice(steps[0], steps[-1] + 1)
    if ax is None:
        _, ax = plt.subplots(constrained_layout=True)
    cax = _colorbar_axes(ax)
    with warnings.catch_warnings():
        # Pointing jitter makes raster coordinates non-monotonic; matplotlib's warning is noise here.
        warnings.filterwarnings("ignore", message="The input coordinates to pcolormesh")
        ax.pcolormesh(horizontal[span], latitude[span], rgb[span], shading="nearest")
    if aspect is None:
        aspect = "auto" if sit_and_stare else "equal"
    ax.set_aspect(aspect)
    if aspect != "auto":
        # Set both box aspects so that the colorbar keeps the height of the image. The layout engine
        # would replace an axes locator.
        scale = 1.0 if aspect == "equal" else float(aspect)
        width = abs(np.subtract(*ax.get_xlim()))
        height = abs(np.subtract(*ax.get_ylim()))
        box_aspect = scale * height / width
        ax.set_box_aspect(box_aspect)
        cax.set_box_aspect(box_aspect * (1 - _COLORBAR_FRACTION) / _COLORBAR_FRACTION)
    if sit_and_stare:
        locator = matplotlib.dates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(locator))
    ax.set_xlabel("Time [UTC]" if sit_and_stare else LON_AXIS_LABEL)
    ax.set_ylabel(LAT_AXIS_LABEL)
    cax.pcolormesh(intensity, wavelength.to_value(u.AA), rgb_colorbar)
    # Only the mapped range carries color.
    cax.set_ylim(wavelength_min.to_value(u.AA), wavelength_max.to_value(u.AA))
    cax.ticklabel_format(useOffset=False)
    cax.set_xlabel(
        f"Single-bin\nintensity [{cube.unit:latex_inline}]" if cube.unit is not None else "Single-bin\nintensity"
    )
    cax.set_ylabel(r"Wavelength [$\mathrm{\AA}$]")
    if not show_velocity:
        # No velocity axis, so the wavelength labels take the right-hand side.
        cax.yaxis.set_label_position("right")
        cax.yaxis.tick_right()
        return ax
    doppler = u.doppler_optical(mapping_rest)
    cax_velocity = cax.secondary_yaxis(
        "right",
        functions=(
            lambda wl: (wl * u.AA).to_value(u.km / u.s, equivalencies=doppler),
            lambda v: (v * u.km / u.s).to_value(u.AA, equivalencies=doppler),
        ),
    )
    cax_velocity.ticklabel_format(useOffset=False)
    cax_velocity.set_ylabel(r"Doppler Velocity [km s$^{-1}$]")
    return ax
