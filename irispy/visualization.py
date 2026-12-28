import matplotlib as mpl
import numpy as np
from mpl_animators import ArrayAnimatorWCS

import astropy.units as u
from astropy.visualization import AsymmetricPercentileInterval
from astropy.wcs import WCS
from astropy.wcs.wcsapi import BaseHighLevelWCS, HighLevelWCSWrapper, SlicedLowLevelWCS

import sunpy.visualization.colormaps as cm  # NOQA: F401
from ndcube.visualization.mpl_plotter import MatplotlibPlotter
from ndcube.visualization.mpl_sequence_plotter import MatplotlibSequencePlotter, SequenceAnimator
from ndcube.visualization.plotting_utils import prep_plot_kwargs

__all__ = []


LAT_LABELS = [
    "custom:pos.helioprojective.lat",
    "helioprojective latitude",
    "hplt-tan",
    "hplt",
    "lat",
    "latitude",
]
LON_LABELS = [
    "custom:pos.helioprojective.lon",
    "helioprojective longitude",
    "hpln-tan",
    "hpln",
    "lon",
    "longitude",
]
TIME_LABELS = ["time (utc)", "time"]
WAVELENGTH_LABELS = ["wavelength", "wave", "em.wl"]
SCAN_LABELS = set(LON_LABELS + LAT_LABELS)
_RASTER_LABELS = {"raster": "Scan number", "step": "Raster step", "slit row": "Slit row"}
LON_AXIS_LABEL = "Helioprojective Longitude [arcsec]"
LAT_AXIS_LABEL = "Helioprojective Latitude [arcsec]"


def _shorten_slider_label(label):
    label_parts = {label_part.strip().lower() for label_part in str(label).split(" / ")}
    if label_parts.intersection(WAVELENGTH_LABELS):
        return "Wavelength"
    if label_parts.intersection(TIME_LABELS):
        return "Time"
    if label_parts and label_parts.issubset(SCAN_LABELS):
        return "Scan"
    return label


def set_axis_properties(ax, units=()):
    """
    Set the axis colors and labels for IRIS SJI and Raster data.
    """
    if isinstance(ax, ArrayAnimatorWCS):
        ax = ax.axes
    for i, axis in enumerate(ax.coords):
        # Slit spectra can be too narrow to label every tick.
        if axis.default_label.lower() in (*WAVELENGTH_LABELS, "velocity"):
            axis.set_ticklabel(exclude_overlapping=True)
        # WCSAxes labels an explicit unit. Keep its label and tick formatting together.
        if i < len(units) and units[i] is not None:
            continue
        if axis.default_label.lower() in WAVELENGTH_LABELS:
            axis.set_format_unit(u.nm)
            axis.set_major_formatter("x.xx")
            axis.set_axislabel("Wavelength [$\\mathrm{nm}$]")
        elif axis.default_label in _RASTER_LABELS:
            axis.set_major_formatter("x")
            axis.set_axislabel(_RASTER_LABELS[axis.default_label])
        elif axis.default_label.lower() in LAT_LABELS:
            _set_axis_properties(axis, LAT_AXIS_LABEL, "red")
        elif axis.default_label.lower() in LON_LABELS:
            _set_axis_properties(axis, LON_AXIS_LABEL, "black")


def _set_axis_properties(axis, label, color):
    """
    Set the axis colors and labels for IRIS SJI and Raster data.

    Parameters
    ----------
    axis : `~astropy.visualization.wcsaxes.core.WCSAxes`
        The axis to set the colors and labels for.
    label : str
        The label to use for the axis.
    color : str
        The color to use for the axis label.
    """
    axis.set_ticklabel(color, fontsize=8)
    axis.set_axislabel(label, color=color, fontsize=8)


def _scan_plot_wcs(cube, plot_axes):
    """
    Return a display WCS when scans appear on a plot axis, otherwise ``None``.
    """
    wcs = cube.wcs.low_level_wcs
    names = wcs.pixel_axis_names
    if "raster" not in names:
        return None
    axes, _, _ = prep_plot_kwargs(len(names), wcs, plot_axes, None, None)
    if axes[names.index("raster")] not in ("x", "y"):
        return None

    # WCSAxes samples fractional pixels for ticks. Only integer scans have a pointing and time.
    display = WCS(naxis=len(names))
    display.wcs.crpix = np.ones(len(names))
    display.wcs.cname = list(names)
    if "wavelength" in names:
        # Wavelength is the first pixel axis whenever it remains in the slice.
        display.wcs.cunit[0] = "nm"
        display.wcs.crval[0] = cube.spectral_axis[0].to_value(u.nm)
        display.wcs.cdelt[0] = cube.spectral_dispersion.to_value(u.nm)
    return display


def _map_aspect(cube, wcs, plot_axes):
    """
    The ``aspect`` that draws a 2D map with its true proportions, `None` for other
    images.

    ``plot_axes`` is in pixel order, as `ndcube` passes it to ``_plot_2D_cube``.
    """
    axes = set(wcs.world_axis_physical_types)
    # A raster map also gives the detector time of each step.
    timed_scan = "step" in wcs.pixel_axis_names and "time" in axes
    if timed_scan:
        axes.remove("time")
    spatial = axes == {"custom:pos.helioprojective.lon", "custom:pos.helioprojective.lat"}
    # The step axis of a sit-and-stare is time, along which the slit only follows solar rotation; without
    # metadata a cube cannot tell one from a raster.
    if not spatial or not cube.meta or cube.meta.get("NRASTERP") == 1:
        return None
    nx, ny = cube.data.shape[::-1]
    wcs = HighLevelWCSWrapper(wcs)

    def sky(x, y):
        world = wcs.pixel_to_world(x, y)
        return world[0] if timed_scan else world

    # Raster pixel axes are (slit row, step). Measure the slit at the nearest step with pointing.
    vertical = sky(np.full(ny, nx // 2), np.arange(ny))
    middle = ny // 2
    if timed_scan and not np.isfinite(vertical.Tx[middle]):
        valid = np.flatnonzero(np.isfinite(vertical.Tx))
        if valid.size < 2:
            return None
        middle = valid[np.abs(valid - middle).argmin()]
    horizontal = sky(np.arange(nx), np.full(nx, middle))

    # Average the spacing between the first and last measured pixels to reduce pointing jitter.
    scale = []
    for line in (horizontal, vertical):
        finite = np.flatnonzero(np.isfinite(line.Tx))
        if finite.size < 2:
            return None
        scale.append(line[finite[0]].separation(line[finite[-1]]) / (finite[-1] - finite[0]))
    return (scale[plot_axes.index("y")] / scale[plot_axes.index("x")]).to_value(u.one)


def _prepare_slider_labels(cube, plot_axes, kwargs, scans=None):
    # Sliders follow array order, with the sequence slider last.
    sliders = [i for i, axis in enumerate(reversed(plot_axes)) if axis is None]
    sizes = [cube.shape[i] for i in sliders]
    labels = kwargs.pop("slider_labels", None)
    if labels is None:
        # The FITS reader has no pixel axis names to distinguish step from slit row.
        wcs = cube.wcs.low_level_wcs
        unnamed_spectrum = "em.wl" in wcs.world_axis_physical_types and not any(wcs.pixel_axis_names)
        if cube.data.ndim == 3 and (scans is not None or unnamed_spectrum):
            names = ["Raster step", "Slit row", "Wavelength"]
            labels = [names[i] for i in sliders]
        elif scans is not None and not sliders:
            labels = []
        else:
            return
        if scans is not None:
            labels.append("Scan number")
    if scans is not None:
        sizes.append(scans)
    kwargs["slider_labels"] = [label for i, label in enumerate(labels) if i >= len(sizes) or sizes[i] > 1]


class IRISArrayAnimatorWCS(ArrayAnimatorWCS):
    def _apply_coord_params(self, axes):
        # mpl-animators resets the WCS on every frame, including line plots.
        super()._apply_coord_params(axes)
        units = [self.coord_params.get(i, {}).get("format_unit") for i in range(self.wcs.world_n_dim)]
        set_axis_properties(axes, units)
        if tuple(self.wcs.pixel_axis_names[:2]) == ("wavelength", "slit row") and self.slices_wcsaxes[:2] == ["x", "y"]:
            axes.coords["latitude"].set_ticklabel_position("l")

    def _get_2d_plot_limits(self):
        # A masked slit row has no percentiles. Leave the color limits unchanged.
        if not np.isfinite(self.data_transposed).any():
            return None, None
        return super()._get_2d_plot_limits()

    def update_plot_1d(self, val, line, slider):
        # mpl-animators cannot rescale an empty spectrum. Keep the previous limits.
        frame = self.data[self.frame_index]
        if self.ylim == "dynamic" and not np.isfinite(frame).any():
            self.axes.reset_wcs(wcs=self.wcs, slices=self.slices_wcsaxes)
            line.set_ydata(frame)
            slider.cval = val
            return
        super().update_plot_1d(val, line, slider)

    # A fixed scan and step leave no slider to select or move.
    def _set_active_slider(self, ind):
        if self.num_sliders:
            super()._set_active_slider(ind)

    def _key_press(self, event):
        if self.num_sliders:
            super()._key_press(event)

    def get_animation(self, *args, **kwargs):
        if not self.num_sliders:
            msg = "This plot has one frame. Use fig.savefig() to save the image."
            raise ValueError(msg)
        return super().get_animation(*args, **kwargs)

    def _compute_slider_labels_from_wcs(self, slices):
        labels = super()._compute_slider_labels_from_wcs(slices)
        # Both scan and step change time, but a slider selects just one pixel axis.
        names = [name for name, axis in zip(self.wcs.pixel_axis_names, slices, strict=True) if axis not in ("x", "y")]
        return [
            _RASTER_LABELS.get(name or label, _shorten_slider_label(label))
            for name, label in zip(reversed(names), labels, strict=True)
        ]


class IRISSequenceAnimator(SequenceAnimator, IRISArrayAnimatorWCS):
    def __init__(self, sequence, **kwargs):
        cube = sequence.data[0]
        axes, _, _ = prep_plot_kwargs(cube.data.ndim, cube.wcs, kwargs.get("plot_axes"), None, None)
        if isinstance(sequence.shape[1], tuple):
            if list(axes) != ["x", "y", None] or kwargs.get("axes_coordinates") is not None:
                msg = "Scans have different numbers of steps. To use these axes, plot each scan separately."
                raise ValueError(msg)
            # ndcube's explode_along_axis uses the length of the first scan for every scan.
            frames = [scan[i] for scan in sequence.data for i in range(scan.shape[0])]
            sequence = type(sequence)(frames, common_axis=None)
            kwargs.pop("plot_axes", None)
            if kwargs.get("slider_labels") is None:
                kwargs["slider_labels"] = ["Exposure"]
        else:
            _prepare_slider_labels(cube, axes, kwargs, len(sequence.data))
            if len(sequence.data) == 1:
                kwargs.update(slider_functions=[], slider_ranges=[])
        super().__init__(sequence, **kwargs)

    def _sequence_slider_function(self, val, artist, slider):
        super()._sequence_slider_function(val, artist, slider)
        self._apply_coord_params(self.axes)


def _registered_colormap(name):
    """
    ``name`` when matplotlib knows that colormap, viridis otherwise.
    """
    return name if name in mpl.colormaps else "viridis"


def _make_map(data, header, unit, mask):
    """
    A `sunpy.map.Map` of ``data`` and ``mask`` with a copy of ``header`` that gives
    ``unit`` as its BUNIT.
    """
    from sunpy.map import Map  # NOQA: PLC0415

    # The IRIS DN units, such as DN_IRIS_SJI_1330, are not FITS units; sunpy reads DN
    bases = [u.DN if base.name.startswith("DN_IRIS") else base for base in unit.bases]
    header = header.copy()
    header["bunit"] = u.CompositeUnit(unit.scale, bases, unit.powers).to_string()
    return Map(data, header, mask=None if mask is None else np.asarray(mask))


def _sji_cmap_name(meta):
    """
    The sunpy color table of a slit-jaw or AIA cube's passband or of a Hinode/SOT cube,
    viridis without one.
    """
    # Hinode/SOT cubes have TWAVE1 = 0. sunpy's SOTMap plots with hinodesotintensity, but sunpy makes
    # GenericMaps of the broadband ("SOT") and SP ("SOT-SP") files.
    if meta.get("INSTRUME", "").startswith("SOT"):
        return "hinodesotintensity"
    # A cube built by hand may have no TWAVE1
    twave = meta.get("TWAVE1")
    if not twave:
        return "viridis"
    # sunpy registers the AIA tables as sdoaia<channel>. Its AIA maps build that name from TELESCOP,
    # which is blank in the AIA files supplied with IRIS, and ask for the unregistered aia<channel>.
    prefix = "sdoaia" if meta.get("INSTRUME", "").startswith("AIA") else "irissji"
    return _registered_colormap(f"{prefix}{int(twave)}")


class _IRISPlotMixin:
    """
    Shared IRIS plot behavior for cube and sequence plotters.
    """

    def _default_cmap_name(self):
        # sunpy registers the IRIS spectrograph color tables as irissjiFUV and irissjiNUV
        return _registered_colormap(f"irissji{getattr(self._ndcube.meta, 'detector_band', '')}")

    def plot(self, *args, **kwargs):
        """
        Plot the cube with IRIS defaults.

        If ``cmap`` is falsey, the color table of the data is used: the IRIS passband
        table for slit-jaw images, the sunpy ``sdoaia`` table of the channel for AIA
        cubes, the sunpy ``hinodesotintensity`` table for Hinode/SOT cubes and the IRIS
        FUV or NUV table for spectrograms. Line plots ignore ``cmap``. Other arguments
        pass to the parent plotter.

        A 2D map, such as a cut of a scanning raster at one wavelength, a moment map or
        a Hinode/SOT-SP scan, is drawn with its true proportions unless ``aspect`` is
        given. Maps of a sit-and-stare keep square pixels.

        When an axis spans scans, the plot shows indices in the current slice and
        wavelength where available. Supply ``axes_units`` for these display axes in
        array order. An explicit ``wcs`` or ``axes_coordinates`` overrides this choice.
        Select one scan to see sky coordinates.

        A slider appears only when its axis has more than one sample. For a single
        frame, use ``fig.savefig()`` to save the image. ``get_animation()`` requires
        more than one frame.

        For 3D scans with different numbers of steps, one slider shows all exposures in
        order. Select one scan before choosing other axes or coordinates.

        By default the colors run linearly from the minimum to the maximum of the image,
        or of the first frame of an animation, which the other frames keep. A few bright
        pixels, such as cosmic-ray hits, can then leave little contrast.

        ``clip_interval=(1, 99.5) * u.percent`` sets them to those percentiles of the
        image, or of each frame.
        """
        plot_axes = args[1] if isinstance(self, MatplotlibPlotter) and len(args) > 1 else kwargs.get("plot_axes")
        if len(self._ndcube.shape) == 1 or (plot_axes is not None and "y" not in plot_axes):
            kwargs.pop("cmap", None)
        else:
            kwargs["cmap"] = kwargs.get("cmap") or self._default_cmap_name()
        if isinstance(self, MatplotlibPlotter) and len(args) < 3 and kwargs.get("axes_coordinates") is None:
            if kwargs.get("wcs") is None and (display := _scan_plot_wcs(self._ndcube, plot_axes)) is not None:
                kwargs["wcs"] = display
                kwargs["axes_coordinates"] = display.world_axis_names
                # ndcube resets a supplied image projection, but keeps it for a line plot.
                axes = args[0] if args else kwargs.get("axes")
                if display.pixel_n_dim == 1 and axes is not None:
                    axes.reset_wcs(wcs=display)
            elif len(self._ndcube.shape) > 1:
                # Keep both sky coordinates on a scan map. Time also varies with the step.
                projection = kwargs.get("wcs") or self._ndcube.wcs
                wcs = projection.low_level_wcs
                if "spect.dopplerVeloc" in wcs.world_axis_physical_types:
                    kwargs["axes_coordinates"] = list(wcs.world_axis_names)
                elif {"step", "slit row"}.issubset(wcs.pixel_axis_names) and self._ndcube.meta.get("NRASTERP") != 1:
                    kwargs["axes_coordinates"] = [name for name in wcs.world_axis_physical_types if name != "time"]
                if kwargs.get("axes_coordinates") is not None:
                    # ndcube otherwise adds extra coordinates when given explicit axis names.
                    kwargs["wcs"] = projection
        ax = super().plot(*args, **kwargs)
        if isinstance(ax, IRISArrayAnimatorWCS):
            # Give the sliders the full figure width even for narrow spectral windows.
            ax.divider.set_aspect(False)
        else:
            units = args[3] if len(args) > 3 else kwargs.get("axes_units")
            set_axis_properties(ax, list(reversed(units)) if isinstance(units, (tuple, list)) else [units])
        return ax


class IRISPlotter(_IRISPlotMixin, MatplotlibPlotter):
    def _not_visible_coords(self, axes, axes_coordinates):
        # WCSAxes normalizes aliases such as Velocity to lowercase.
        names = [name.lower() if name else name for name in axes_coordinates]
        return super()._not_visible_coords(axes, names)

    def _plot_2D_cube(  # NOQA: N802
        self, wcs, axes=None, plot_axes=None, axes_coordinates=None, axes_units=None, data_unit=None, **kwargs
    ):
        if "aspect" not in kwargs:
            kwargs["aspect"] = _map_aspect(self._ndcube, wcs, plot_axes)
        # ndcube passes clip_interval on to imshow, which rejects it; remove this once the minimum
        # ndcube applies it to 2D cubes, as its animations do.
        if (clip_interval := kwargs.pop("clip_interval", None)) is not None:
            if len(clip_interval) != 2:
                msg = "A range of 2 values must be specified for clip_interval."
                raise ValueError(msg)
            data = self._ndcube.data if data_unit is None else self._ndcube.quantity.to_value(data_unit)
            interval = AsymmetricPercentileInterval(*clip_interval.to_value(u.percent))
            image = np.ma.masked_array(data, self._ndcube.mask)
            if np.isfinite(image).any():
                kwargs["vmin"], kwargs["vmax"] = interval.get_limits(image)
        ax = super()._plot_2D_cube(wcs, axes, plot_axes, axes_coordinates, axes_units, data_unit, **kwargs)
        # Both sky coordinates vary along the slit. Keep latitude on the primary axis.
        if tuple(wcs.pixel_axis_names) == ("wavelength", "slit row"):
            ax.coords["latitude"].set_ticklabel_position("l" if plot_axes[0] == "x" else "b")
        return ax

    def _prep_animate_args(self, wcs, plot_axes, axes_units, data_unit):
        # SequenceAnimator passes the high-level WCS of each scan.
        if isinstance(wcs, BaseHighLevelWCS):
            wcs = wcs.low_level_wcs
        data, wcs, plot_axes, _ = super()._prep_animate_args(wcs, plot_axes, None, data_unit)
        # mpl-animators gives a one-position slider identical limits. Fix that axis in both data and WCS.
        fixed = [axis == 0 and size == 1 for axis, size in zip(plot_axes, data.shape[::-1], strict=True)]
        if any(fixed):
            item = tuple(0 if drop else slice(None) for drop in reversed(fixed))
            data = data[item]
            if axes_units is not None:
                kept = wcs.axis_correlation_matrix[:, np.logical_not(fixed)].any(axis=1)
                axes_units = [unit for unit, keep in zip(axes_units, kept, strict=True) if keep]
            wcs = SlicedLowLevelWCS(wcs, item)
            plot_axes = [axis for axis, drop in zip(plot_axes, fixed, strict=True) if not drop]
        # Display axes can share a physical type or have none. Address them by position.
        coord_params = {i: {"format_unit": unit} for i, unit in enumerate(axes_units or []) if unit is not None}
        return data, wcs, plot_axes, coord_params

    def _animate_cube(
        self,
        wcs,
        plot_axes=None,
        axes_coordinates=None,
        axes_units=None,
        data_unit=None,
        **kwargs,
    ):
        _prepare_slider_labels(self._ndcube, plot_axes, kwargs)
        data, wcs, plot_axes, coord_params = self._prep_animate_args(wcs, plot_axes, axes_units, data_unit)
        ax = IRISArrayAnimatorWCS(data, wcs, plot_axes, coord_params=coord_params, **kwargs)
        # The first draw has already applied the coordinate parameters.
        self._apply_axes_coordinates(ax.axes, axes_coordinates)
        for hidden in self._not_visible_coords(ax.axes, axes_coordinates):
            ax.coord_params.setdefault(hidden, {})["ticks"] = False
        return ax


class SJIPlotter(IRISPlotter):
    def _default_cmap_name(self):
        return _sji_cmap_name(self._ndcube.meta)


class IRISSequencePlotter(_IRISPlotMixin, MatplotlibSequencePlotter):
    def animate(self, sequence_axis_coords=None, sequence_axis_unit=None, **kwargs):
        """
        Animate the `~ndcube.NDCubeSequence` with the sequence axis as a slider.

        Keyword arguments are passed to
        `ndcube.visualization.mpl_plotter.MatplotlibPlotter.plot` and therefore only
        apply to cube axes, not the sequence axis.
        See that method's docstring for definition of keyword arguments.

        Parameters
        ----------
        sequence_axis_coords: `str` optional
            The name of the coordinate in `~ndcube.NDCubeSequence.sequence_axis_coords`
            to be used as the slider pixel values.
            If None, array indices will be used.

        sequence_axis_unit: `astropy.units.Unit` or `str`, optional
            The unit in which the sequence_axis_coordinates should be displayed.
            If None, the default unit will be used.
        """
        return IRISSequenceAnimator(
            self._ndcube, sequence_axis_coords=sequence_axis_coords, sequence_axis_unit=sequence_axis_unit, **kwargs
        )
