import textwrap
from typing import override
from functools import wraps, cached_property

import numpy as np

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from astropy.wcs.wcsapi import HighLevelWCSWrapper, SlicedLowLevelWCS, high_level_objects_to_values

from ndcube import NDCollection
from ndcube.utils.cube import get_crop_item_from_points
from ndcube.visualization import PlotterDescriptor
from ndcube.wcs.tools import unwrap_wcs_to_fitswcs
from sunraster import SpectrogramCube as SpecCube
from sunraster import SpectrogramSequence as SpecSeq

from irispy._gwcs import _slit_coverage
from irispy._wcs import _celestial_frame_from_cube, _raster_epoch, _root_wcs, _wcs_array_axis_physical_types
from irispy.meta import SGMeta
from irispy.utils.constants import SLIT_WIDTH
from irispy.visualization import IRISPlotter, IRISSequencePlotter, _make_map

__all__ = ["MosaicCube", "RasterCollection", "SpectrogramCube", "SpectrogramCubeSequence"]


class _RasterSlice(SlicedLowLevelWCS):
    """
    Check detector time before Astropy discards a fixed step or raster pixel.

    Slice the cube to retain this check. A plain SlicedLowLevelWCS flattens nested
    slices onto the original WCS, bypassing this inverse.
    """

    def __init__(self, cube, item):
        super().__init__(cube.wcs.low_level_wcs, item)
        self._epoch = _raster_epoch(cube)

    @cached_property
    def _midpoints(self):
        # Use the full remaining axis so range slices still give off-array pixels.
        raster, step = self._slices_array[:2]
        if isinstance(raster, slice):
            raster = np.arange(self._wcs.array_shape[0])
        else:
            step = np.array([0, self._wcs.array_shape[1] - 1])
        # ndcube's rebinned WCS needs pixel arrays of the same shape.
        pixels = np.broadcast_arrays(*([0] * (self._wcs.pixel_n_dim - 2)), step, raster)
        seconds = self._wcs.pixel_to_world_values(*pixels)[-1]
        return seconds, (self._epoch + seconds * u.s - self._epoch).sec

    @override
    def world_to_pixel_values(self, *world_arrays):
        raster, step = self._slices_array[:2]
        if isinstance(raster, slice) != isinstance(step, slice):
            time = np.asanyarray(world_arrays[-1])
            seconds, returned = self._midpoints
            valid = np.isin(time, returned)
            if isinstance(step, slice):
                valid |= (seconds.min() <= time) & (time <= seconds.max())
            else:
                valid |= np.isin(time, seconds)
            # An undefined time leaves the independent wavelength inverse intact.
            world_arrays = (*world_arrays[:-1], np.where(valid, time, np.nan))
        return super().world_to_pixel_values(*world_arrays)


class SpectrogramCube(SpecCube):
    """
    Class representing spectrogram data described by a single WCS.

    A spectral window holds all scans of an observation, including sit-and-stare data.

    Parameters
    ----------
    data: `numpy.ndarray`
        The array holding the actual data in this object.
    wcs: `astropy.wcs.wcsapi.BaseHighLevelWCS`
        The WCS object containing the axes' information
    uncertainty : any type, optional
        Uncertainty in the dataset. Should have an attribute uncertainty_type
        that defines what kind of uncertainty is stored, for example "std"
        for standard deviation or "var" for variance. A metaclass defining
        such an interface is NDUncertainty - but isn't mandatory. If the uncertainty
        has no such attribute the uncertainty is stored as UnknownUncertainty.
        Defaults to None.
    unit : `astropy.units.Unit` or `str`, optional
        Unit for the dataset. Strings that can be converted to a Unit are allowed.
        Defaults to None, which takes the unit of ``data`` if it is a `~astropy.units.Quantity`.
    meta : `dict` object, optional
        Additional meta information about the dataset, such as the
        `~irispy.meta.SGMeta` of the observation the data comes from.
        Defaults to None.
    mask : any type, optional
        Mask for the dataset. Masks should follow the numpy convention
        that valid data points are marked by False and invalid ones with True.
        Defaults to None.
    copy : `bool`, optional
        Indicates whether to save the arguments as copy. True copies every attribute
        before saving it while False tries to save every parameter as reference.
        Note however that it is not always possible to save the input as reference.
        Default is False.

    Examples
    --------
    The array axes are raster, step, slit row and wavelength.
    Index the first axis to select a complete scan.

    >>> from irispy.data.test import get_test_filepath
    >>> from irispy.io import read_files
    >>> filename = get_test_filepath(
    ...     "sns/iris_l2_20210905_001833_3620258102_raster_t000_r00000_test.fits"
    ... )
    >>> cube = read_files(filename, spectral_windows="Si IV 1403")["Si IV 1403"][0]
    >>> cube.shape, cube.unit, cube.wavelength_axis
    ((187, 40, 29), Unit("DN_IRIS_FUV"), 2)
    >>> cube.meta.spectral_window, cube.meta.rest_wavelength
    ('Si IV 1403', <Quantity 140.277 nm>)
    >>> cube.spectral_dispersion.to("pm")
    <Quantity 25.44 pm>
    >>> cube[:, 10:20, 5:10].shape
    (187, 10, 5)
    """

    plotter = PlotterDescriptor(default_type=IRISPlotter)

    def __init__(self, data, wcs, uncertainty=None, unit=None, meta=None, *, mask=None, copy=False, **kwargs) -> None:
        super().__init__(data, wcs, unit=unit, uncertainty=uncertainty, mask=mask, meta=meta, copy=copy, **kwargs)

    def __repr__(self) -> str:
        return f"{object.__repr__(self)}\n{self!s}"

    def __str__(self) -> str:
        try:
            times = self.time
        except ValueError:  # A derived spectrum can have no time coordinate.
            instance_start = instance_end = None
        else:
            instance_start, instance_end = times.min().isot, times.max().isot
        return textwrap.dedent(
            f"""
            SpectrogramCube
            ---------------
            Obs ID:             {self.meta.get("OBSID")}
            Obs Description:    {self.meta.get("OBS_DESC")}
            Obs Date:           {instance_start} -- {instance_end}
            Data shape:         {self.shape}
            Axis Types:         {_wcs_array_axis_physical_types(self)}
            Roll:               {self.meta.get("SAT_ROT")}
            """,
        )

    @property
    def time(self):
        """
        Exposure midpoints as an `~astropy.time.Time`, one per raster and step.
        """
        if "Time (UTC)" in self.global_coords:
            return self.global_coords["Time (UTC)"]
        # sunraster evaluates ndcube's gWCS of the extra coordinates for the times, about 1 ms a cube, and the
        # table of the "time" coordinate holds them; ndcube 2.4 has no public route to the table
        for _, coordinate in self.extra_coords._lookup_tables:
            if coordinate.names == ["time"]:
                return coordinate.table.copy()  # a copy, as a change to it must not move the coordinate
        # Indexing one exposure moves the coordinate to the dropped tables, where sunraster does not look
        for coordinate in self.extra_coords._dropped_tables:
            if coordinate.names == ["time"]:
                return coordinate.table.copy()
        return super().time

    @property
    def _raster_binning(self):
        return self.meta.get("raster binning") if isinstance(self.meta, SGMeta) else None

    @override
    def _slice_wcs(self, item):
        if self.wcs is None:
            return None
        low = self.wcs.low_level_wcs
        if not isinstance(low, _RasterSlice) and tuple(low.pixel_axis_names[-2:]) != ("step", "raster"):
            return super()._slice_wcs(item)
        try:
            return HighLevelWCSWrapper(_RasterSlice(self, item))
        except (IndexError, TypeError, ValueError) as err:
            self._handle_wcs_slicing_error(err, item)

    def _is_raster_box(self, points, wcs, ncoords):
        """
        Whether ``points`` are one or two corners that `_raster_crop` takes: of a raster
        with its own WCS, giving the last world coordinate, or the sky without the time.
        """
        if not self._raster_binning or (wcs is not None and wcs is not self.wcs) or self.wcs.world_n_dim < 2:
            return False
        if len(points) not in (1, 2) or not all(isinstance(p, (tuple, list)) and len(p) == ncoords for p in points):
            return False
        if all(p[-1] is not None for p in points):
            return True
        timed = "time" in self.wcs.world_axis_physical_types
        return timed and all(p[-1] is None and p[-2] is not None for p in points)

    @override
    def _get_crop_item(self, *points, wcs=None, keepdims=False):
        if not self._is_raster_box(points, wcs, self.wcs.world_n_dim - 1):
            return super()._get_crop_item(*points, wcs=wcs, keepdims=keepdims)
        # Astropy converts a complete coordinate. Restore the unconstrained axes afterwards.
        reference = self.wcs.pixel_to_world(*([0] * self.data.ndim))
        if self.wcs.world_n_dim == 2:
            reference = [reference]
        values = []
        for point in points:
            full = [ref if v is None else v for v, ref in zip(point, reference, strict=True)]
            converted = high_level_objects_to_values(*full, low_level_wcs=self.wcs.low_level_wcs)
            if "time" in self.wcs.world_axis_physical_types:
                if point[-1] is None:
                    converted[-1] = None
                if point[-2] is None:
                    converted[-3:-1] = [None, None]
            if "em.wl" in self.wcs.world_axis_physical_types and point[0] is None:
                converted[0] = None
            values.append(converted)
        return self._raster_crop(values, keepdims)

    @override
    def _get_crop_by_values_item(self, *points, units=None, wcs=None, keepdims=False):
        if not self._is_raster_box(points, wcs, self.wcs.world_n_dim):
            return super()._get_crop_by_values_item(*points, units=units, wcs=wcs, keepdims=keepdims)
        units = (None,) * self.wcs.world_n_dim if units is None else units
        values = [
            [
                None if v is None else u.Quantity(v, unit).to_value(target)
                for v, unit, target in zip(point, units, self.wcs.world_axis_units, strict=True)
            ]
            for point in points
        ]
        return self._raster_crop(values, keepdims)

    def _exposure_overlap(self, start, stop, *, sky):
        """
        Select open shutters overlapping the interval in WCS seconds.
        """
        if sky and any(factor != 1 for axis, factor in self._raster_binning.items() if axis != "wavelength"):
            msg = "Crop or mask the sky region before rebinning slit rows or exposures."
            raise ValueError(msg)
        if start is None and stop is None:
            return np.ones(self.exposure_time.shape, dtype=bool)
        lower, upper = sorted((start, stop))
        epoch = _raster_epoch(self)
        middle, half = self.time, self.exposure_time / 2
        # Match the TimeDelta.sec conversion used by gWCS, including at shutter edges.
        opened = (middle - half - epoch).sec
        closed = (middle + half - epoch).sec
        return (half > 0 * u.s) & (closed >= lower) & (opened <= upper)

    def _raster_crop(self, points, keepdims):
        """
        The item of the exposures open in the time interval whose slit crosses the sky
        box, of the slit rows in the box, and of the wavelengths between the two
        corners.
        """
        low = self.wcs.low_level_wcs
        names = low.pixel_axis_names
        if "time" not in low.world_axis_physical_types:
            points = [[*point, None] for point in points]
        lower, upper = points[0], points[-1]
        sky = any(x is not None for point in (lower, upper) for x in point[-3:-1])
        timed = lower[-1] is not None
        selected = self._exposure_overlap(lower[-1], upper[-1], sky=sky)
        if not selected.any():
            msg = "No exposure overlaps the requested time interval."
            raise ValueError(msg)

        # The lower and the upper bound of each pixel axis: None leaves the axis whole
        bounds = {name: [None, None] for name in names}
        rows, steps = [np.nan, np.nan], [np.nan, np.nan]
        for i, point in enumerate((lower, upper)):
            spectral = len(point) == 4 and point[0] is not None
            if spectral or (sky and timed):
                values = low.world_to_pixel_values(*(0 if v is None else v for v in point[: low.world_n_dim]))
                pixel = dict(zip(names, values if low.pixel_n_dim > 1 else [values], strict=True))
                if spectral:
                    bounds["wavelength"][i] = pixel["wavelength"]
                if sky and timed:
                    rows[i], steps[i] = pixel.get("slit row", np.nan), pixel.get("step", np.nan)

        if sky:
            covered = self._slit_coverage(lower[-3:-1], upper[-3:-1], selected)
            if not timed:
                selected = covered.any(axis=1).reshape(selected.shape)
            if "slit row" in names:
                # A box edge on a row boundary touches both pixels, even with two finite inverses.
                inside = np.flatnonzero(covered.any(axis=0))
                bounds["slit row"] = [np.fmin.reduce([inside[0], *rows]), np.fmax.reduce([inside[-1], *rows])]

        # A rectangular slice spanning a scan boundary can include both ends of the step axis.
        exposure_axes = [name for name in ("raster", "step") if name in names]
        for name, indices in zip(exposure_axes, np.nonzero(np.atleast_1d(selected)), strict=False):
            bounds[name] = [indices.min(), indices.max()]
        if "step" in names:
            # Keep ndcube's larger spatial cutout, as for the rows. A corner off the slit has neither.
            bounds["step"] = [np.fmin.reduce([bounds["step"][0], *steps]), np.fmax.reduce([bounds["step"][1], *steps])]

        # Let ndcube round and clip the already transformed pixel coordinates.
        pixels = [[bounds[name][i] for name in names] for i in (0, 1)]
        identity = WCS(naxis=self.data.ndim)
        identity.wcs.crpix = [1] * self.data.ndim
        return get_crop_item_from_points(
            pixels, identity, crop_by_values=True, keepdims=keepdims, original_shape=self.shape
        )

    def _slit_coverage(self, lower, upper, steps):
        (x0, y0), (x1, y1) = lower, upper
        if any(v is None for v in (x0, y0, x1, y1)):
            msg = "Give both sky coordinates at each corner or leave the sky unconstrained."
            raise ValueError(msg)
        corners = SkyCoord([x0, x1, x1, x0], [y0, y0, y1, y1], unit=u.arcsec, frame=_celestial_frame_from_cube(self))
        rows = np.atleast_1d(self.meta["slit row"])
        header = {"NAXIS2": len(rows), "CRPIX2": self.meta["slit reference pixel"] - rows[0]}
        geometry = self.meta["slit geometry"][steps]
        covered = _slit_coverage(
            header, (geometry[key] for key in geometry.dtype.names), self.exposure_time[steps], corners
        )
        if not covered.any():
            msg = "No exposure covers the requested sky region in this time interval."
            raise ValueError(msg)
        return covered

    @property
    def exposure_time(self):
        """
        The duration of each exposure, or a single duration for one exposure.
        """
        if self._raster_binning and (self._raster_binning["step"] > 1 or self._raster_binning.get("raster", 1) > 1):
            msg = "Calibrate spectra before binning exposures. A bin has no single exposure duration."
            raise ValueError(msg)
        return super().exposure_time

    @property
    def _fits_wcs(self):
        """
        Underlying FITS WCS object, unwrapped if necessary.
        """
        return unwrap_wcs_to_fitswcs(self.wcs)[0].wcs

    @property
    def spectral_dispersion(self):
        """
        Spectral dispersion per pixel along the wavelength axis.
        """
        if self._raster_binning:
            return self.meta["spectral dispersion"] * self._raster_binning["wavelength"]
        wcs = self._fits_wcs
        mask = np.array([ctype == "WAVE" for ctype in wcs.ctype])
        if not mask.any():
            msg = "Cannot determine spectral axis (no WAVE ctype in WCS) for spectral_dispersion"
            raise ValueError(msg)
        idx = np.argmax(mask)
        return wcs.cdelt[idx] * u.Unit(wcs.cunit[idx])

    @property
    def solid_angle(self):
        """
        Solid angle per spatial pixel (slit width x spatial pixel scale).
        """
        if self._raster_binning:
            return self.meta["slit pixel scale"] * self._raster_binning["slit row"] * SLIT_WIDTH
        wcs = self._fits_wcs
        mask = np.array(["HPLT" in ctype for ctype in wcs.ctype])
        if not mask.any():
            msg = "Cannot determine latitude axis (no HPLT ctype in WCS) for solid_angle computation"
            raise ValueError(msg)
        lat_idx = np.argmax(mask)
        return wcs.cdelt[lat_idx] * u.Unit(wcs.cunit[lat_idx]) * SLIT_WIDTH

    @override
    @wraps(SpecCube.rebin)
    def rebin(self, bin_shape, operation=np.mean, operation_ignores_mask=False, *args, **kwargs):
        binned = super().rebin(bin_shape, operation, operation_ignores_mask, *args, **kwargs)
        native = _root_wcs(self)
        if (
            binned is self
            or not isinstance(self.meta, SGMeta)
            or native.pixel_n_dim not in (3, 4)
            or "em.wl" not in native.world_axis_physical_types
        ):
            return binned

        if factors := binned._raster_binning:
            # Accumulate by name so an integer slice between rebins cannot shift or lose a factor.
            names = self.wcs.low_level_wcs.pixel_axis_names[::-1]
            for name, factor in zip(names, np.array(self.shape) // binned.shape, strict=True):
                factors[name] *= factor
        if not u.photon.is_equivalent(binned.unit):
            return binned
        if factors:
            wavelength, slit = factors["wavelength"] != 1, factors["slit row"] != 1
            exposure = factors["step"] != 1 or factors.get("raster", 1) != 1
        else:
            # FITS pixel scales retain earlier binning even after slicing away an axis.
            wavelength, slit, exposure = binned._fits_wcs.cdelt != native.wcs.cdelt
        if slit:
            key = "calibration solid angle"
            area = self.meta.get(key, self.solid_angle)
            if wavelength or exposure or operation not in (np.mean, np.sum):
                area = None
            elif area is not None and (operation is np.sum or not area.isscalar):
                # Combine solid angles like the DN. A mean of equal areas needs only one scalar.
                mask = np.ma.nomask if operation_ignores_mask or self.mask is None else self.mask
                pixels = np.ma.array(np.broadcast_to(area.value, self.shape), mask=mask)
                groups = pixels.reshape(*binned.shape[:-1], -1, binned.shape[-1])
                area = operation(groups, axis=-2).filled(np.nan) << area.unit
            axes = None if area is None or area.isscalar else tuple(range(area.ndim))
            binned.meta.add(key, area, axes=axes, overwrite=True)
        return binned

    @property
    def wavelength_axis(self):
        """
        Index of the spectral (wavelength) axis.
        """
        try:
            return next(
                axis
                for axis, physical_types in enumerate(_wcs_array_axis_physical_types(self))
                if physical_types and "em.wl" in physical_types
            )
        except StopIteration:
            msg = "Could not identify a spectral wavelength axis on the cube"
            raise ValueError(msg) from None


def _wavelength_indices(wavelengths, wavelength_range, *, allow_empty=False):
    """
    Indices of the ``wavelengths`` between two wavelengths, in either order, inclusive.

    The bounds are widened by 1e-6 Å, so that a wavelength typed from the grid is kept
    despite the rounding of the WCS unit conversion. With ``allow_empty=True``, a range
    without samples returns an empty array.
    """
    wavelength_range = u.Quantity(wavelength_range)
    if wavelength_range.shape != (2,):
        msg = f"Expected two wavelengths, got {wavelength_range}"
        raise ValueError(msg)
    low, high = np.sort(wavelength_range) + [-1e-6, 1e-6] * u.AA
    indices = np.flatnonzero((wavelengths >= low) & (wavelengths <= high))
    if not indices.size and not allow_empty:
        msg = f"No wavelengths between {wavelength_range[0]} and {wavelength_range[1]}"
        raise ValueError(msg)
    return indices


class MosaicCube(SpectrogramCube):
    """
    An IRIS full-disk mosaic of one spectral window, read by `irispy.io.read_mosaic`.

    The array axes are solar X, solar Y and wavelength, as in a Level 2 raster.
    `to_map`, `~irispy.utils.moments.calculate_moments`, `~irispy.utils.moments.average_window`,
    `~irispy.utils.red_blue.calculate_red_blue_asymmetry`, `~irispy.utils.rgb.calculate_rgb`,
    `~irispy.utils.rgb.plot_rgb`, `~irispy.utils.mg_features.calculate_mg_features` and
    `~irispy.utils.spectrograph.subtract_background` take a mosaic. The burst finders and
    `~irispy.utils.spectrograph.radiometric_calibration` do not: they need the exposure time
    of each raster step, which a mosaic does not have.
    """

    def __str__(self) -> str:
        return textwrap.dedent(
            f"""
            MosaicCube
            ----------
            Obs ID:          {self.meta.get("OBSID")}
            Rest wavelength: {self.meta.get("LAMREF")} Angstrom
            Obs Date:        {self.meta.get("DATE_OBS")} -- {self.meta.get("DATE_END")}
            Data shape:      {self.shape}
            Axis Types:      {self.array_axis_physical_types}
            """,
        )

    @u.quantity_input
    def to_map(self, wavelength: u.AA):
        """
        Return a `sunpy.map.Map` at one wavelength or averaged over a range.

        As in `~irispy.utils.moments.average_window`, masked values are left out of the mean
        and positions with a saturated sample (see :ref:`irispy-tutorial-saturated-data`) are NaN.
        The color map is that of the nearest
        slit-jaw passband.

        Parameters
        ----------
        wavelength : `astropy.units.Quantity`
            One wavelength, for the nearest mosaic wavelength, or two, for the mean
            between them (inclusive).

        Returns
        -------
        `sunpy.map.GenericMap`
            In the cube's unit, with DN for the IRIS data numbers, and masked where it is NaN.

        Raises
        ------
        ValueError
            If one wavelength is more than half a wavelength step outside the mosaic,
            or two have no mosaic wavelength between them.
        """
        from irispy.utils.moments import average_window  # NOQA: PLC0415

        wavelengths = u.Quantity(self.axis_world_coords(self.wavelength_axis)[0], u.AA)
        if wavelength.isscalar:
            distance = np.abs(wavelengths - wavelength)
            if distance.min() > np.abs(self.spectral_dispersion) / 2:
                msg = (
                    f"{wavelength} is more than half a wavelength step outside the mosaic wavelengths, "
                    f"{wavelengths[0]:.3f} to {wavelengths[-1]:.3f}"
                )
                raise ValueError(msg)
            nearest = wavelengths[np.argmin(distance)]
            wavelength = u.Quantity([nearest, nearest])
        mean_wavelength = wavelengths[_wavelength_indices(wavelengths, wavelength)].mean()
        window = average_window(self, wavelength)
        header = unwrap_wcs_to_fitswcs(self.wcs)[0].celestial.swapaxes(0, 1).to_header()
        header.update(
            {
                "TELESCOP": "IRIS",
                "OBSRVTRY": "IRIS",
                "INSTRUME": "SPEC",  # the Level 2 spectrograph value
                "EXPTIME": self.meta.get("EXPTIME"),
                "DATE-END": self.meta.get("DATE_END"),
                "WAVELNTH": mean_wavelength.to_value(u.AA),
                "WAVEUNIT": "Angstrom",
            }
        )
        # A map is (solar Y, solar X)
        sunpy_map = _make_map(window.data.T, header, window.unit, window.mask.T)
        passband = min((1330, 1400, 2796, 2832), key=lambda band: abs(band - mean_wavelength.to_value(u.AA)))
        sunpy_map.plot_settings["cmap"] = f"irissji{passband}"
        return sunpy_map


class SpectrogramCubeSequence(SpecSeq):
    """
    Class representing spectrogram data described by a collection of separate WCSes.

    So each individual `SpectrogramCube` within represents a single complete raster scan.
    The sequence contains multiple such cubes till the end of the observation.

    Parameters
    ----------
    data_list: `list`
        List of `SpectrogramCube` objects from the same spectral window and OBS ID.
    meta: `dict` or header object, optional
        Metadata associated with the sequence.
    common_axis: `int`, optional
        The axis of the NDCubes corresponding to time.
    """

    plotter = PlotterDescriptor(default_type=IRISSequencePlotter)

    def __init__(self, data_list, meta=None, common_axis=0, **kwargs) -> None:
        # Check that all spectrograms are from same spectral window and OBS ID.
        # NDCubeSequence slices into an empty sequence first.
        if data_list and len(np.unique([cube.meta["OBSID"] for cube in data_list])) != 1:
            msg = "Constituent SpectrogramCube objects must have same value of 'OBSID' in its meta."
            raise ValueError(msg)
        super().__init__(data_list, meta=meta, common_axis=common_axis, **kwargs)


class RasterCollection(NDCollection):
    """
    Subclass of NDCollection for holding a collection of `.SpectrogramCube` or
    `.SpectrogramCubeSequence` with keys being the spectral windows.
    """

    def __str__(self) -> str:
        return textwrap.dedent(
            f"""
            Raster Collection
            -----------------
            Spectral Windows (cube keys): {tuple(self.keys())}
            Number of Cubes: {len(self)}
            Aligned dimensions: {self.aligned_dimensions}
            Aligned physical types: {self.aligned_axis_physical_types}
            """,
        )
