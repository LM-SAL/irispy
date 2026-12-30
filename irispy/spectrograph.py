import textwrap
from copy import deepcopy
from typing import override
from functools import cached_property

import numpy as np

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from astropy.wcs.wcsapi import HighLevelWCSWrapper, SlicedLowLevelWCS

from ndcube import ExtraCoords, NDCollection
from ndcube.utils.cube import get_crop_item_from_points, sanitize_crop_inputs
from ndcube.visualization import PlotterDescriptor
from ndcube.wcs.tools import unwrap_wcs_to_fitswcs
from sunraster import SpectrogramCube as SpecCube

from irispy._gwcs import _PIXEL_TOLERANCE, _TIME_TOLERANCE, _slit_coverage
from irispy._wcs import _celestial_frame_from_cube, _raster_epoch, _rebin, _root_wcs, _wcs_array_axis_physical_types
from irispy.meta import SGMeta
from irispy.utils.constants import SLIT_WIDTH
from irispy.visualization import IRISPlotter, _make_map

__all__ = ["MosaicCube", "RasterCollection", "SpectrogramCube"]


class _RasterSlice(SlicedLowLevelWCS):
    """
    Reject times outside the selected scan or step during coordinate inversion.
    """

    def __init__(self, cube, item):
        super().__init__(cube.wcs.low_level_wcs, item)
        self._spectral_reduction = getattr(cube.wcs.low_level_wcs, "_spectral_reduction", False)

    @property
    @override
    def dropped_world_dimensions(self):
        dimensions = super().dropped_world_dimensions
        types = dimensions.get("world_axis_physical_types", ())
        if not self._spectral_reduction or "em.wl" not in types:
            return dimensions
        # A spectral map has no single wavelength. Preserve fixed times and sky positions.
        if len(types) == 1:
            return {}
        dimensions = deepcopy(dimensions)
        index = types.index("em.wl")
        name = dimensions["world_axis_object_components"][index][0]
        del dimensions["world_axis_object_classes"][name]
        for values in dimensions.values():
            if isinstance(values, list):
                del values[index]
        return dimensions

    @cached_property
    def _all_exposures(self):
        # Keep the scan and step pixels to check that a time belongs to the selected one.
        kept = (index if isinstance(index, slice) else slice(None) for index in self._slices_array[:2])
        return SlicedLowLevelWCS(self._wcs, (*kept, *self._slices_array[2:]))

    @override
    def world_to_pixel_values(self, *world_arrays):
        raster, step = self._slices_array[:2]
        # After slicing then rebinning, the inner slice already checks the fixed exposure.
        nested = tuple(self._wcs.pixel_axis_names[-2:]) != ("step", "raster")
        if nested or isinstance(raster, slice) == isinstance(step, slice):
            return super().world_to_pixel_values(*world_arrays)
        *pixels, at_step, at_raster = self._all_exposures.world_to_pixel_values(*world_arrays)
        if isinstance(step, slice):
            pixels.append(at_step)
            selected = at_raster == raster
        else:
            pixels.append(at_raster)
            selected = np.abs(at_step - step) <= _PIXEL_TOLERANCE
        for i, name in enumerate(self.pixel_axis_names):
            if name != "wavelength":
                pixels[i] = np.where(selected, pixels[i], np.nan)
        return pixels[0] if self.pixel_n_dim == 1 else tuple(pixels)


class SpectrogramCube(SpecCube):
    """
    A spectral window with one WCS for all scans, including sit-and-stare data.

    Pass all arguments after ``data`` and ``wcs`` by keyword.

    Parameters
    ----------
    data : array-like
        Spectral data.
    wcs : `astropy.wcs.wcsapi.BaseHighLevelWCS`
        World coordinate system of the data.
    uncertainty : any type, optional
        Uncertainty per pixel. Use `~astropy.nddata.StdDevUncertainty` for
        standard deviations. Astropy wraps inputs without ``uncertainty_type``
        in `~astropy.nddata.UnknownUncertainty`.
    unit : `astropy.units.Unit` or `str`, optional
        Data unit. Defaults to the unit of ``data`` if it is a `~astropy.units.Quantity`.
    meta : `dict`, optional
        Metadata for this window, such as `~irispy.meta.SGMeta` for a raster.
    mask : any type, optional
        ``True`` marks invalid pixels. A mask can cover just the trailing axes,
        such as wavelength. Slicing a raster with a shared NumPy mask gives a
        read-only view. Use ``cut.mask = cut.mask.copy()`` before editing it.
    copy : `bool`, optional
        If ``True``, copy the inputs. The default (``False``) reuses them where possible.

    Examples
    --------
    The array axes are raster, step, slit row and wavelength.
    Index the first axis to select a complete scan.

    >>> from irispy.data.test import get_test_filepath
    >>> from irispy.io import read_raster
    >>> filename = get_test_filepath(
    ...     "sns/iris_l2_20210905_001833_3620258102_raster_t000_r00000_test.fits"
    ... )
    >>> cube = read_raster(filename, spectral_windows="Si IV 1403")["Si IV 1403"][0]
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

    def __init__(self, data, wcs, *, uncertainty=None, unit=None, meta=None, mask=None, copy=False, **kwargs) -> None:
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
        Exposure midpoints as an `~astropy.time.Time`, one per scan and step.

        The raster WCS takes precedence over a time table in ``extra_coords``.
        """
        if "time" not in self.wcs.world_axis_physical_types:
            for name in ("Time (UTC)", "time"):
                if name in self.global_coords:
                    return self.global_coords[name]
        return super().time

    @property
    def _has_raster_wcs(self):
        return tuple(_root_wcs(self).pixel_axis_names[-2:]) == ("step", "raster")

    @override
    def _slice_mask(self, item):
        # Astropy indexes the mask with all data axes, even when scans share a mask.
        if self.mask is not None and np.shape(self.mask) != self.shape and self._has_raster_wcs:
            return np.broadcast_to(self.mask, self.shape)[item]
        return super()._slice_mask(item)

    @property
    def _raster_binning(self):
        return self.meta.get("raster binning") if isinstance(self.meta, SGMeta) else None

    @override
    def _slice_wcs(self, item):
        if self.wcs is None:
            return None
        if not self._has_raster_wcs:
            return super()._slice_wcs(item)
        try:
            # A plain Astropy slice would flatten nested slices and bypass the time check.
            return HighLevelWCSWrapper(_RasterSlice(self, item))
        except (IndexError, TypeError, ValueError) as err:
            self._handle_wcs_slicing_error(err, item)

    def _has_raster_corners(self, points, wcs, ncoords):
        if not self._has_raster_wcs or isinstance(wcs, ExtraCoords):
            return False
        if wcs is not None and wcs is not self.wcs:
            # ndcube would round to the nearest step, whether or not its shutter was open
            msg = "A raster can only be cropped by its own coordinates. Leave out wcs."
            raise ValueError(msg)
        return points and self.wcs.world_n_dim > 1 and all(len(p) == ncoords for p in points)

    @override
    def _get_crop_item(self, *points, wcs=None, keepdims=False):
        # As ndcube does, accept a bare coordinate for a spectrum and arrays of one coordinate
        corners = sanitize_crop_inputs(points, wcs)[1]
        item = None
        if self._has_raster_corners(corners, wcs, self.wcs.world_n_dim - 1):
            axes = self.wcs.world_axis_physical_types
            sky = axes.index("custom:pos.helioprojective.lon")
            for corner in corners:
                if sky == 1 and corner[0] is not None:
                    corner[0] = corner[0].to_value(u.nm)
                if "time" in axes and corner[-1] is not None:
                    corner[-1] = (corner[-1] - _raster_epoch(self)).sec
                if corner[sky] is None:
                    corner[sky : sky + 1] = None, None
                else:
                    position = corner[sky].transform_to(_celestial_frame_from_cube(self))
                    corner[sky : sky + 1] = position.Tx.arcsec, position.Ty.arcsec
            item = self._raster_crop(corners, keepdims)
        return super()._get_crop_item(*points, wcs=wcs, keepdims=keepdims) if item is None else item

    @override
    def _get_crop_by_values_item(self, *points, units=None, wcs=None, keepdims=False):
        targets = self.wcs.world_axis_units
        item = None
        if self._has_raster_corners(points, wcs, len(targets)) and (units is None or len(units) == len(targets)):
            units = [None] * len(targets) if units is None else units
            # Quantity drops the mask of a missing table entry, and squeeze the unit of a table column
            corners = [
                [
                    None
                    if value is None
                    else np.squeeze(u.Quantity(np.ma.filled(value, np.nan), unit).to_value(target))
                    for value, unit, target in zip(point, units, targets, strict=True)
                ]
                for point in points
            ]
            item = self._raster_crop(corners, keepdims)
        if item is None:
            return super()._get_crop_by_values_item(*points, units=units, wcs=wcs, keepdims=keepdims)
        return item

    def _exposure_overlap(self, start, stop, *, sky):
        """
        Select exposures whose shutter intervals overlap the requested time range.
        """
        if sky and self._raster_binning["slit row"] > 1:
            msg = "Crop or mask the sky region before rebinning slit rows."
            raise ValueError(msg)
        if start is None and stop is None:
            return np.ones(self.exposure_time.shape, dtype=bool)
        lower, upper = sorted((start, stop))
        middle = (self.time - _raster_epoch(self)).sec
        half = (self.exposure_time / 2 + _TIME_TOLERANCE).to_value(u.s)
        return (self.exposure_time > 0 * u.s) & (middle - half <= upper) & (middle + half >= lower)

    def _raster_crop(self, points, keepdims):
        """
        Return a rectangular slice spanning the selected pixels, or None if the corners
        only limit the wavelength, which ndcube handles.

        Time selects exposures by shutter overlap. Without a time limit, the sky box
        selects the exposures. Use ``mask_raster_region`` to exclude pixels outside the
        box that the rectangular slice retains.
        """
        wcs = self.wcs.low_level_wcs
        names, axes = wcs.pixel_axis_names, wcs.world_axis_physical_types
        limits = [(v, axis) for point in points for v, axis in zip(point, axes, strict=True) if v is not None]
        if any(getattr(v, "mask", False) or np.isnan(v) or (np.isinf(v) and axis != "time") for v, axis in limits):
            msg = "Crop coordinates cannot be NaN or masked, and only a time can be infinite. Use None to omit one."
            raise ValueError(msg)
        corners = np.array(points, dtype=float)  # NaN marks an omitted coordinate.
        sky = slice(first := axes.index("custom:pos.helioprojective.lon"), first + 2)
        given = ~np.isnan(corners)
        if first and (full := given.all(axis=1)).any():
            # As in ndcube, a corner can give only a wavelength limit for the spectrum at a complete point.
            corners[~given[:, first:].any(axis=1), first:] = corners[full, first:][0]
            given = ~np.isnan(corners)
        if (given != given[0]).any() or given[0, sky].sum() == 1:
            msg = "Give the wavelength, the complete sky position and the time at every corner or at none."
            raise ValueError(msg)
        if not given[0, first:].any():
            return None
        if not self._raster_binning:
            # ndcube would crop between the corner pixels and miss other exposures of the region
            msg = "A sky or time crop needs the metadata of the raster. Pass meta=cube.meta when you build the cube."
            raise ValueError(msg)
        lower, upper = corners.min(axis=0), corners.max(axis=0)
        spatial, timed = given[0, first], "time" in axes and given[0, -1]
        selected = self._exposure_overlap(*((lower[-1], upper[-1]) if timed else (None, None)), sky=spatial)
        if not selected.any():
            msg = "No exposure overlaps the requested time interval."
            raise ValueError(msg)

        # An open time limit selects exposures but has no inverse pixel.
        world = np.where(np.isinf(corners), np.nan, corners)
        pixels = dict(zip(names, np.reshape(wcs.world_to_pixel_values(*world.T), (len(names), -1)), strict=True))
        # Keep bounds by axis name because an integer slice can remove any axis.
        bounds = {}
        if first == 1 and given[0, 0]:
            bounds["wavelength"] = pixels["wavelength"]
        if spatial:
            covered = self._slit_coverage(lower[sky], upper[sky], selected)
            if not timed:
                selected = covered.any(axis=1).reshape(selected.shape)
            # A box edge on a row boundary touches both pixels, even with two finite inverses.
            rows = [*np.flatnonzero(covered.any(axis=0)), *pixels.get("slit row", [])]
            bounds["slit row"] = np.nanmin(rows), np.nanmax(rows)
        # Only shutter overlap sets the step limits. A time in a gap can round to a closed exposure.
        exposure_axes = [name for name in ("raster", "step") if name in names]
        bounds |= zip(exposure_axes, np.nonzero(np.atleast_1d(selected)), strict=False)

        # Let ndcube round and clip the already transformed pixel coordinates.
        ends = [[end(bounds[name]) if name in bounds else None for name in names] for end in (min, max)]
        identity = WCS(naxis=self.data.ndim)
        identity.wcs.crpix = [1] * self.data.ndim
        return get_crop_item_from_points(
            ends, identity, crop_by_values=True, keepdims=keepdims, original_shape=self.shape
        )

    def _slit_coverage(self, lower, upper, steps):
        (x0, y0), (x1, y1) = lower, upper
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
    def spectral_dispersion(self):
        """
        Wavelength interval per pixel.

        Raises `ValueError` if the cube has no wavelength axis.
        """
        # From the coordinates, which every cube has, including one built by hand without metadata
        pixels = np.zeros((self.data.ndim, 2))
        pixels[-1 - self.wavelength_axis] = 0, 1
        low = self.wcs.low_level_wcs
        axis = list(low.world_axis_physical_types).index("em.wl")
        world = np.atleast_2d(low.pixel_to_world_values(*pixels))
        return (np.diff(world[axis])[0] * u.Unit(low.world_axis_units[axis])).to(u.AA)

    @property
    def solid_angle(self):
        """
        Solid angle per spatial pixel (slit width x spatial pixel scale).
        """
        if self._raster_binning:
            return self.meta["slit pixel scale"] * self._raster_binning["slit row"] * SLIT_WIDTH
        if self._has_raster_wcs:
            msg = "The solid angle needs the metadata of the raster. Pass meta=cube.meta when you build the cube."
            raise ValueError(msg)
        wcs = unwrap_wcs_to_fitswcs(self.wcs)[0].wcs
        mask = np.array(["HPLT" in ctype for ctype in wcs.ctype])
        if not mask.any():
            msg = "Cannot determine latitude axis (no HPLT ctype in WCS) for solid_angle computation"
            raise ValueError(msg)
        lat_idx = np.argmax(mask)
        return wcs.cdelt[lat_idx] * u.Unit(wcs.cunit[lat_idx]) * SLIT_WIDTH

    @override
    def rebin(self, bin_shape, *, propagate_uncertainties=False):
        """
        Average neighboring slit rows or spectral pixels within each exposure.

        Give one bin size per array axis. Use 1 for scans and steps, and -1 to combine
        an entire allowed axis. Mosaics allow only wavelength bins. Calibrate before
        averaging wavelengths if you need radiance. Set ``propagate_uncertainties=True``
        to propagate independent errors given as `~astropy.nddata.StdDevUncertainty`. If
        any pixel is masked, the bin is masked and its value and uncertainty are NaN.
        """
        binned = _rebin(self, bin_shape, propagate_uncertainties)
        if binned is not self and (factors := binned._raster_binning):
            # Slicing a binned cube can remove an axis, so accumulate factors by name.
            names = self.wcs.low_level_wcs.pixel_axis_names[::-1]
            for name, factor in zip(names, np.array(self.shape) // binned.shape, strict=True):
                factors[name] *= factor
        return binned

    @property
    @override
    def spectral_axis(self):
        """
        Wavelengths of the spectrum or Doppler velocities of an interpolated profile.
        """
        # SunRaster looks for wavelength, frequency or energy, but not Doppler velocity.
        if "spect.dopplerVeloc" in self.wcs.world_axis_physical_types:
            return self.axis_world_coords(-1)[0]
        return super().spectral_axis

    @property
    def wavelength_axis(self):
        """
        Index of the wavelength axis.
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
    that holds no wavelength returns an empty array.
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
        and positions with a saturated pixel (see :ref:`irispy-tutorial-saturated-data`) are NaN.
        The color map is that of the nearest slit-jaw passband.
        Use a slice to map one column (``mosaic[1:2]``) or row (``mosaic[:, 5:6]``).

        Parameters
        ----------
        wavelength : `astropy.units.Quantity`
            One wavelength, for the nearest mosaic wavelength, or two, for the mean
            between them (inclusive).

        Returns
        -------
        `sunpy.map.GenericMap`
            In the cube's unit, with DN for the IRIS DN units, and masked where it is NaN.

        Raises
        ------
        ValueError
            If slicing removed an axis, one wavelength is more than half a wavelength
            step outside the mosaic, or the range contains no mosaic wavelengths.
        """
        from irispy.utils.moments import average_window  # NOQA: PLC0415

        if self.data.ndim != 3:
            msg = (
                "to_map requires both spatial axes and the wavelength axis. "
                "Use a slice such as mosaic[1:2] instead of mosaic[1] to keep the axis."
            )
            raise ValueError(msg)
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


class RasterCollection(NDCollection):
    """
    A collection of spectral windows keyed by name.

    The raster reader returns one `.SpectrogramCube` per window.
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
