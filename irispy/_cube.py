"""
Base class for the IRIS cubes.
"""

from copy import copy, deepcopy

import numpy as np

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.nddata import InverseVariance, StdDevUncertainty, VarianceUncertainty

from ndcube import ExtraCoords, GlobalCoords, NDCube

from irispy._wcs import _root_wcs, _wcs_array_axis_physical_types


class _IRISCube(NDCube):
    # These methods can be removed once ndcube provides them: https://github.com/sunpy/ndcube/issues/811

    def __init__(self, data, wcs, *, uncertainty=None, unit=None, meta=None, mask=None, copy=False, **kwargs) -> None:
        super().__init__(data, wcs, uncertainty=uncertainty, unit=unit, meta=meta, mask=mask, copy=copy, **kwargs)

    @property
    def time(self):
        """
        Midpoint time of each exposure, as an `~astropy.time.Time`.

        A full raster has one time per scan and step. A mosaic has one per position,
        from its metadata. Times in ``extra_coords`` are only used if the WCS has none.
        """
        if "time" in self.wcs.world_axis_physical_types:
            return self.axis_world_coords("time")[0]
        # ndcube moves the time to the global coordinates when one exposure is selected
        coords = self.global_coords
        if "Time (UTC)" in coords:
            return coords["Time (UTC)"]
        if "time" in self.extra_coords.keys():  # NOQA: SIM118
            return self.axis_world_coords(wcs=self.extra_coords["time"])[0]
        # Mosaics keep it in the metadata
        time = coords.get("time", self.meta.get("time"))
        if time is None:
            msg = "This cube has no time."
            raise ValueError(msg)
        return time

    @property
    def exposure_time(self):
        """
        Duration of each exposure.
        """
        exposure_time = self.meta.get("exposure time")
        if exposure_time is None:
            msg = "This cube has no exposure time."
            raise ValueError(msg)
        return exposure_time

    @property
    def celestial_frame(self):
        """
        `~sunpy.coordinates.frames.Helioprojective` frame of the sky coordinates.

        All exposures and slices of a cube share one frame, and so one ``obstime`` (see
        :ref:`irispy-known-issues-frame-time`).
        """
        for cls, _, kwargs, *_ in _root_wcs(self).world_axis_object_classes.values():
            if cls is SkyCoord:
                return kwargs["frame"]
        msg = "The WCS of this cube has no sky coordinates, so there is no celestial frame."
        raise ValueError(msg)

    @property
    def _wavelength_axis(self):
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
            msg = "This cube has no wavelength axis."
            raise ValueError(msg) from None

    def apply_exposure_time_correction(self):
        """
        Divide the data and uncertainty by the exposure time.

        A `ValueError` is raised if the unit already includes a time. Variances are
        returned as standard deviations.
        """
        # Add axes of length 1, so that the exposure times broadcast along the slit and wavelength
        exposure = self.exposure_time.to(u.s)
        exposure = exposure.reshape(exposure.shape + (1,) * (self.data.ndim - exposure.ndim))
        exposure[exposure == 0] = np.nan  # dropped frames, to avoid dividing by zero
        if u.s in self.unit.decompose().bases:
            msg = f"The unit {self.unit} already includes a time."
            raise ValueError(msg)
        cube = self
        if isinstance(self.uncertainty, VarianceUncertainty | InverseVariance):
            # ndcube scales the uncertainty in the same way as the data, which is only right for standard deviations
            cube = copy(self)
            cube.uncertainty = self.uncertainty.represent_as(StdDevUncertainty)
        return cube / exposure

    def rebin(self, bin_shape):
        bins = bin_shape.to_value(u.pix) if isinstance(bin_shape, u.Quantity) else np.asarray(bin_shape)
        if np.shape(bins) != (self.data.ndim,) or not np.array_equal(bins, np.rint(bins)):
            msg = "Give one integer bin size per array axis."
            raise ValueError(msg)
        bins = np.where(bins == -1, self.shape, bins).astype(int)
        if np.any(bins < 1) or np.any(np.mod(self.shape, bins)):
            msg = "Each bin size must divide its axis length. Use -1 for the full axis."
            raise ValueError(msg)
        if np.all(bins == 1):
            return self

        # Mosaics store observation times in metadata.
        time_axes = getattr(self.meta, "axes", {}).get("time", ())
        for axis, name in enumerate(reversed(self.wcs.low_level_wcs.pixel_axis_names)):
            if bins[axis] > 1 and (axis in time_axes or name in ("frame", "scan", "step")):
                label = f"the {name} axis" if name else f"axis {axis}"
                msg = f"Cannot combine exposures. Use a bin size of 1 on {label}."
                raise ValueError(msg)

        source = copy(self)
        # ndcube reshapes the mask with the data. Dask needs a Dask mask for boolean assignment.
        if self.mask is not None:
            mask = np.asarray(self.mask, dtype=bool, like=self.data)
            source.mask = np.broadcast_to(mask, self.shape)
        # ndcube shares the global coordinates of the input with the output and drops those of sliced axes, so copy
        # all of them to a new object.
        source._global_coords = GlobalCoords()
        # ndcube interpolates the extra coordinates, which can fail when two axes have the same length.
        # Copy them if their axes are not binned.
        mapping = self.extra_coords.mapping
        keep_coords = mapping and all(bins[::-1][axis] == 1 for axis in mapping)
        if keep_coords:
            source._extra_coords = ExtraCoords()
        # Average all pixels and mask every bin that has a masked pixel. This also works for a fully masked frame.
        binned = NDCube.rebin(source, bins, operation_ignores_mask=True, handle_mask=np.any)
        if self.uncertainty is not None:
            # ndcube's own propagation is slow for large bins, and divides variances by the bin size, not by its square
            variance = self.uncertainty.represent_as(VarianceUncertainty)
            shape = np.stack([binned.shape, bins], axis=1).ravel()
            total = np.broadcast_to(variance.array, self.shape).reshape(shape).sum(axis=tuple(range(1, len(shape), 2)))
            if binned.mask is not None:
                total = np.where(binned.mask, np.nan, total)
            mean = VarianceUncertainty(total / int(np.prod(bins)) ** 2, unit=variance.unit)
            binned.uncertainty = mean.represent_as(StdDevUncertainty)
        if keep_coords:
            binned._extra_coords = deepcopy(self.extra_coords, {id(self): binned})
        binned.global_coords._internal_coords.update(deepcopy(self.global_coords._all_coords))

        # Set masked bins to NaN, so that their values do not look like measurements.
        if binned.mask is not None:
            binned.data[binned.mask] = np.nan
        return binned
