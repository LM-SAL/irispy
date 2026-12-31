"""
Base class for the IRIS cubes.
"""

from copy import copy, deepcopy

import numpy as np

import astropy.units as u
from astropy.nddata import InverseVariance, StdDevUncertainty, VarianceUncertainty

from ndcube import ExtraCoords, GlobalCoords, NDCube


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

    def apply_exposure_time_correction(self, undo=False, force=False):  # NOQA: FBT002
        """
        Divide the data and uncertainty by the exposure time.

        Use ``undo=True`` to multiply by the exposure time instead. A `ValueError` is
        raised if the unit already includes a time, or with ``undo=True`` if it is not
        per second. Use ``force=True`` to skip this check. Variances are returned as
        standard deviations.
        """
        # Add axes of length 1, so that the exposure times broadcast along the slit and wavelength
        exposure = self.exposure_time.to(u.s)
        exposure = exposure.reshape(exposure.shape + (1,) * (self.data.ndim - exposure.ndim))
        exposure[exposure == 0] = np.nan  # dropped frames, to avoid dividing by zero
        if not force and u.s in (self.unit * u.s if undo else self.unit).decompose().bases:
            reason = "is not per second, so there is no correction to undo" if undo else "already includes a time"
            msg = f"The unit {self.unit} {reason}. Use force=True to skip this check."
            raise ValueError(msg)
        cube = self
        if isinstance(self.uncertainty, VarianceUncertainty | InverseVariance):
            # ndcube scales the uncertainty in the same way as the data, which is only right for standard deviations
            cube = copy(self)
            cube.uncertainty = self.uncertainty.represent_as(StdDevUncertainty)
        return cube * exposure if undo else cube / exposure

    def rebin(self, bin_shape, *, propagate_uncertainties=False):
        if not isinstance(propagate_uncertainties, bool):
            msg = "propagate_uncertainties must be True or False."
            raise TypeError(msg)
        bins = bin_shape.to_value(u.pix) if isinstance(bin_shape, u.Quantity) else np.asarray(bin_shape)
        if np.shape(bins) != (self.data.ndim,) or not np.array_equal(bins, np.rint(bins)):
            msg = "Give one integer bin size per array axis."
            raise ValueError(msg)
        bins = np.where(bins == -1, self.shape, bins)
        if np.any(bins < 1) or np.any(np.mod(self.shape, bins)):
            msg = "Each bin size must divide its axis length. Use -1 for the full axis."
            raise ValueError(msg)
        if np.all(bins == 1):
            return self

        # ndcube divides the propagated array by the bin size, which is incorrect for variances.
        if propagate_uncertainties and not isinstance(self.uncertainty, StdDevUncertainty | None):
            msg = (
                "Propagation requires standard deviations. "
                "For variances, use cube.uncertainty = cube.uncertainty.represent_as(StdDevUncertainty)."
            )
            raise TypeError(msg)

        # Mosaics store observation times in metadata.
        time_axes = getattr(self.meta, "axes", {}).get("time", ())
        for axis, name in enumerate(reversed(self.wcs.low_level_wcs.pixel_axis_names)):
            if bins[axis] > 1 and (axis in time_axes or name in ("frame", "raster", "step")):
                label = f"the {name} axis" if name else f"axis {axis}"
                msg = f"Cannot combine exposures. Use a bin size of 1 on {label}."
                raise ValueError(msg)

        source = copy(self)
        # ndcube reshapes the mask with the data. Dask needs a Dask mask for boolean assignment.
        if self.mask is not None:
            mask = np.asarray(self.mask, dtype=bool, like=self.data)
            source.mask = np.broadcast_to(mask, self.shape)
        # ndcube links the output's global coordinates to the input and loses axes fixed by slicing.
        source._global_coords = GlobalCoords()
        # Interpolating unchanged per-frame coordinates can fail on equal-length axes in ndcube.
        mapping = self.extra_coords.mapping
        keep_coords = mapping and all(bins[::-1][axis] == 1 for axis in mapping)
        if keep_coords:
            source._extra_coords = ExtraCoords()
        # Compute ordinary means and discard incomplete bins. This also handles a fully masked frame.
        binned = NDCube.rebin(
            source,
            bins,
            operation_ignores_mask=True,
            handle_mask=np.any,
            propagate_uncertainties=propagate_uncertainties,
        )
        if keep_coords:
            binned._extra_coords = deepcopy(self.extra_coords, {id(self): binned})
        binned.global_coords._internal_coords.update(deepcopy(self.global_coords._all_coords))

        # A partial mean or zero uncertainty could look like a measurement in the bare arrays.
        if binned.mask is not None:
            binned.data[binned.mask] = np.nan
            if binned.uncertainty is not None:
                binned.uncertainty.array[binned.mask] = np.nan
        return binned
