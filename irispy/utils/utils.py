"""
This module provides general utility functions.
"""

from copy import copy
from importlib import import_module

import dask
import numpy as np

import astropy.units as u

__all__ = ["calculate_uncertainty"]


def _import_optional(module_name, extra):
    """
    Import a package of an optional extra, naming the extra when it is missing.
    """
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        exc.add_note(f"Install it with `pip install 'irispy-lmsal[{extra}]'`.")
        raise


def _in_memory(cube):
    """
    ``cube`` with its pixels in memory, loaded together so that a lazy cube reads each
    exposure once.

    Its coordinates are those of ``cube``, so do not change them.
    """
    if not dask.is_dask_collection(cube.data):
        return cube
    import dask.array as da  # NOQA: PLC0415

    sigma = None if cube.uncertainty is None else cube.uncertainty.array
    arrays = [cube.data, cube.mask, sigma, cube.meta.get("saturated")]
    lazy = [array for array in arrays if dask.is_dask_collection(array)]
    # dask.compute would hold every pixel twice while it joins the exposures
    loaded = [np.empty(array.shape, array.dtype) for array in lazy]
    # Other processes would fill their own copies of these arrays. Threads hang in a forked process.
    serial = dask.config.get("scheduler", None) in ("sync", "synchronous", "single-threaded")
    da.store(lazy, loaded, lock=False, scheduler="synchronous" if serial else "threads")
    data, mask, sigma, saturated = (loaded.pop(0) if dask.is_dask_collection(array) else array for array in arrays)
    cube = copy(cube)
    cube._data, cube.mask = data, mask
    if sigma is not None:
        cube.uncertainty = type(cube.uncertainty)(sigma, unit=cube.uncertainty.unit, copy=False)
    if saturated is not None:
        cube._meta = copy(cube.meta)
        cube.meta["saturated"] = saturated
    return cube


def _boolean_mask(cube):
    """
    The mask of ``cube`` as a read-only boolean array of its data's shape, `False`
    everywhere without one.

    A mask may be a scalar, cover only the trailing axes or be an integer array.
    """
    mask = False if cube.mask is None else np.asarray(cube.mask, dtype=bool)
    return np.broadcast_to(mask, cube.data.shape)


def _saturated_pixels(cube):
    """
    `True` for the saturated pixels of ``cube``: those its mask and
    ``cube.meta["saturated"]`` mark.

    The readers mask the pixels at the Level 2 ceiling,
    ``irispy.utils.constants.SATURATION_LIMIT``, keeping their value, and mark them in
    ``meta["saturated"]``, which follows the cube through slicing, exposure time
    correction, calibration and `~irispy.utils.spectrograph.subtract_background`. A bin
    is flagged if any contributing pixel was saturated.
    """
    saturated = cube.meta.get("saturated")
    if saturated is None or cube.mask is None or np.shape(saturated) != cube.data.shape:
        return np.zeros(cube.data.shape, dtype=bool)
    return _boolean_mask(cube) & np.asarray(saturated, dtype=bool)


def _missing_pixels(cube):
    # A clipped detector pixel still has a measured value. An incomplete bin has none.
    mask = _boolean_mask(cube)
    if cube.meta.get("sji binning") or any(size > 1 for size in cube.meta.get("raster binning", {}).values()):
        return mask
    return mask & ~_saturated_pixels(cube)


@u.quantity_input
def calculate_uncertainty(data: np.ndarray, readout_noise: u.photon, unit: u.UnitBase) -> np.ndarray:
    """
    Calculate the uncertainty of a given data array.

    Parameters
    ----------
    data : numpy.ndarray
        The data array.
    readout_noise : astropy.units.Quantity
        The readout noise, in a unit that is convertible to photon.
    unit : astropy.units.Unit
        The unit of ``data``, and of the result.

    Returns
    -------
    numpy.ndarray
        The standard deviation of each value (photon and readout noise), in ``unit``
        but with the unit removed.
    """
    # Negative DN (dark-subtracted noise or the -200 fill) have no photon noise, only readout noise
    photons = np.clip(data * unit.to(u.photon), 0, None)
    # A Python float keeps the data's dtype; a numpy scalar would promote float32 data to float64
    readout_photons = float(readout_noise.to_value(u.photon))
    return np.sqrt(photons + readout_photons**2) * u.photon.to(unit)
