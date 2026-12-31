"""
General utility functions.
"""

from copy import copy
from importlib import import_module

import dask
import numpy as np

import astropy.units as u

__all__ = ["calculate_uncertainty"]


def _import_optional(module_name, extra):
    """
    Import an optional package, or raise an error that says which extra to install.
    """
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        exc.add_note(f"Install it with `pip install 'irispy-lmsal[{extra}]'`.")
        raise


def _in_memory(cube):
    """
    Return ``cube`` with its data, mask and uncertainty in memory.

    They are loaded together, so that each exposure of a lazy cube is read only once.
    The coordinates are shared with ``cube``, so do not change them.
    """
    if not dask.is_dask_collection(cube.data):
        return cube
    sigma = None if cube.uncertainty is None else cube.uncertainty.array
    data, mask, sigma, saturated = dask.compute(cube.data, cube.mask, sigma, cube.meta.get("saturated"))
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
    Return the mask of ``cube`` as a read-only boolean array with the shape of its data.

    It is `False` everywhere if ``cube`` has no mask. The mask of a cube can also be a
    scalar, cover only the trailing axes or be an integer array.
    """
    mask = False if cube.mask is None else np.asarray(cube.mask, dtype=bool)
    return np.broadcast_to(mask, cube.data.shape)


def _saturated_pixels(cube):
    """
    Return an array that is `True` for the saturated pixels of ``cube``.

    These are the pixels that are both masked and marked in ``cube.meta["saturated"]``.
    The readers do both for pixels at the Level 2 limit,
    ``irispy.utils.constants.SATURATION_LIMIT``, and keep their value. A binned pixel is
    marked if any pixel in it was saturated.
    """
    saturated = cube.meta.get("saturated")
    if saturated is None or cube.mask is None or np.shape(saturated) != cube.data.shape:
        return np.zeros(cube.data.shape, dtype=bool)
    return _boolean_mask(cube) & np.asarray(saturated, dtype=bool)


def _missing_pixels(cube):
    # A saturated pixel still has a measured value, but a masked pixel of binned data has none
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
        The standard deviation of each value from photon and readout noise, as plain
        numbers in ``unit``.
    """
    # Negative DN (dark-subtracted noise) have no photon noise, only readout noise
    photons = np.clip(data * unit.to(u.photon), 0, None)
    # A Python float keeps the data's dtype; a numpy scalar would promote float32 data to float64
    readout_photons = float(readout_noise.to_value(u.photon))
    return np.sqrt(photons + readout_photons**2) * u.photon.to(unit)
