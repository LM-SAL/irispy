"""
Utilities for removing cosmic rays from IRIS data.
"""

import numpy as np

from irispy.utils.utils import _boolean_mask, _import_optional, _in_memory

__all__ = ["remove_cosmic_rays"]

# A real brightening can last one raster step, so rasters compare pixels only within an exposure.
_KERNEL = {"raster": 1, "step": 1, "slit row": 5, "wavelength": 5}


def _remove_cosmic_rays_rsliding(data, keep, method_kwargs):
    rsliding = _import_optional("rsliding", "cosmic-rays")
    data = np.where(keep, np.nan, data).astype(np.float64)
    return np.ma.getdata(rsliding.SlidingSigmaClipping(data=data, masked_array=True, **method_kwargs).clipped)


def _remove_cosmic_rays_astroscrappy(data, keep, method_kwargs):
    astroscrappy = _import_optional("astroscrappy", "cosmic-rays")
    data = np.where(keep, 0, data)
    cleaned = np.empty_like(data)
    for index in np.ndindex(data.shape[:-2]):
        _, cleaned[index] = astroscrappy.detect_cosmics(data[index], inmask=keep[index], **method_kwargs)
    return cleaned


def remove_cosmic_rays(cube, *, method="rsliding", method_kwargs=None):
    """
    Remove cosmic rays from a cube and return a cleaned cube.

    Parameters
    ----------
    cube : `~irispy.sji.SJICube` or `~irispy.spectrograph.SpectrogramCube`
        Cube object to clean.
    method : ``{"rsliding", "astroscrappy"}``, optional
        By default, ``rsliding`` compares each pixel of a raster with those up to two slit rows and two
        wavelengths away in the same exposure, and each slit-jaw pixel with its neighbors in the same, the
        previous and the next image.
    method_kwargs : `dict`, optional
        Options for the selected method, such as ``sigma`` for ``rsliding`` or ``sigclip`` for ``astroscrappy``.
        A scalar ``rsliding`` kernel spans all axes, including scans, without aligning the images.
        For a 4D cube, ``{"kernel": (1, 3, 3, 3)}`` also compares neighboring raster steps. It finds more faint
        tracks, but removes real brightenings that last one step.

    Returns
    -------
    `~irispy.sji.SJICube` or `~irispy.spectrograph.SpectrogramCube`
        A new cube with cleaned data and copied metadata/coordinates. Masked and
        non-finite pixels keep their value. The cleaned data are in memory. The mask and uncertainty are those of ``cube``,
        so a replaced spike is not masked and keeps the uncertainty it had as a spike.

    Raises
    ------
    ValueError
        If a raster has lost its slit or wavelength axis and no ``kernel`` is given.
    """
    # Avoid circular imports
    from irispy.utils._spectral import make_map_cube  # NOQA: PLC0415

    kwargs = dict(method_kwargs or {})
    names = cube.wcs.low_level_wcs.pixel_axis_names[::-1]
    # One row or wavelength of an exposure has too few neighbors to find a spike by
    if "kernel" not in kwargs and _KERNEL.keys() & set(names) and not {"slit row", "wavelength"} <= set(names):
        msg = "Removing cosmic rays requires the slit and wavelength axes. Do it before selecting a row or wavelength."
        raise ValueError(msg)
    if method == "rsliding":
        kwargs.setdefault("kernel", tuple(_KERNEL.get(name, 3) for name in names))
    backends = {"rsliding": _remove_cosmic_rays_rsliding, "astroscrappy": _remove_cosmic_rays_astroscrappy}
    if method not in backends:
        msg = f"Unsupported method {method!r}. Supported methods are: {sorted(backends)}."
        raise ValueError(msg)
    cube = _in_memory(cube)
    data = np.asarray(cube.data)
    keep = _boolean_mask(cube) | ~np.isfinite(data)
    cleaned = backends[method](data, keep, kwargs)
    # Both backends fill the pixels they leave out
    cleaned[keep] = data[keep]
    return make_map_cube(cube, cleaned, cube.unit, uncertainty=cube.uncertainty)
