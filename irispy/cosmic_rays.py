"""
Utilities for removing cosmic rays from IRIS data.
"""

import numpy as np

from irispy._pixels import _boolean_mask, _import_optional, _in_memory

__all__ = ["remove_cosmic_rays"]

# In rasters, compare pixels only within an exposure, as a real brightening can last a single step
_KERNEL = {"scan": 1, "step": 1, "slit row": 5, "wavelength": 5}


def _remove_cosmic_rays_rsliding(data, keep, method_kwargs):
    rsliding = _import_optional("rsliding", "cosmic-rays")
    data = np.where(keep, np.nan, data).astype(np.float64)
    return np.ma.getdata(rsliding.SlidingSigmaClipping(data=data, masked_array=True, **method_kwargs).clipped)


def _remove_cosmic_rays_astroscrappy(data, keep, method_kwargs):
    astroscrappy = _import_optional("astroscrappy", "cosmic-rays")
    data = np.where(keep, 0, data)
    cleaned = np.empty_like(data)
    for index in np.ndindex(data.shape[:-2]):
        found, replaced = astroscrappy.detect_cosmics(data[index], inmask=keep[index], **method_kwargs)
        # astroscrappy returns float32, so take only the cosmic rays from it
        cleaned[index] = np.where(found, replaced, data[index])
    return cleaned


def remove_cosmic_rays(cube, *, method="rsliding", method_kwargs=None):
    """
    Remove cosmic rays from a cube and return a cleaned cube.

    A narrow line that is bright on only one or two slit rows can look like a cosmic ray. The default
    settings can remove most of its light, so compare the cleaned spectra with the original ones.

    Parameters
    ----------
    cube : `~irispy.sji.SJICube` or `~irispy.spectrograph.SGCube`
        Cube object to clean.
    method : ``{"rsliding", "astroscrappy"}``, optional
        The package that finds the cosmic rays. The default, ``rsliding``, compares each pixel of a raster
        with the pixels up to two slit rows and two wavelengths away in the same exposure. It compares each
        slit-jaw pixel with its neighbors in the same, the previous and the next image. In a full-disk
        mosaic, it compares each pixel with its neighbors in both sky directions and in wavelength.
    method_kwargs : `dict`, optional
        Options for the selected method, such as ``sigma`` for ``rsliding`` or ``sigclip`` for ``astroscrappy``.
        For ``astroscrappy``, ``inmask`` excludes extra pixels during cleaning only. Pass one mask
        for all frames or a mask with the shape of the cube.
        A single number as the ``rsliding`` kernel applies to every axis, including the scans, which are not
        aligned first. For a 4D cube, ``{"kernel": (1, 3, 3, 3)}`` also compares neighboring raster steps. This
        finds more faint tracks, but also removes real brightenings that last one step.

    Returns
    -------
    `~irispy.sji.SJICube` or `~irispy.spectrograph.SGCube`
        A new cube with the cleaned data in memory. Masked and non-finite pixels keep their value.
        The mask and uncertainty are those of ``cube``, so a replaced cosmic ray is not masked and
        still has the uncertainty of its original value.

    Raises
    ------
    ValueError
        If a raster has lost its slit or wavelength axis and no ``kernel`` is given.
    """
    # Avoid circular imports
    from irispy._spectral import make_map_cube  # NOQA: PLC0415

    kwargs = dict(method_kwargs or {})
    names = cube.wcs.low_level_wcs.pixel_axis_names[::-1]
    # In a single slit row or wavelength, a pixel has too few neighbors to identify a cosmic ray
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
    if method == "astroscrappy" and (inmask := kwargs.pop("inmask", None)) is not None:
        keep |= np.asarray(inmask, dtype=bool)
    cleaned = backends[method](data, keep, kwargs)
    # Both packages also fill the pixels that they leave out, so restore them
    cleaned[keep] = data[keep]
    return make_map_cube(cube, cleaned, cube.unit, uncertainty=cube.uncertainty)
