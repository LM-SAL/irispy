"""
Utilities for removing cosmic rays from IRIS data.
"""

import numpy as np

from irispy._wcs import _has_raster_axis
from irispy.utils.utils import _boolean_mask, _import_optional

__all__ = ["remove_cosmic_rays"]


def _remove_cosmic_rays_rsliding(data, keep, method_kwargs):
    rsliding = _import_optional("rsliding", reason="method='rsliding'", extra="cosmic-rays")
    data = np.where(keep, np.nan, data).astype(np.float64)
    return np.ma.getdata(rsliding.SlidingSigmaClipping(data=data, masked_array=True, **method_kwargs).clipped)


def _remove_cosmic_rays_astroscrappy(data, keep, method_kwargs):
    astroscrappy = _import_optional("astroscrappy", reason="method='astroscrappy'", extra="cosmic-rays")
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
        By default, ``rsliding`` filters each scan separately. Filter before selecting
        a light curve, since a single sample per scan has no neighbors within the scan.
    method_kwargs : `dict`, optional
        Options for the selected method, such as ``sigma`` for ``rsliding`` or ``sigclip`` for ``astroscrappy``.
        A scalar ``rsliding`` kernel spans all axes, including scans, without aligning the images.
        For a wider filter within each scan of a 4D cube, use ``{"kernel": (1, 5, 5, 5)}``.

    Returns
    -------
    `~irispy.sji.SJICube` or `~irispy.spectrograph.SpectrogramCube`
        A new cube with cleaned data and copied metadata/coordinates. Masked and
        non-finite pixels keep their value. The cleaned data are in memory. The mask and uncertainty are those of ``cube``,
        so a replaced spike is not masked and keeps the uncertainty it had as a spike.
    """
    # Avoid circular imports
    from irispy.utils._spectral import check_scaled, make_map_cube  # NOQA: PLC0415

    check_scaled(cube)
    kwargs = dict(method_kwargs or {})
    if method == "rsliding" and _has_raster_axis(cube):
        # Keep rsliding's three-pixel window within each visit, even at a fixed step.
        kwargs.setdefault("kernel", (1,) + (3,) * (cube.data.ndim - 1))
    backends = {"rsliding": _remove_cosmic_rays_rsliding, "astroscrappy": _remove_cosmic_rays_astroscrappy}
    if method not in backends:
        msg = f"Unsupported method {method!r}. Supported methods are: {sorted(backends)}."
        raise ValueError(msg)
    data = np.asarray(cube.data)
    keep = _boolean_mask(cube) | ~np.isfinite(data)
    cleaned = backends[method](data, keep, kwargs)
    # Both backends fill the pixels they leave out
    cleaned[keep] = data[keep]
    return make_map_cube(cube, cleaned, cube.unit, uncertainty=cube.uncertainty)
