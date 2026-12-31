"""
Mask the spectra of a raster that are outside a region of the sky.
"""

import numpy as np

from astropy.time import Time

from irispy._wcs import _celestial_frame_from_cube, _raster_epoch

__all__ = ["mask_outside_region"]


def mask_outside_region(cube, bottom_left, top_right, *, time_range=None):
    """
    Mask the spectra of a raster that are outside a region of the sky.

    ``cube.crop`` returns a rectangular cutout that can include spectra outside the region.
    This function masks them and keeps the shape of the cube.

    Parameters
    ----------
    cube : `irispy.spectrograph.SpectrogramCube`
        One spectral window of a raster, not binned along the slit.
    bottom_left, top_right : `astropy.coordinates.SkyCoord`
        Two scalar coordinates at opposite corners of the sky region. Pixels that touch the boundary are included.
    time_range : pair of `astropy.time.Time`, optional
        Also mask exposures that do not overlap this interval. Anything `astropy.time.Time` reads
        as two times works, such as two ISO strings.

    Returns
    -------
    `irispy.spectrograph.SpectrogramCube`
        A new cube that shares the data of ``cube``. Pixels outside the region or time interval are
        masked in addition to the pixels that were already masked.

    Raises
    ------
    TypeError
        If the input is not one spectral window of a raster.
    ValueError
        If a corner or time is masked, a corner is not finite, the slit rows are binned, or no exposure
        covers the region.
    """
    # Reject a raster collection, a mosaic or a slit-jaw cube
    if not getattr(cube, "_raster_binning", None):
        msg = "Select a spectral window of a raster first, for example raster['Si IV 1403']."
        raise TypeError(msg)
    time_range = None if time_range is None else Time(time_range)
    # Astropy ignores the mask and would use the value under it
    if any(limit is not None and np.any(limit.mask) for limit in (bottom_left, top_right, time_range)):
        msg = "The corners and times of the region cannot be masked."
        raise ValueError(msg)
    frame = _celestial_frame_from_cube(cube)
    corners = [point.transform_to(frame) for point in (bottom_left, top_right)]
    start, stop = (None, None) if time_range is None else (time_range - _raster_epoch(cube)).sec
    selected = cube._exposure_overlap(start, stop, sky=True)
    covered = cube._slit_coverage(*[(p.Tx.arcsec, p.Ty.arcsec) for p in corners], selected)
    inside = np.zeros((*selected.shape, covered.shape[1]), dtype=bool)
    inside[selected] = covered
    names = cube.wcs.low_level_wcs.pixel_axis_names
    if "slit row" not in names:
        inside = inside[..., 0]
    if "wavelength" in names:
        inside = inside[..., None]
    result = cube[...]
    result.mask = np.broadcast_to(~inside, cube.shape).copy() if result.mask is None else result.mask | ~inside
    # The burst finders use saturated pixels although they are masked, so remove the marks outside the region.
    if np.shape(cube.meta.get("saturated")) == cube.shape:
        result.meta["saturated"] = cube.meta["saturated"] & inside
    return result
