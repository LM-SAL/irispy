import numpy as np

import astropy.units as u
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from sunpy.coordinates.ephemeris import get_body_heliographic_stonyhurst

from irispy._wcs import _wavelength_indices
from irispy.constants import DN_UNIT, MISSING_PIXEL_VALUES, SATURATION_LIMIT
from irispy.meta import MosaicMeta
from irispy.mosaic import MosaicCube

__all__ = ["read_mosaic"]


@u.quantity_input
def read_mosaic(filename, *, wavelength_range: u.AA = None):
    """
    Read an IRIS full-disk mosaic of one spectral window.

    The mosaics are the ``IRISMosaic_<date>_<window>.fits.gz`` files listed on the
    `IRIS mosaic page <https://iris.lmsal.com/mosaic.html>`__ :cite:p:`irismosaics`.

    Parameters
    ----------
    filename : `str` or `pathlib.Path`
        The mosaic file, gzipped or not.
    wavelength_range : `astropy.units.Quantity`, optional
        Two wavelengths, in either order. Only the mosaic wavelengths between them (inclusive) are read.
        Defaults to `None`, which reads every wavelength.

    Returns
    -------
    `irispy.mosaic.MosaicCube`
        The mosaic in DN, with array axes solar X, solar Y and wavelength, as in a Level 2
        raster. Missing pixels are masked and NaN: those with a Level 2 fill value and those
        at positions that no raster covered. Pixels at or above
        `irispy.constants.SATURATION_LIMIT` are masked and keep their value. If there
        are any, ``meta["saturated"]`` flags them (see :ref:`irispy-tutorial-saturated-data`).

    Notes
    -----
    The WCS is helioprojective, with the observer at Earth at ``DATE_OBS``, the start of
    the mosaic. A mosaic takes about 18 hours to acquire and is not corrected for solar
    rotation. ``meta["time"]`` holds the time of each position, masked where no raster
    covered it.

    Gzipped files cannot be memory-mapped, so every read decompresses the file.
    Decompressing it once, for example with ``gunzip``, makes later reads much faster.

    Examples
    --------
    A cut of the Mg II k mosaic of 2015-02-22, in which no raster covered the first solar X position:

    >>> import astropy.units as u
    >>> from irispy.data.test import get_test_filepath
    >>> from irispy.io import read_mosaic
    >>> filename = get_test_filepath("mosaic/IRISMosaic_20150222_MgIIk_test.fits")
    >>> mosaic = read_mosaic(filename)
    >>> mosaic.shape, mosaic.unit
    ((3, 20, 16), Unit("DN_IRIS_NUV"))
    >>> mosaic.data[:, 0, 7]  # at the Mg II k rest wavelength, 2796.352 Å
    array([ nan, 32.5, 28. ], dtype=float32)
    >>> mosaic.meta["time"].mask[:, 0]
    array([ True, False, False])
    >>> read_mosaic(filename, wavelength_range=[2796.3, 2796.4] * u.AA).shape
    (3, 20, 3)
    """
    with fits.open(filename, memmap=False, do_not_scale_image_data=True) as hdulist:
        header = hdulist[0].header
        axes = [header.get(f"CTYPE{axis}") for axis in (1, 2, 3)]
        if axes != ["Solar X", "Solar Y", "Wavelength"] or "LAMREF" not in header:
            msg = f"{filename} is not an IRIS mosaic: it needs 'Solar X', 'Solar Y' and 'Wavelength' axes and LAMREF"
            raise ValueError(msg)
        date_obs = Time(header["DATE_OBS"], format="isot", scale="utc")
        earth = get_body_heliographic_stonyhurst("Earth", date_obs)
        wcs_header = header.copy()
        # The headers describe a linear grid. On the disk it is within 0.01 arcsec of a TAN projection.
        wcs_header.update(
            {
                "CTYPE1": "HPLN-TAN",
                "CTYPE2": "HPLT-TAN",
                "CTYPE3": "WAVE",
                "DATE-OBS": date_obs.isot,
                "MJD-OBS": date_obs.mjd,
                "HGLN_OBS": earth.lon.to_value(u.deg),
                "HGLT_OBS": earth.lat.to_value(u.deg),
                "DSUN_OBS": earth.radius.to_value(u.m),
            }
        )
        wcs = WCS(wcs_header)
        indices = range(header["NAXIS3"])
        if wavelength_range is not None:
            wavelengths = wcs.spectral.pixel_to_world(indices)
            indices = _wavelength_indices(wavelengths, wavelength_range)
            wcs = wcs[indices[0] : indices[-1] + 1]
        # The file is (wavelength, solar Y, solar X); rasters are the reverse.
        wcs = wcs.sub([3, 2, 1])
        # Read the stored integers all at once. Astropy seeks back after each read, and then a gzip file has to be
        # decompressed from the start again.
        stored = hdulist[0].section[indices[0] : indices[-1] + 1]
        time_offset = hdulist[2].data.T
    # Make a contiguous copy, as calculate_moments takes more than twice as long on a transposed view.
    data = stored.T.astype(np.float32, order="C")
    del stored
    data *= header["BSCALE"]
    data += header["BZERO"]
    # The time tags are NaN where no raster covered the mosaic, and the data are 0 there.
    uncovered = np.isnan(time_offset)
    mask = np.isin(data, MISSING_PIXEL_VALUES) | uncovered[..., np.newaxis]
    data[mask] = np.nan
    saturated = data >= SATURATION_LIMIT.value
    mask |= saturated
    times = date_obs + np.nan_to_num(time_offset) * u.s
    times[uncovered] = np.ma.masked
    meta = MosaicMeta(header, data_shape=data.shape)
    meta.add("time", times, "Time of each mosaic position, masked where no raster covered it", (0, 1))
    if saturated.any():
        meta.add("saturated", saturated, "Pixels at the level 2 ceiling, also masked", (0, 1, 2))
    return MosaicCube(data, wcs, unit=DN_UNIT[meta.detector], meta=meta, mask=mask)
