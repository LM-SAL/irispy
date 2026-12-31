"""
The cube of an IRIS full-disk mosaic.
"""

import textwrap

import numpy as np

import astropy.units as u

from ndcube.wcs.tools import unwrap_wcs_to_fitswcs

from irispy._visualization import _make_map
from irispy._wcs import _wavelength_indices
from irispy.moments import calculate_intensity
from irispy.spectrograph import SpectrogramCube

__all__ = ["MosaicCube"]


class MosaicCube(SpectrogramCube):
    """
    An IRIS full-disk mosaic of one spectral window, read by `irispy.io.read_mosaic`.

    The array axes are solar X, solar Y and wavelength, as in a Level 2 raster.
    `to_map`, `~irispy.moments.calculate_moments`, `~irispy.moments.calculate_intensity`,
    `~irispy.red_blue.calculate_red_blue_asymmetry`, `~irispy.rgb.calculate_rgb`,
    `~irispy.rgb.plot_rgb`, `~irispy.mg_features.calculate_mg_features` and
    `~irispy.calibration.subtract_background` work on a mosaic.
    `~irispy.calibration.apply_radiometric_calibration` and
    `~irispy.bursts.find_bright_spectral_events` do not, as they need the exposure time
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

        As in `~irispy.moments.calculate_intensity`, masked values are left out of the mean
        and positions with a saturated pixel (see :ref:`irispy-tutorial-saturated-data`) are NaN.
        The color map is that of the nearest slit-jaw passband.
        Use a slice to map one column (``mosaic[1:2]``) or row (``mosaic[:, 5:6]``).

        Parameters
        ----------
        wavelength : `astropy.units.Quantity`
            One wavelength selects the nearest mosaic wavelength. Two wavelengths give
            the mean over the range between them (inclusive).

        Returns
        -------
        `sunpy.map.GenericMap`
            The map in the unit of the cube. IRIS data numbers are labeled DN. NaN pixels
            are masked.

        Raises
        ------
        ValueError
            If slicing removed an axis, one wavelength is more than half a wavelength
            step outside the mosaic, or the range contains no mosaic wavelengths.
        """
        if self.data.ndim != 3:
            msg = (
                "to_map requires both spatial axes and the wavelength axis. "
                "Use a slice such as mosaic[1:2] instead of mosaic[1] to keep the axis."
            )
            raise ValueError(msg)
        wavelengths = u.Quantity(self.spectral_axis)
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
        window = calculate_intensity(self, wavelength)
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
