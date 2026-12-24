"""
Constants of the IRIS instrument and its Level 2 data.
"""

import astropy.units as u

__all__ = [
    "BAD_PIXEL_VALUE_SCALED",
    "BAD_PIXEL_VALUE_UNSCALED",
    "DN_UNIT",
    "INSTRUMENTAL_FWHM",
    "RADIANCE_UNIT",
    "READOUT_NOISE",
    "SATURATION_LIMIT",
    "SLIT_WIDTH",
    "SPECTRAL_BAND",
]

#: The Level 2 fill value of pixels with no data, in DN; the readers also treat -199 DN, the floor that lower
#: pixels are clipped to, as missing.
BAD_PIXEL_VALUE_SCALED = -200
# Both Level 2 fill values represent missing pixels; -199 is an IRIS SolarSoft convention.
BAD_PIXEL_VALUES_SCALED = (BAD_PIXEL_VALUE_SCALED, -199)
#: The raw integer of the -200 DN fill value in IRIS Level 2 files, and so in the raw IRIS integers the readers give
#: with ``memmap=True``.
BAD_PIXEL_VALUE_UNSCALED = -32768
# Camera gain (electrons per DN), yield (electrons per photon) and readout noise (DN) by spectrograph detector and
# slit-jaw passband: De Pontieu et al. (2014) Sect. 7.1. The photons per DN, 4 (FUV) and 18 (NUV) for the spectrograph
# and 12 (1330, 1400) and 18 (2796, 2832) for the slit-jaw imager, are those of Wülser et al. (2018) Table 1 and of
# the response files (DN2PHOT_SG and DN2PHOT_SJI).
DETECTOR_GAIN = {"NUV": 18.0, "FUV": 6.0, "SJI_1330": 18.0, "SJI_1400": 18.0, "SJI_2796": 18.0, "SJI_2832": 18.0}
DETECTOR_YIELD = {"NUV": 1.0, "FUV": 1.5, "SJI_1330": 1.5, "SJI_1400": 1.5, "SJI_2796": 1.0, "SJI_2832": 1.0}
#: The DN unit of each spectrograph detector and slit-jaw passband, which converts to photons, and the
#: ``"*_UNSCALED"`` units of the raw IRIS integers the readers give with ``memmap=True``, which convert to no other
#: unit.
DN_UNIT = {
    band: u.def_unit(f"DN_IRIS_{band}", DETECTOR_GAIN[band] / DETECTOR_YIELD[band] * u.photon) for band in DETECTOR_GAIN
} | {
    # The raw integers of a memmap read are not physical values, so their units convert to nothing
    band: u.def_unit(f"DN_IRIS_{band}")
    for band in ("SJI_UNSCALED", "NUV_UNSCALED", "FUV_UNSCALED")
}
#: The readout noise of each spectrograph detector and slit-jaw passband, in its DN unit.
READOUT_NOISE = {band: (3.1 if band == "FUV" else 1.2) * DN_UNIT[band] for band in DETECTOR_GAIN}
# irisl12_savesjidata.pro (545-552) and irisl12_savespectraldata.pro (935-945) clip finite values at code 32760.
# With FITS scaling, 32760 * BSCALE + BZERO = 32760 * 0.25 + 7992 = 16182 DN.
#: The Level 2 clipping ceiling. Saturated and bright unsaturated pixels can share this value.
SATURATION_LIMIT = 16182 * u.DN
#: The unit of radiometrically calibrated spectra, and of slit-jaw images calibrated without ``line``.
RADIANCE_UNIT = u.erg / u.cm**2 / u.s / u.steradian / u.Angstrom
RADIANCE_UNIT_PER_HZ = u.erg / u.cm**2 / u.s / u.steradian / u.Hz
# De Pontieu et al. (2014) Table 1.
#: The width of the spectrograph slit.
SLIT_WIDTH = 0.33 * u.arcsec
# Spectral resolution (FWHM) of the spectrograph by passband: De Pontieu et al. (2014) Table 1.
# Their Sect. 7.3.3 measures 25.85 mÅ (FUV1) and 50.54 mÅ (NUV) on solar lines, upper bounds that include the
# solar width; the 31.8 mÅ often used for FUV2 is a pre-launch laboratory value (Tian et al. 2014, Text S5).
#: The spectral resolution (FWHM) of each spectrograph passband.
INSTRUMENTAL_FWHM = {"FUV1": 26 * u.mAA, "FUV2": 26 * u.mAA, "NUV": 53 * u.mAA}
# Vacuum wavelength limits of the spectrograph passbands: De Pontieu et al. (2014) Table 2.
PASSBAND_LIMITS = {"FUV1": [1331.7, 1358.4] * u.AA, "FUV2": [1389.0, 1407.0] * u.AA, "NUV": [2782.7, 2835.1] * u.AA}
# Abridged standard atomic weights of the elements of the IRIS lines: Prohaska et al. (2022), from ciaaw.org.
ATOMIC_MASS = {
    "H": 1.0080 * u.u,
    "He": 4.0026 * u.u,
    "C": 12.011 * u.u,
    "N": 14.007 * u.u,
    "O": 15.999 * u.u,
    "Mg": 24.305 * u.u,
    "Si": 28.085 * u.u,
    "S": 32.06 * u.u,
    "Cl": 35.45 * u.u,
    "Ca": 40.078 * u.u,
    "Mn": 54.938 * u.u,
    "Fe": 55.845 * u.u,
    "Ni": 58.693 * u.u,
}
#: The detector, ``"FUV"`` or ``"NUV"``, of each spectral window name.
SPECTRAL_BAND = {
    "1330": "FUV",
    "1336": "FUV",
    "1343": "FUV",
    "1349": "FUV",
    "1352": "FUV",
    "1356": "FUV",
    "1394": "FUV",
    "1400": "FUV",
    "1403": "FUV",
    "2786": "NUV",
    "2796": "NUV",
    "2814": "NUV",
    "2826": "NUV",
    "2830": "NUV",
    "2831": "NUV",
    "2832": "NUV",
    "C II 1336": "FUV",
    "Cl I 1352": "FUV",
    "Fe XII 1349": "FUV",
    "Mg II k 2796": "NUV",
    "O I 1356": "FUV",
    "Si IV 1394": "FUV",
    "Si IV 1403": "FUV",
}
