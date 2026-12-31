import numpy as np
import pytest

import astropy.units as u
from astropy.io import fits
from astropy.time import Time

from sunpy.coordinates.utils import get_heliocentric_angle

from irispy.io import read_raster, read_sji
from irispy.meta import SGMeta


@pytest.mark.parametrize(
    ("spectral_window", "nominal_wavelength", "rest_wavelength"),
    [("Mg II k 2796", 2796.200 * u.AA, 2796.352 * u.AA), ("2832", 2832.982 * u.AA, 2832.982 * u.AA)],
    ids=["line", "continuum"],
)
def test_sgmeta_window_wavelengths(sns_sg_file, spectral_window, nominal_wavelength, rest_wavelength):
    meta = SGMeta(fits.getheader(sns_sg_file), spectral_window)
    assert meta.rest_wavelength.unit == meta.window_nominal_wavelength.unit == u.AA
    assert u.isclose(meta.window_nominal_wavelength, nominal_wavelength, atol=1 * u.mAA, rtol=0)
    assert u.isclose(meta.rest_wavelength, rest_wavelength, atol=1 * u.mAA, rtol=0)


def test_sgmeta_requires_full_window_name(sns_sg_file):
    with pytest.raises(ValueError, match="Mg II k 2796"):
        SGMeta(fits.getheader(sns_sg_file), "Mg II k")


def test_sgmeta_observer_uses_campaign_start_when_date_obs_is_blank(sns_sg_file):
    header = fits.getheader(sns_sg_file)
    header["DATE_OBS"] = ""
    meta = SGMeta(header, "Si IV 1403")
    assert meta.date_reference is None
    assert meta.observer.obstime == Time(header["STARTOBS"])


def test_sgmeta_detector_bands_and_solar_radius(sns_sg_file):
    raster = read_raster(sns_sg_file, spectral_windows=["Si IV 1403", "Mg II k 2796"])
    meta = raster["Si IV 1403"][0].meta
    assert meta.detector_band == "FUV"
    assert raster["Mg II k 2796"][0].meta.detector_band == "NUV"
    assert u.isclose(meta.sun_angular_radius, 951.36 * u.arcsec, atol=0.01 * u.arcsec)


def test_meta_fov_center_transforms(sns_sji_1400_file):
    meta = read_sji(sns_sji_1400_file).meta
    center = meta.fov_center
    assert center.obstime == meta.date_reference
    # XCEN, YCEN = -32.3", -400.0" on 2021-09-05
    assert u.allclose([center.Tx, center.Ty], [-32.3, -400] * u.arcsec, atol=0.1 * u.arcsec)
    assert u.isclose(get_heliocentric_angle(center), 24.94 * u.deg, atol=0.01 * u.deg)


@pytest.mark.parametrize(
    ("xcen", "ycen", "expected"),
    [(0, 0, 1), (-1000, 0, np.nan)],
    ids=["disk center", "off disk"],
)
def test_meta_mu(sns_sg_file, xcen, ycen, expected):
    header = fits.getheader(sns_sg_file)
    header["XCEN"], header["YCEN"] = xcen, ycen
    np.testing.assert_allclose(SGMeta(header, "Si IV 1403").mu, expected, atol=1e-12)


def test_sgmeta_exposure_mu(raster_sg_file):
    cube = read_raster(raster_sg_file)["C II 1336"][0]
    exposure_mu = cube.meta.exposure_mu
    assert exposure_mu.shape == cube.data.shape[:1]
    # The raster steps across its center, so mu at the center lies within the per-step range
    assert exposure_mu.min() < cube.meta.mu < exposure_mu.max()
    np.testing.assert_array_equal(cube[1:3].meta.exposure_mu, exposure_mu[1:3])


def test_sgmeta_observer_radial_velocity_per_exposure(sns_sg_file):
    # Level 2 primary headers have no OBS_VR, only the per-exposure OBS_VRIX
    meta = read_raster(sns_sg_file)["Si IV 1403"][0].meta
    with fits.open(sns_sg_file) as hdulist:
        assert "OBS_VR" not in hdulist[0].header
        expected = hdulist[-2].data[:, hdulist[-2].header["OBS_VRIX"]] * u.m / u.s
    assert u.allclose(meta.observer_radial_velocity, expected)


@pytest.mark.parametrize(
    ("keyword", "value", "name", "expected"),
    [
        ("CAMERA", 1, "camera", 1),
        ("TELESCOP", "IRIS", "observatory", "IRIS"),
        ("INSTRUME", "SPEC", "instrument", "SPEC"),
        ("TDET1", "FUV1", "detector", "FUV1"),
        ("TDESC1", "C II 1336", "spectral_band", "FUV"),
        ("DATA_LEV", 2.0, "processing_level", 2),
        ("OBSID", "3620258102", "observing_mode_id", 3620258102),
        ("OBS_DESC", "Medium raster", "observing_mode_description", "Medium raster"),
        ("DATE_OBS", "2024-01-15T10:30:00", "date_reference", Time("2024-01-15T10:30:00", scale="utc")),
        ("DATE_OBS", "2024-01-15T10:30:00", "date_start", Time("2024-01-15T10:30:00", scale="utc")),
        ("DATE_END", "2024-01-15T10:40:00", "date_end", Time("2024-01-15T10:40:00", scale="utc")),
        ("STARTOBS", "2024-01-15T10:20:00", "observing_campaign_start", Time("2024-01-15T10:20:00", scale="utc")),
        ("ENDOBS", "2024-01-15T10:50:00", "observing_campaign_end", Time("2024-01-15T10:50:00", scale="utc")),
        ("DSUN_OBS", 1.5e11, "distance_to_sun", 1.5e11 * u.m),
        ("SAT_ROT", 45.0, "satellite_rotation", 45 * u.deg),
        ("IAECFLAG", "YES", "automatic_exposure_control_enabled", True),
        ("IAECFLAG", "NO", "automatic_exposure_control_enabled", False),
        ("AECNOBS", 526, "exposure_control_triggers_in_observation", 526),
        ("AECNRAS", 5, "exposure_control_triggers_in_raster", 5),
        ("NRASTERP", 8, "number_of_unique_raster_positions", 8),
        ("RASNRPT", 180, "number_of_raster_repetitions", 180),
        ("FOVX", 0.16635, "raster_fov_width_x", 0.16635 * u.arcsec),
        ("FOVY", 66.54, "raster_fov_width_y", 66.54 * u.arcsec),
        ("SUMSPAT", 2, "spatial_summing_factor", 2),
        ("DATAVALS", 1000, "file_recorded_pixels", 1000),
        ("MISSVALS", 10, "file_missing_pixels", 10),
        ("TR_MODE", "", "tracking_mode", None),
        ("HLZ", 2, "high_latitude_zone_code", 2),
        ("SAA", "           1", "mostly_in_saa", True),
        ("SAA", "           0", "mostly_in_saa", False),
        ("RSUN_OBS", 975.0, "sun_angular_radius", 975.0 * u.arcsec),
        ("CADEX_AV", 9.264, "cadence_executed_average", 9.264 * u.s),
        ("OBS_VR", 3500.0, "observer_radial_velocity", 3500.0 * u.m / u.s),
        ("NWIN", 8, "number_of_spectral_windows", 8),
        ("RASRPT", 3, "raster_repetition", 3),
        ("EXPTIME", 12.5, "exposure_time", 12.5 * u.s),
        ("EXPMIN", 10.0, "exposure_time_min", 10.0 * u.s),
        ("EXPMAX", 15.0, "exposure_time_max", 15.0 * u.s),
        ("BTYPE", "Intensity", "data_type", "Intensity"),
        ("BUNIT", "DN/s", "data_unit", "DN/s"),
        ("STATUS", "Final", "data_status", "Final"),
        ("BLD_VERS", "v9.4", "build_version", "v9.4"),
        ("VER_RF2", "1.2.3", "reformat_version", "1.2.3"),
        ("DATE_RF2", "2024-01-15T10:30:00", "reformat_date", Time("2024-01-15T10:30:00", scale="utc")),
        ("OBSLABEL", "OBS_12345", "observing_label", "OBS_12345"),
        ("OBSTITLE", "Test Campaign", "observing_title", "Test Campaign"),
        ("LUTID", 7, "lut_id", 7),
        ("NEXP", 180, "number_of_exposures", 180),
        ("NEXP_PRP", 200, "exposures_per_position", 200),
        ("NEXPOBS", 400, "number_of_exposures_observation", 400),
        ("NSATPIX", 42, "number_of_saturated_pixels", 42),
        ("NSPIKES", 15, "number_of_spikes", 15),
        ("PERCENTD", 98.5, "file_percent_present", 98.5),
        ("DATAMEAN", 120.5, "data_mean", 120.5),
        ("DATARMS", 45.2, "data_rms", 45.2),
        ("DATAMEDN", 110.0, "data_median", 110.0),
        ("DATAMIN", 5.0, "data_min", 5.0),
        ("DATAMAX", 500.0, "data_max", 500.0),
        ("STEPS_AV", 0.35, "step_size_average", 0.35),
        ("STEPS_DV", 0.02, "step_size_stddev", 0.02),
        ("STEPT_AV", 18.5, "step_time_average", 18.5),
        ("STEPT_DV", 1.2, "step_time_stddev", 1.2),
        ("CADPL_AV", 15.0, "cadence_planned_average", 15.0 * u.s),
        ("CADPL_DV", 0.5, "cadence_planned_stddev", 0.5 * u.s),
        ("CADEX_DV", 0.3, "cadence_executed_stddev", 0.3 * u.s),
        ("RASTYPDX", 3, "raster_type_index", 3),
        ("RASTYPNX", 8, "raster_type_total", 8),
        ("MISSRAS", 2, "number_of_missing_raster_files", 2),
        ("MISSOBS", 5, "number_of_missing_observation_files", 5),
        ("TDMEAN1", 150.0, "window_mean", 150.0),
        ("TDRMS1", 30.0, "window_rms", 30.0),
        ("TDMEDN1", 145.0, "window_median", 145.0),
        ("TDMIN1", 10.0, "window_min", 10.0),
        ("TDMAX1", 400.0, "window_max", 400.0),
        ("TSATPX1", 3, "window_saturated_pixels", 3),
        ("TSPIKE1", 7, "window_spikes", 7),
    ],
)
def test_sgmeta_reads_one_keyword(sns_sg_file, keyword, value, name, expected):
    header = fits.getheader(sns_sg_file)
    header[keyword] = value
    result = getattr(SGMeta(header, "C II 1336"), name)

    if isinstance(expected, u.Quantity):
        assert u.isclose(result, expected)
    elif isinstance(expected, Time):
        assert (result.isot, result.scale) == (expected.isot, expected.scale)
    else:
        assert result == expected


def test_sgmeta_missing_cadence_keys(sns_sg_file):
    header = fits.getheader(sns_sg_file)
    for key in ("CADEX_AV", "CADPL_AV", "CADPL_DV", "CADEX_DV"):
        del header[key]
    meta = SGMeta(header, "Si IV 1403")
    assert meta.cadence_executed_average is None
    assert meta.cadence_planned_average is None
    assert meta.cadence_planned_stddev is None
    assert meta.cadence_executed_stddev is None
    assert meta.observer_radial_velocity is None
