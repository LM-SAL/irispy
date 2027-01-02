import matplotlib.pyplot as plt
import numpy as np
import pytest

import asdf
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import StdDevUncertainty
from astropy.tests.helper import assert_quantity_allclose
from astropy.time import Time
from astropy.wcs import WCS

from sunpy.coordinates import Helioprojective, get_body_heliographic_stonyhurst
from sunpy.map.header_helper import make_fitswcs_header
from sunpy.map.sources import AIAMap, SOTMap

from irispy.constants import DN_UNIT, MISSING_PIXEL_VALUES, SATURATION_LIMIT
from irispy.data.test import get_test_filepath
from irispy.io.sji import _create_headers_wcs, _fill_dropped_pointing_rows, _t_obs, read_sji
from irispy.sji import AIACube, SOTCube

SJI_FILES = [
    "sns_sji_1330_file",
    "sns_sji_1400_file",
    "sns_sji_2796_file",
    "sns_sji_2832_file",
    "raster_sji_1400_file",
    "raster_sji_2796_file",
    "raster_sji_2832_file",
]


@pytest.mark.parametrize("file_fixture", SJI_FILES)
def test_read_sji(request, file_fixture):
    filename = request.getfixturevalue(file_fixture)
    cube = read_sji(filename)
    with fits.open(filename) as hdulist:
        header, data = hdulist[0].header, hdulist[0].data
        aux, columns = hdulist[1].data, hdulist[1].header

    assert str(cube)
    assert cube.shape == (header["NAXIS3"], header["NAXIS2"], header["NAXIS1"])
    assert tuple(cube.meta.data_shape) == cube.shape
    assert cube.unit == DN_UNIT[header["TDESC1"]]
    expected_mask = np.isin(data, MISSING_PIXEL_VALUES) | (data >= SATURATION_LIMIT.value)
    np.testing.assert_array_equal(cube.mask, expected_mask)
    # The times are the exposure midpoints
    times = cube.axis_world_coords("time")[0]
    expected_times = Time(header["STARTOBS"]) + (aux[:, columns["TIME"]] + aux[:, columns["EXPTIMES"]] / 2) * u.s
    assert_quantity_allclose((times[[0, -1]] - expected_times[[0, -1]]).to(u.s), 0 * u.s, atol=1 * u.us)
    assert [frame["date-obs"] for frame in cube.meta["frame headers"]] == times.isot.tolist()

    meta = cube.meta
    assert len(meta.fits_header) == len(header)
    assert_quantity_allclose(meta.wavelength_range, [header["TWMIN1"], header["TWMAX1"]] * u.AA)
    assert (meta.detector, meta.detector_band) == (header["TDET1"], "SJI")
    assert f"SJI_{meta.passband}" == header["TDESC1"]


def test_sji_summing_and_missing_frames(dust_sji_2796_summed_file):
    meta = read_sji(dust_sji_2796_summed_file)[0].meta
    assert meta.x_summing_factor == 8
    assert meta.y_summing_factor == 1
    assert meta.number_of_missing_frames == 1
    assert meta.number_of_missing_observation_files == 3


def test_read_sji_unquoted_nan():
    # Files made before June 2018 write a NaN without quotes, such as CADPL_DV = NAN (unparsable_card/overview.txt)
    filename = get_test_filepath("unparsable_card/iris_l2_20210905_001833_3620258102_SJI_1400_t000_nan_test.fits")
    meta = read_sji(filename).meta
    assert np.isnan(meta["CADPL_DV"])
    assert np.isnan(meta.cadence_planned_stddev.to_value(u.s))


def test_read_sji_fill_values():
    filename = get_test_filepath("bursts/iris_l2_20130902_163935_4000255147_SJI_1400_t000_test.fits")
    with fits.open(filename, memmap=False, do_not_scale_image_data=True) as hdulist:
        raw = hdulist[0].data.copy()
        scale, offset = hdulist[0].header["BSCALE"], hdulist[0].header["BZERO"]
    expected_mask = np.isin(raw, [-32768, -32764])
    assert np.any(raw == -32768)
    assert np.any(raw == -32764)

    cube = read_sji(filename, uncertainty=True)

    expected = raw.astype(float) * scale + offset
    expected[expected_mask] = np.nan
    clipped = expected >= SATURATION_LIMIT.value  # the clipped pixels of this flare, which keep their value
    assert clipped.any()
    np.testing.assert_array_equal(cube.mask, expected_mask | clipped)
    np.testing.assert_array_equal(cube.meta["saturated"], clipped)
    np.testing.assert_allclose(cube.data, expected)
    assert isinstance(cube.uncertainty, StdDevUncertainty)
    assert cube.uncertainty.array.shape == cube.data.shape


@pytest.mark.parametrize(("file_fixture", "photons_per_dn"), [("sns_sji_1400_file", 12), ("sns_sji_2796_file", 18)])
def test_read_sji_uncertainty(request, file_fixture, photons_per_dn):
    # Wülser et al. (2018) Table 1: 12 photons per DN in the FUV slit-jaw passbands, 18 in the NUV ones
    cube = read_sji(request.getfixturevalue(file_fixture), uncertainty=True)
    assert cube.unit.to(u.photon) == photons_per_dn
    brightest = np.unravel_index(np.nanargmax(cube.data), cube.shape)
    # Photon noise and 1.2 DN of readout noise
    photons = cube.data[brightest] * photons_per_dn
    expected = np.sqrt(photons + (1.2 * photons_per_dn) ** 2) / photons_per_dn
    assert cube.uncertainty.array[brightest] == pytest.approx(expected, rel=1e-6)


def test_read_sji_passband_without_photons_per_dn(tmp_path, sns_sji_1400_file):
    # SJI_5000W and SJI_1600W have no published photons per DN
    filename = tmp_path / "sji_5000w.fits"
    with fits.open(sns_sji_1400_file, memmap=False) as hdulist:
        hdulist[0].header["TDESC1"] = "SJI_5000W"
        hdulist.writeto(filename)
    assert read_sji(filename).unit == u.DN
    with pytest.raises(ValueError, match="SJI_5000W"):
        read_sji(filename, uncertainty=True)


@pytest.fixture
def dropped_sji_file():
    return get_test_filepath("data_gap/iris_l2_20150622_212524_3620104038_SJI_2832_t000_test.fits")


def test_read_sji_dropped_pointing_rows(dropped_sji_file):
    cube = read_sji(dropped_sji_file)
    assert cube.mask[2:5].all()
    with fits.open(dropped_sji_file) as hdul:
        aux = hdul[1]
        for coord, key in (("CRVAL1", "XCENIX"), ("CRVAL2", "YCENIX")):
            expected = aux.data[[1, 5], aux.header[key]].mean()
            for header in cube.meta["frame headers"][2:5]:
                np.testing.assert_allclose(header[coord], expected)


def test_read_sji_trailing_pointing_gap():
    filename = get_test_filepath("data_gap/iris_l2_20260607_044440_3893010094_SJI_1330_t000_test.fits")
    cube = read_sji(filename)
    assert cube.mask[-4:].all()
    assert np.isnan(cube.data[-4:]).all()
    # The last four frames have no later pointing to interpolate from.
    center = cube.meta["exposure FOV center"]
    for angle in (center.Tx, center.Ty):
        assert_quantity_allclose(angle[-4:], angle[-6:-4].mean(), atol=1e-6 * u.arcsec)


def test_apply_exposure_time_correction_dropped_frames(dropped_sji_file):
    cube = read_sji(dropped_sji_file)
    dropped = cube.exposure_time == 0
    assert dropped.any()

    corrected = cube.apply_exposure_time_correction()
    assert np.isnan(corrected.data[dropped]).all()
    np.testing.assert_array_equal(corrected.mask, cube.mask)
    expected = cube.data[~dropped] / cube.exposure_time[~dropped].value[:, None, None]
    np.testing.assert_allclose(corrected.data[~dropped], expected)


def test_rebin_dropped_frame(dropped_sji_file):
    pair = read_sji(dropped_sji_file, uncertainty=True)[4:6]
    assert pair.exposure_time[0] == 0 * u.s < pair.exposure_time[1]
    with pytest.raises(ValueError, match="frame"):
        pair.rebin((-1, 1, 1))
    with pytest.raises(ValueError, match="frame"):
        pair[:, 10, 10].rebin((2,))
    missing = pair[0, :, :8].rebin((1, 2))
    assert missing.mask.all()
    assert np.isnan(missing.data).all()
    assert np.isnan(missing.uncertainty.array).all()


# The pixels of the SOT SP map are not square, so its PC matrix must be scaled by rows
@pytest.mark.parametrize("file", ["sns_sji_1400_file", "aia_1700_file", "sot_fg_file", "sot_sp_file"])
def test_sji_gwcs_pointing(request, file):
    # CRVAL is at the 1-based FITS CRPIX, that is, the 0-based pixel CRPIX - 1
    file = request.getfixturevalue(file)
    cube = read_sji(file)
    with fits.open(file) as hdulist:
        # The auxiliary table of a one-frame file is one row
        header, aux, columns = hdulist[0].header, np.atleast_2d(hdulist[1].data), hdulist[1].header
    n_frames, ny, nx = cube.data.shape
    assert cube.wcs.array_shape == cube.data.shape
    # Rasters and mosaics use the same names. Each lookup table of the direction has a name too.
    assert cube.wcs.world_axis_names[:2] == ("Longitude", "Latitude")
    assert cube.wcs.low_level_wcs.forward_transform["per_x_0"].lookup_table.shape == (n_frames + 2,)
    x = np.array([0, nx - 1, 0, nx - 1, (nx - 1) / 2])
    y = np.array([0, 0, ny - 1, ny - 1, (ny - 1) / 2])
    for frame in (0, n_frames - 1):
        fits_wcs = WCS(naxis=2)
        fits_wcs.wcs.ctype = ["HPLN-TAN", "HPLT-TAN"]
        fits_wcs.wcs.cunit = ["arcsec", "arcsec"]
        fits_wcs.wcs.crpix = [header["CRPIX1"], header["CRPIX2"]]
        fits_wcs.wcs.cdelt = [header["CDELT1"], header["CDELT2"]]
        fits_wcs.wcs.crval = [aux[frame, columns["XCENIX"]], aux[frame, columns["YCENIX"]]]
        fits_wcs.wcs.pc = [
            [aux[frame, columns["PC1_1IX"]], aux[frame, columns["PC1_2IX"]]],
            [aux[frame, columns["PC2_1IX"]], aux[frame, columns["PC2_2IX"]]],
        ]
        expected = fits_wcs.pixel_to_world(x, y)
        sky = cube.wcs.pixel_to_world(x, y, np.full_like(x, frame))[0]
        assert_quantity_allclose(sky.Tx, expected.Tx, atol=1e-6 * u.arcsec)
        assert_quantity_allclose(sky.Ty, expected.Ty, atol=1e-6 * u.arcsec)


def test_read_sji_exposure_metadata(sns_sji_1400_file):
    cube = read_sji(sns_sji_1400_file)
    with fits.open(sns_sji_1400_file) as hdulist:
        aux, columns = hdulist[1].data, hdulist[1].header
    expected = {
        "exposure time": aux[:, columns["EXPTIMES"]] * u.s,
        "observer radial velocity": aux[:, columns["OBS_VRIX"]] * u.m / u.s,
        "orbital phase": aux[:, columns["OPHASEIX"]],
        "image shift flag": aux[:, columns["POFFFSJI"]],
        "image x shift": aux[:, columns["POFFXSJI"]] * u.pix,
        "image y shift": aux[:, columns["POFFYSJI"]] * u.pix,
        "PZT x offset": aux[:, columns["PZTX"]] * u.arcsec,
        "PZT y offset": aux[:, columns["PZTY"]] * u.arcsec,
        # FITS slit positions start at one and cube pixels start at zero.
        "slit x position": (aux[:, columns["SLTPX1IX"]] - 1) * u.pix,
        "slit y position": (aux[:, columns["SLTPX2IX"]] - 1) * u.pix,
    }
    assert set(cube.meta.axes) == {*expected, "exposure FOV center"}
    assert cube.extra_coords.is_empty
    frame, frames = cube[3, :20], cube[2:5]
    for name, values in expected.items():
        assert_quantity_allclose(cube.meta[name], values, rtol=0, err_msg=name)
        assert frame.meta[name] == frames.meta[name][1] == cube.meta[name][3]
    # The pointing is the sky position of the reference pixel
    x, y = cube.meta["CRPIX1"] - 1, cube.meta["CRPIX2"] - 1
    sky = cube.wcs.pixel_to_world(x, y, np.arange(cube.shape[0]))[0]
    assert sky.separation(cube.meta["exposure FOV center"]).max() < 1e-6 * u.arcsec


def test_read_sji_leap_second(tmp_path, dust_sji_2796_file):
    # The times of three 2796 Å images of 20150630_235415_3630104144, which ran over the leap second at the end of
    # June 2015, with the exposure time rounded to 2 s. The expected midpoints are from the names of the Level 1 files.
    with fits.open(dust_sji_2796_file) as hdulist:
        hdulist[0].header["STARTOBS"] = "2015-06-30T23:54:15.450"
        aux, columns = hdulist[1].data, hdulist[1].header
        aux[:, columns["TIME"]] = [332.22, 343.57, 356.32]
        aux[:, columns["EXPTIMES"]] = 2
        hdulist.writeto(tmp_path / "leap_second.fits")
    cube = read_sji(tmp_path / "leap_second.fits")
    midpoints = ["2015-06-30T23:59:48.670", "2015-07-01T00:00:00.020", "2015-07-01T00:00:12.770"]
    assert cube.time.isot.tolist() == midpoints
    assert [header["date-obs"] for header in cube.meta["frame headers"]] == midpoints


def test_read_aia_cube(aia_1700_file):
    # Three frames of the AIA 1700 Å cube that the IRIS team co-aligned with OBS 3620106076
    with fits.open(aia_1700_file) as hdulist:
        data, start = hdulist[0].data, Time(hdulist[0].header["STARTOBS"])
        aux, columns = hdulist[1].data, hdulist[1].header
    aia = read_sji(aia_1700_file)
    middle = aux[:, columns["TIME"]] + aux[:, columns["EXPTIMES"]] / 2
    np.testing.assert_allclose((aia.time - start).to_value(u.s), middle, atol=1e-3)
    assert aia.meta.instrument == "AIA_3"
    assert isinstance(aia, AIACube)
    assert "AIACube" in str(aia)
    assert aia.unit == u.DN
    assert aia.meta.automatic_exposure_control_enabled is None
    # These header fields are blank
    assert aia.meta.observatory is aia.meta.data_unit is aia.meta.data_status is None
    assert aia.meta.mostly_in_saa is None
    assert aia.meta.high_latitude_zone_code is None
    assert aia.meta.wavelength_range is None
    assert "3620106076" in str(aia.meta)
    assert aia.meta.cadence_executed_average is None
    # The file has zeros in place of a slit position and a velocity
    assert set(aia.meta.axes) == {"exposure time", "exposure FOV center"}
    assert_quantity_allclose(aia.meta["exposure FOV center"].Tx, aux[:, columns["XCENIX"]] * u.arcsec)
    assert_quantity_allclose(aia.meta["exposure FOV center"].Ty, aux[:, columns["YCENIX"]] * u.arcsec)
    assert aia.meta.observer_radial_velocity is None
    np.testing.assert_array_equal(aia.data, data)
    assert not aia.mask.any()
    # The frame headers name the instrument, so sunpy makes an AIAMap
    aia_map = aia.to_maps()[1]
    assert isinstance(aia_map, AIAMap)
    assert aia_map.date.isot == aia.time[1].isot
    assert aia_map.wavelength == 1700 * u.angstrom
    assert aia_map.exposure_time == aux[1, columns["EXPTIMES"]] * u.s
    assert_quantity_allclose(aia_map.reference_coordinate.Tx, aux[1, columns["XCENIX"]] * u.arcsec)
    assert_quantity_allclose(aia_map.reference_coordinate.Ty, aux[1, columns["YCENIX"]] * u.arcsec)
    np.testing.assert_array_equal(aia_map.data, data[1])


@pytest.fixture
def aia_gap_file():
    return get_test_filepath("aia/aia_l2_20140917_050324_3860356063_1600_test.fits")


@pytest.mark.parametrize("lazy", [False, True])
def test_read_aia_missing_pixels(aia_gap_file, lazy):
    raw = fits.getdata(aia_gap_file)
    # A single -199 pixel, a complete frame, and a dropped frame filled with -200.
    np.testing.assert_array_equal(raw[:, 8, 8], [-199, 2, -200])
    aia = read_sji(aia_gap_file, lazy=lazy)
    data, mask = np.asarray(aia.data), np.asarray(aia.mask)
    assert data.dtype == np.float32
    np.testing.assert_array_equal(mask, np.isin(raw, (-200, -199)))
    np.testing.assert_array_equal(np.isnan(data), mask)
    np.testing.assert_array_equal(data[~mask], raw[~mask])


def test_plot_map_of_dropped_aia_frame(aia_gap_file):
    aia = read_sji(aia_gap_file)[1:]
    assert aia.mask[1].all()
    for aia_map in aia.to_maps():
        aia_map.plot()
        plt.gcf().canvas.draw()
        plt.close()


def test_sji_gwcs_round_trip(sns_sjicube_1400):
    cube = sns_sjicube_1400
    assert np.isfinite(cube.axis_world_coords("time", pixel_corners=True)[0].jd).all()
    for index in ((0, 5, 3), (cube.shape[0] - 1, 39, 36)):
        assert cube.wcs.world_to_array_index(*cube.wcs.array_index_to_world(*index)) == index


def test_sji_gwcs_between_frames_and_asdf(sns_sjicube_1400, tmp_path):
    wcs = sns_sjicube_1400.wcs
    frames = np.array([3.0, 3.5, 4.0])
    world = np.array(wcs.pixel_to_world_values(5.0, 7.0, frames))
    # Halfway between two frames is halfway between their sky positions and times
    np.testing.assert_allclose(world[:, 1], (world[:, 0] + world[:, 2]) / 2, rtol=1e-9)
    # The low-level longitude is the Tx of the sky position, not an angle from 0 to 360 degrees
    np.testing.assert_allclose(world[0, 0], wcs.pixel_to_world(5.0, 7.0, 3.0)[0].Tx.to_value(u.arcsec), rtol=1e-10)
    assert world[0, 0] < 0
    asdf.AsdfFile({"wcs": wcs}).write_to(tmp_path / "wcs.asdf")
    with asdf.open(tmp_path / "wcs.asdf") as asdf_file:
        saved = asdf_file["wcs"]
        np.testing.assert_array_equal(saved.pixel_to_world_values(5.0, 7.0, frames), world)
        np.testing.assert_allclose(saved.world_to_pixel_values(*world[:, ::2]), [[5.0] * 2, [7.0] * 2, frames[::2]])


def test_frame_wcs_headers(sns_sji_1400_file):
    # The reader makes all headers from one template. Each must equal a header made for its frame alone.
    with fits.open(sns_sji_1400_file) as hdulist:
        hdulist.verify("silentfix")
        t_obs = _t_obs(hdulist)
        _fill_dropped_pointing_rows(hdulist)
        headers = _create_headers_wcs(hdulist, t_obs)
        aux = hdulist[1]
        for i in (1, len(headers) - 1):
            pointing = Helioprojective(
                aux.data[i, aux.header["XCENIX"]] * u.arcsec,
                aux.data[i, aux.header["YCENIX"]] * u.arcsec,
                observer=get_body_heliographic_stonyhurst("Earth", t_obs[i].isot),
                obstime=t_obs[i],
            )
            pc = [aux.data[i, aux.header[key]] for key in ("PC1_1IX", "PC1_2IX", "PC2_1IX", "PC2_2IX")]
            expected = make_fitswcs_header(
                data=hdulist[0].data[i].shape,
                coordinate=pointing,
                reference_pixel=[hdulist[0].header["CRPIX1"] - 1, hdulist[0].header["CRPIX2"] - 1] * u.pixel,
                scale=[hdulist[0].header["CDELT1"], hdulist[0].header["CDELT2"]] * u.arcsec / u.pixel,
                rotation_matrix=np.asanyarray([[pc[0], pc[1]], [pc[2], pc[3]]]),
                instrument=hdulist[0].header["INSTRUME"],
                telescope=hdulist[0].header["TELESCOP"],
                wavelength=int(hdulist[0].header["TWAVE1"]) * u.AA,
                exposure=aux.data[i, aux.header["EXPTIMES"]] * u.second,
            )
            expected["twave1"] = hdulist[0].header["TWAVE1"]
            assert dict(headers[i]) == dict(expected)


@pytest.mark.parametrize(
    ("kind", "unit", "date"),
    [
        ("FG", u.DN, "2015-08-30T10:04:31.477"),
        ("MG", u.dimensionless_unscaled, "2016-01-08T19:04:35.322"),
        # The SOT-SP maps give SolarSoft dates, "8-Jan-2016 19:13:48.658"
        ("SP", u.G, "2016-01-08T19:13:48.658"),
    ],
    ids=["FG", "MG", "SP"],
)
def test_read_sot_cube_and_to_maps(kind, unit, date, request):
    filename = request.getfixturevalue(f"sot_{kind.lower()}_file")
    cube = read_sji(filename)
    with fits.open(filename) as hdulist:
        header, raw = hdulist[0].header, hdulist[0].data
        aux, columns = np.atleast_2d(hdulist[1].data), hdulist[1].header

    assert isinstance(cube, SOTCube)
    assert cube.unit == unit
    # NaN marks missing pixels
    np.testing.assert_array_equal(cube.data, raw)
    np.testing.assert_array_equal(cube.mask, np.isnan(raw))
    assert np.isnan(raw).any() == (kind != "MG")
    assert cube.meta.date_start.isot == date
    center, first = (view.meta["exposure FOV center"] for view in (cube, cube[0]))
    assert_quantity_allclose(center.Tx, aux[:, columns["XCENIX"]] * u.arcsec)
    assert_quantity_allclose(center.Ty, aux[:, columns["YCENIX"]] * u.arcsec)
    assert first.isscalar
    assert first == center[0]
    assert cube[:1].meta["exposure FOV center"].shape == (1,)
    # DSUN_OBS and TWAVE1 are 0, so the solar distance and wavelength are missing
    assert cube.meta.distance_to_sun is None
    assert cube.meta.sun_angular_radius is None
    assert cube.meta.rest_wavelength is None
    # mu needs only the pointing and the date
    assert 0 < cube.meta.mu < 1
    times = Time(header["STARTOBS"]) + (aux[:, columns["TIME"]] + aux[:, columns["EXPTIMES"]] / 2) * u.s
    assert_quantity_allclose((cube.axis_world_coords("time")[0] - times).to(u.s), 0 * u.s, atol=1 * u.us)

    # A slice of one frame keeps the time axis and gives a sequence of one map.
    last = cube[-1:]
    assert "SOTCube" in str(last)
    (sot_map,) = last.to_maps()
    # sunpy recognizes only the instrument name of the magnetogram, SOT/NB.
    assert isinstance(sot_map, SOTMap) == (kind == "MG")
    assert sot_map.unit == unit
    assert sot_map.wcs.wcs.ctype[0] == header["CTYPE1"]
    assert sot_map.instrument == header["INSTRUME"]
    assert sot_map.observatory.upper() == header["TELESCOP"]
    assert sot_map.exposure_time == aux[-1, columns["EXPTIMES"]] * u.s
    assert sot_map.meta["TWAVE1"] == header["TWAVE1"]
    assert sot_map.date.utc.isot == cube.time[-1].utc.isot
    # The SOT files use TWAVE1 = 0 for an unspecified wavelength.
    assert sot_map.wavelength is None


def test_read_sot_magnetic_values(sot_sp_file):
    # The field extends below the IRIS fill values. Only NaNs are missing.
    raw = fits.getdata(sot_sp_file)
    cube = read_sji(sot_sp_file, lazy=True)
    negative = raw < min(MISSING_PIXEL_VALUES)
    assert negative.any()
    np.testing.assert_array_equal(np.asarray(cube.data)[negative], raw[negative])
    np.testing.assert_array_equal(np.asarray(cube.mask), np.isnan(raw))


def test_crop_time_outside_cube(sns_sjicube_1400):
    cube = sns_sjicube_1400
    lower, upper = cube.wcs.pixel_to_world(5, 5, 0), cube.wcs.pixel_to_world(20, 15, cube.data.shape[0] - 1)
    inside = cube.crop(lower, upper).data.shape
    assert inside[0] == cube.data.shape[0]
    assert cube.crop(lower, [upper[0], upper[1] + 1 * u.hour]).data.shape == inside
    assert cube.crop([lower[0], lower[1] - 1 * u.hour], upper).data.shape == inside
    # As with a FITS WCS, a time after the last frame gives a frame index beyond the cube
    assert cube.wcs.world_to_pixel(upper[0], upper[1] + 1 * u.hour)[2] > cube.data.shape[0]


def test_celestial_frame_off_limb(raster_sji_1400_file):
    # sunpy needs a distance to transform a position off the limb, so celestial_frame must be the frame of the gWCS.
    cube = read_sji(raster_sji_1400_file)
    (lower, first_time), (upper, last_time) = cube.wcs.pixel_to_world(0, 10, 0), cube.wcs.pixel_to_world(10, 108, 1)
    assert upper.Ty > 1000 * u.arcsec
    lower, upper = (SkyCoord(sky.Tx, sky.Ty, frame=cube.celestial_frame) for sky in (lower, upper))
    np.testing.assert_allclose(cube.wcs.world_to_pixel(upper, last_time), (10, 108, 1), atol=1e-6)
    assert cube.crop([lower, first_time], [upper, last_time]).data.shape == (2, 99, 11)


def test_read_sji_without_pointing(dropped_sji_file, tmp_path):
    # Keep just the three dropped exposures. Their pointing matrices have no inverse.
    with fits.open(dropped_sji_file, memmap=False) as hdul:
        for hdu in hdul:
            hdu.data = hdu.data[2:5]
        hdul[0].header["NEXP"] = 3
        hdul.writeto(tmp_path / "no_pointing.fits")
    cube = read_sji(tmp_path / "no_pointing.fits")
    assert cube.mask.all()
    longitude, latitude, seconds = cube.wcs.pixel_to_world_values(5, 5, 1)
    assert np.isnan(longitude)
    assert np.isnan(latitude)
    assert seconds > 0


def test_world_to_pixel_single_frame(sot_sp_file):
    # A lookup table with a single time has no inverse.
    cube = read_sji(sot_sp_file)
    assert cube.data.shape[0] == 1
    pixel = (5.0, 7.0, 0.0)
    np.testing.assert_allclose(
        cube.wcs.world_to_pixel_values(*cube.wcs.pixel_to_world_values(*pixel)), pixel, atol=1e-9
    )
    lower, upper = cube[0].wcs.pixel_to_world(5, 7), cube[0].wcs.pixel_to_world(40, 42)
    assert cube[0].crop(lower, upper).data.shape == (36, 36)
