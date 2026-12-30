from pathlib import Path
from datetime import UTC, datetime

import matplotlib.pyplot as plt
import numpy as np
import numpy.testing as np_test
import pytest
import scipy.io

import astropy.units as u
from astropy.time import Time

from sunpy.time import parse_time

from irispy.data.test import ROOTDIR, get_test_filepath
from irispy.tests.helpers import figure_test
from irispy.utils.response import _fit_xput_lite, get_interpolated_effective_area, get_latest_response


@pytest.mark.parametrize(
    ("observation_time", "idl_output"),
    [
        ("2025-08-25T20:44:06.066", "fit_iris_xput_output.sav"),
        # IDL 9.2 fit_iris_xput with the same coefficients, in an interval before the last one
        ("2013-10-22T21:00", "fit_iris_xput_output_20131022.sav"),
        # In the gap between two calibration intervals; see make_fit_iris_xput_output.pro
        ("2020-11-15T00:00", "fit_iris_xput_output_20201115.sav"),
    ],
)
def test_fit_xput_lite_idl(observation_time, idl_output):
    fit_xput_idl_inputs = scipy.io.readsav(get_test_filepath("fit_iris_xput_input.sav"), python_dict=True)
    fit_xput_idl_outputs = scipy.io.readsav(get_test_filepath(idl_output), python_dict=True)

    time_cal_coeffs = fit_xput_idl_inputs["cftime"]
    cal_coeffs = fit_xput_idl_inputs["coeffs_fuv"]
    iris_fit_expected = fit_xput_idl_outputs["rr"]

    test_time = parse_time(observation_time)
    time_cal_coeffs_astropy = Time(time_cal_coeffs, format="utime")

    # Test each coefficient set
    for i in range(3):
        iris_fit = _fit_xput_lite(test_time, time_cal_coeffs_astropy, cal_coeffs[i, :, :])
        np_test.assert_almost_equal(
            iris_fit,
            iris_fit_expected[i, 0],
        )


@pytest.fixture
def old_iris_response_data():
    raw_response_data = scipy.io.readsav(Path(ROOTDIR) / "iris_sra_c_20161022.geny", python_dict=True)
    return {name: raw_response_data["p0"][name][0] for name in raw_response_data["p0"].dtype.names}


@pytest.mark.parametrize(
    ("coeff_index", "expected_value"),
    [
        (0, 0.79865301),
        (1, 2.2495413),
        (2, 2.2495413),
    ],
)
def test_fit_iris_xput_lite_old_fuv(old_iris_response_data, coeff_index, expected_value):
    test_time_obs = parse_time("2013-09-03")
    time_cal_coeffs = parse_time(old_iris_response_data.get("C_F_TIME"), format="utime")
    cal_coeffs = old_iris_response_data.get("COEFFS_FUV")[coeff_index, :, :]
    result = _fit_xput_lite(test_time_obs, time_cal_coeffs, cal_coeffs)
    np_test.assert_almost_equal(result, expected_value, decimal=6)


@pytest.mark.parametrize(
    ("coeff_index", "expected_value"),
    [
        (0, 0.23529011),
        (1, 0.25203046),
        (2, 0.25265095),
        (3, 0.253833),
    ],
)
def test_fit_iris_xput_lite_old_nuv(old_iris_response_data, coeff_index, expected_value):
    test_time_obs = parse_time("2013-09-03")
    time_cal_coeffs = parse_time(old_iris_response_data.get("C_N_TIME"), format="utime")
    cal_coeffs = old_iris_response_data.get("COEFFS_NUV")[coeff_index, :, :]
    result = _fit_xput_lite(test_time_obs, time_cal_coeffs, cal_coeffs)
    np_test.assert_almost_equal(result, expected_value, decimal=6)


def test_get_latest_response_to_idl(idl_response):
    iris_response = get_latest_response(parse_time("2025-08-05T22:25:04.723"))

    np_test.assert_equal(iris_response["VERSION"], int(idl_response["VERSION"]))
    np_test.assert_equal(iris_response["DATE_OBS"], idl_response["DATE_OBS"].decode())
    np_test.assert_equal(iris_response["LAMBDA"].to_value(u.nm), idl_response["LAMBDA"])
    for key in ("AREA_SG", "AREA_SJI"):
        np_test.assert_almost_equal(iris_response[key].to_value(u.cm**2), idl_response[key], decimal=4, err_msg=key)


def test_get_latest_response_returns_independent_results():
    first = get_latest_response("2014-03-29")
    first["LAMBDA"][0] = np.nan * u.nm
    first["ELEMENTS"].trans[0] = None

    second = get_latest_response("2014-03-29")
    assert np.isfinite(second["LAMBDA"][0])
    assert not second["COEFFS_FUV"].flags.writeable
    assert not second["ELEMENTS"].trans[0].flags.writeable


def test_get_latest_response_datetime_input():
    assert get_latest_response(datetime(2014, 1, 1, tzinfo=UTC))["DATE_OBS"] == "2014-01-01T00:00:00.000"


@pytest.mark.parametrize("observation_time", [Time(["2014-01-01"]), ["2014-01-01", "2024-01-01"]])
def test_get_latest_response_rejects_several_times(observation_time):
    with pytest.raises(ValueError, match="observation_time must be a single time"):
        get_latest_response(observation_time)


def test_get_latest_response_requires_explicit_time():
    with pytest.raises(ValueError, match="observation_time"):
        get_latest_response(None)
    assert abs(Time(get_latest_response("now")["DATE_OBS"]) - Time.now()) < 1 * u.min


@pytest.mark.filterwarnings("ignore:.*dubious year")  # Past ERFA's leap-second table
def test_get_latest_response_end_of_calibration():
    # The last calibration interval ends at 2049-12-31T00:00. IDL 9.2 iris_get_response gives these
    # largest FUV, NUV SG and four SJI areas then, and zero areas a second later.
    at_end = get_latest_response("2049-12-31T00:00")
    np_test.assert_almost_equal(at_end["AREA_SG"].max(axis=1).to_value(u.cm**2), [0.3410465, 0.1108608], decimal=4)
    np_test.assert_almost_equal(
        at_end["AREA_SJI"].max(axis=1).to_value(u.cm**2), [0.0121178, 0.0264849, 0.0020466, 0.0021704]
    )
    after = get_latest_response("2049-12-31T00:00:01")
    assert not after["AREA_SG"].value.any()
    assert not after["AREA_SJI"].value.any()


def test_get_interpolated_effective_area_uncovered_wavelengths_are_nan():
    # Wavelengths outside the spectral ranges covered by the response file
    # (including the gap between the two FUV CCDs) must come back as NaN
    # instead of zero/near-zero values that blow up the calibration.
    iris_response = get_latest_response(parse_time("2025-08-05T22:25:04.723"))
    # 1385 Å is in the FUV1/FUV2 gap; 1394 Å and 2796 Å are covered.
    fuv_area = get_interpolated_effective_area(
        iris_response,
        detector_type="FUV",
        obs_wavelength=[1385, 1394] * u.Angstrom,
    )
    assert np.isnan(fuv_area[0])
    assert fuv_area[1] > 0 * u.cm**2
    nuv_area = get_interpolated_effective_area(
        iris_response,
        detector_type="NUV",
        obs_wavelength=[2796] * u.Angstrom,
    )
    assert nuv_area[0] > 0 * u.cm**2


def test_get_interpolated_effective_area_rejects_other_detectors():
    iris_response = get_latest_response("2025-08-05")
    with pytest.raises(ValueError, match="detector_type must be 'FUV' or 'NUV', not 'SJI'"):
        get_interpolated_effective_area(iris_response, "SJI", [1394, 1403] * u.AA)


@figure_test
def test_plot_get_interpolated_effective_area():
    start_obs = parse_time("2025-08-05T22:25:04.723")
    iris_response = get_latest_response(start_obs)
    obs_wavelength = np.linspace(1400.5, 1404.9915000926703, num=692, endpoint=True) * u.Angstrom
    effective_area = get_interpolated_effective_area(
        iris_response,
        detector_type="FUV",
        obs_wavelength=obs_wavelength,
    )
    assert effective_area.shape == obs_wavelength.shape
    assert effective_area.unit.is_equivalent(u.cm**2)
    fig, ax = plt.subplots()
    ax.plot(obs_wavelength.to(u.nm), effective_area)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Effective Area (cm^2)")
    ax.set_title("Interpolated Effective Area")
    ax.grid()
    return fig
