import pytest

from irispy.obsid import ObservingMode


# One OBS ID for each version of the table. The docstring of ObservingMode has an example of version 36.
@pytest.mark.parametrize(
    ("obsid", "expected"),
    [
        (
            3400109162,
            (
                "Very large coarse 64-step raster 126x175 64s; 2.0 arcsec; 175x175; C II   Si IV   Mg II h/k; 8.0 s; "
                "Spatial x 2, Spectral x 2; FUV binned same as NUV; SJI cadence default; Large linelist"
            ),
        ),
        (
            3880903651,
            (
                "Small sit-and-stare 0.3x30 1s; 0.33 arcsec; 60x60; Si IV; 30.0 s; "
                "Spatial x 2, Spectral x 8; FUV spectrally rebinned x 8; SJI cadence default; Full readout"
            ),
        ),
        # 20130718_213014, a sparse/dense/sparse raster; matches IDL iris_obsid2struct
        (
            4191006128,
            (
                "Large sparse/dense/sparse raster 11x120  11.67x120  11x120  t: 33.67x120 60s; [1.   0.33 1.  ] arcsec; "
                "120x120; C II   Si IV   Mg II h/k   Mg II w s; 4.0 s; "
                "Spatial x 1, Spectral x 1; FUV binned same as NUV; SJI cadence 0.25x faster; Full readout"
            ),
        ),
        (
            4180000056,
            (
                "Large coarse raster (tight timing) 126x120 64s; 2.0 arcsec; 120x120; C II   Si IV   Mg II h/k   Mg II w; "
                "1.0 s; Spatial x 1, Spectral x 1; FUV binned same as NUV; SJI cadence 10s; Full readout"
            ),
        ),
    ],
)
def test_decoded_values(obsid, expected):
    keys = [
        "full_description",
        "raster_step",
        "sji_fov",
        "sji_passbands",
        "exposure_time",
        "binning",
        "fuv_binning",
        "sji_cadence",
        "line_list",
    ]
    decoded = ObservingMode(str(obsid))  # FITS headers store OBSID as a string
    assert "; ".join(str(decoded[key]) for key in keys) == expected
    assert decoded["obsid"] == obsid
    # Every value ends in the same column, also when a long description wraps
    assert {len(line) for line in repr(decoded).splitlines()[2:]} == {64}


@pytest.mark.parametrize(
    ("obsid", "message"),
    [
        (4204700138, "calibration and special sequences"),
        (4100000010, "does not exist"),
        (3880903650, "does not exist"),
    ],
)
def test_obsid_without_a_table_entry(obsid, message):
    with pytest.raises(ValueError, match=message):
        ObservingMode(obsid)
