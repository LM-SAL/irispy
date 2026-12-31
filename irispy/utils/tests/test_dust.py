import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import ndimage

from astropy import units as u

from irispy.io import read_sji
from irispy.tests.helpers import figure_test
from irispy.utils.dust import _local_median, calculate_dust_mask, remove_dust


def test_remove_dust_does_not_share_meta_or_coordinates(sns_sjicube_1330):
    cube = sns_sjicube_1330
    image = cube[0]
    cleaned, cleaned_image = remove_dust(cube), remove_dust(image)
    np.testing.assert_array_equal(calculate_dust_mask(cleaned), calculate_dust_mask(cube))
    np.testing.assert_array_equal(calculate_dust_mask(cleaned_image), calculate_dust_mask(image))
    assert type(cleaned) is type(cube)
    assert cleaned.data.dtype == np.float32
    cleaned.meta["note"] = "changed"
    cleaned.extra_coords.add("sequence", 0, np.arange(len(cleaned.data)) * u.one)
    cleaned_image.global_coords.add("note", "time", image.global_coords["Time (UTC)"])
    assert "note" not in cube.meta
    assert "sequence" not in tuple(cube.extra_coords.keys())
    assert "note" not in image.global_coords


@pytest.mark.parametrize(
    ("unit", "values", "expected", "window_1"),
    [(u.DN, [5, 0, 40, 120, 1600], 20, 15), (u.DN / u.s, [5, 0, 10, 15, 100], 10, 7.5)],
)
def test_remove_dust_takes_the_median_of_two_frames_on_either_side(
    sns_sjicube_1330, monkeypatch, unit, values, expected, window_1
):
    # 5, 10, 15 and 100 DN/s around the dust, in exposures of 1 to 16 s as under automatic exposure control.
    # The last frame is three away from the dust, and would raise the median of the others from 10 to 12.5 DN/s.
    monkeypatch.setattr(type(sns_sjicube_1330), "exposure_time", property(lambda _self: [1, 2, 4, 8, 16] * u.s))
    cube = sns_sjicube_1330[:5, :1, :1]
    cube = cube.to_nddata(
        data=np.reshape(values, cube.shape).astype(float),
        mask=np.zeros(cube.shape, dtype=bool),
        unit=unit,
        nddata_type=type(cube),
        extra_coords="copy",
        global_coords="copy",
    )
    dust_mask = np.zeros(cube.shape, dtype=bool)
    dust_mask[1, 0, 0] = True
    monkeypatch.setattr("irispy.utils.dust.calculate_dust_mask", lambda _cube: dust_mask)

    assert remove_dust(cube).data[1, 0, 0] == expected
    assert remove_dust(cube, temporal_window=1).data[1, 0, 0] == window_1


@figure_test
def test_remove_dust_before_after_figure(sns_sjicube_1330, monkeypatch):
    cube = sns_sjicube_1330[:4, :10, :10]
    cube.data[...] = np.array(
        [
            np.full((10, 10), 10.0),
            np.full((10, 10), 20.0),
            np.full((10, 10), 10.0),
            np.full((10, 10), 20.0),
        ]
    )
    cube.mask = np.zeros_like(cube.data, dtype=bool)
    dust_mask = np.zeros_like(cube.data, dtype=bool)
    dust_mask[1, 5, 5] = True
    cube.data[1, 5, 5] = 0.0

    monkeypatch.setattr("irispy.utils.dust.calculate_dust_mask", lambda _cube: dust_mask)
    cleaned = remove_dust(cube)

    original_frame = cube[1]
    cleaned_frame = cleaned[1]

    fig = plt.figure(figsize=(8, 4))
    fig.subplots_adjust(wspace=0.03)

    ax0 = fig.add_subplot(121, projection=original_frame.wcs)
    original_frame.plot(axes=ax0, vmin=0, vmax=20)
    ax0.set_title("Original")

    ax1 = fig.add_subplot(122, projection=cleaned_frame.wcs)
    cleaned_frame.plot(axes=ax1, vmin=0, vmax=20)
    ax1.set_title("Dust Removed")

    for ax in (ax0, ax1):
        ax.coords[0].set_ticks_visible(False)
        ax.coords[0].set_ticklabel_visible(False)
        ax.coords[1].set_ticks_visible(False)
        ax.coords[1].set_ticklabel_visible(False)

    return fig


def test_local_median_matches_generic_filter():
    rng = np.random.default_rng(0)
    frame = rng.normal(size=(30, 40))
    invalid = rng.random(frame.shape) < 0.3
    expected = ndimage.generic_filter(np.where(invalid, np.nan, frame), np.nanmedian, size=5, mode="nearest")
    rows, cols = np.nonzero(rng.random(frame.shape) < 0.5)
    np.testing.assert_array_equal(_local_median(frame, invalid, rows, cols, 5), expected[rows, cols])


def _dark_fraction(frame, where):
    """
    The share of the pixels at ``where`` darker than half their 15 by 15 neighborhood.
    """
    frame = np.asarray(frame, dtype=float)
    local = ndimage.median_filter(np.nan_to_num(frame, nan=np.nanmedian(frame)), 15)
    return float(((frame / np.maximum(local, 1)) < 0.5)[where].mean())


@pytest.mark.remote_data
@pytest.mark.parametrize("channel", ["SJI_1330", "SJI_1400", "SJI_2796", "SJI_2832"])
def test_remove_dust_repairs_the_dust_of_each_channel(channel):
    from irispy.data import sample  # NOQA: PLC0415

    cube = read_sji(str(getattr(sample, channel)))
    dust_mask = calculate_dust_mask(cube)
    cleaned = remove_dust(cube)

    core = ndimage.binary_erosion(dust_mask[0], np.ones((3, 3)))
    elsewhere = ~dust_mask[0] & np.isfinite(np.asarray(cube.data[0]))
    assert _dark_fraction(cube.data[0], core) > _dark_fraction(cube.data[0], elsewhere) + 0.2
    assert _dark_fraction(cleaned.data[0], core) < _dark_fraction(cube.data[0], elsewhere) + 0.05


@pytest.mark.parametrize("fixture", ["dust_sji_2796_file", "dust_sji_2832_file"])
def test_remove_dust_leaves_no_dust_in_unsummed_nuv_images(request, fixture):
    # iris_prep shifts each image, and the bad pixels it zeroed, by an amount that the file records
    cube = read_sji(request.getfixturevalue(fixture))
    dust_mask = calculate_dust_mask(cube)
    cleaned = remove_dust(cube)
    valid = np.isfinite(np.asarray(cube.data))
    assert _dark_fraction(cube.data[0], valid[0]) > 0.02
    for frame in range(cube.shape[0]):
        assert _dark_fraction(cube.data[frame], valid[frame] & ~dust_mask[frame]) == 0
        assert _dark_fraction(cleaned.data[frame], valid[frame]) == 0


def test_calculate_dust_mask_covers_the_dust_of_images_summed_by_8(dust_sji_2796_summed_file):
    # The center of a summed pixel lies (sum - 1) / 2 detector pixels into it; IRIS_DUSTBUSTER has it the other way
    cube = read_sji(dust_sji_2796_summed_file)
    dust_mask = calculate_dust_mask(cube)
    for frame in range(cube.shape[0]):
        valid = np.isfinite(np.asarray(cube.data[frame]))
        assert _dark_fraction(cube.data[frame], valid) > 0.01
        assert _dark_fraction(cube.data[frame], valid & ~dust_mask[frame]) == 0


@pytest.mark.parametrize("fixture", ["bursts_sji_1400_file", "dust_sji_2796_summed_file"])
def test_remove_dust_fills_specks_wider_than_the_box(request, fixture):
    # The same dust spots cover these pixels in neighboring frames.
    cube = read_sji(request.getfixturevalue(fixture))
    in_every_frame = calculate_dust_mask(cube).all(axis=0)
    cleaned = remove_dust(cube)
    assert not cleaned.mask[:, in_every_frame].any()
    for frame in range(cube.shape[0]):
        assert _dark_fraction(cube.data[frame], in_every_frame) > 0.1
        assert _dark_fraction(cleaned.data[frame], in_every_frame) == 0


def test_remove_dust_uses_the_first_box_with_valid_pixels(bursts_sji_1400_file):
    image = read_sji(bursts_sji_1400_file)[0]
    valid = ~(image.mask | calculate_dust_mask(image))
    cleaned = remove_dust(image, spatial_box=3)

    # At these pixels in one dust spot, the first usable boxes are 3, 5 and 9 pixels wide.
    for row, radius in [(319, 1), (320, 2), (324, 4)]:
        box = np.s_[row - radius : row + radius + 1, 294 - radius : 294 + radius + 1]
        assert cleaned.data[row, 294] == np.median(image.data[box][valid[box]])
        assert not cleaned.mask[row, 294]


def test_remove_dust_leaves_out_infinite_neighbors(bursts_sji_1400_file):
    # This pixel has dust in the last frame only.
    cube = read_sji(bursts_sji_1400_file)
    cube.data[0, 333, 284] = np.inf
    np.testing.assert_allclose(remove_dust(cube).data[2, 333, 284], cube.data[1, 333, 284], rtol=1e-4)
    cube.data[1, 333, 284] = np.inf
    assert not remove_dust(cube).mask[2, 333, 284]


@pytest.mark.remote_data
def test_calculate_dust_mask_follows_slicing():
    from irispy.data import sample  # NOQA: PLC0415

    cube = read_sji(str(sample.SJI_2832))
    dust_mask = calculate_dust_mask(cube)
    assert dust_mask.shape == cube.shape
    assert dust_mask.any()
    np.testing.assert_array_equal(calculate_dust_mask(cube[2:5, 30:, 40:]), dust_mask[2:5, 30:, 40:])
    np.testing.assert_array_equal(calculate_dust_mask(cube[3]), dust_mask[3])
    # A crop whose edge is next to a bad pixel still gets the dilation into it
    rows, columns = np.nonzero(dust_mask[3])
    y0, x0 = rows.min() + 1, columns.min() + 1
    np.testing.assert_array_equal(calculate_dust_mask(cube[3, y0:, x0:]), dust_mask[3, y0:, x0:])


def test_calculate_dust_mask_has_the_cube_shape(sns_sjicube_2832):
    dust_mask = calculate_dust_mask(sns_sjicube_2832)
    assert dust_mask.shape == sns_sjicube_2832.shape
    assert dust_mask.dtype == bool
    assert not dust_mask[np.isnan(np.asarray(sns_sjicube_2832.data))].any()


def test_calculate_dust_mask_rejects_other_instruments(aia_1700_file):
    with pytest.raises(ValueError, match="No bad-pixel table"):
        calculate_dust_mask(read_sji(aia_1700_file))


def test_calculate_dust_mask_rejects_reprojected_images(sns_sjicube_1330):
    reprojected = sns_sjicube_1330[0].reproject_to(sns_sjicube_1330[40].wcs)
    with pytest.raises(ValueError, match="not rebinned or reprojected"):
        calculate_dust_mask(reprojected)


def test_dust_mask_leaves_out_pixels_without_values(bursts_sji_1400_file):
    cube = read_sji(bursts_sji_1400_file)
    cube.data[calculate_dust_mask(cube)] = np.nan
    assert not calculate_dust_mask(cube).any()
