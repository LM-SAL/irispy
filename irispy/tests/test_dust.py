import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import ndimage

from astropy import units as u

from irispy.dust import _local_median, calculate_dust_mask, remove_dust
from irispy.io import read_sji
from irispy.tests.helpers import figure_test


def test_remove_dust_keeps_masked_pixels(clipped_sji_file):
    cube = read_sji(clipped_sji_file)
    # The same dust spot crosses a user exclusion, a valid pixel and a clipped pair.
    cube.mask[0, 16, 16] = True
    assert cube.meta["saturated"][2, 16, 16:18].all()
    assert calculate_dust_mask(cube)[:3, 16, 16:18].all()
    cleaned = remove_dust(cube)
    assert cleaned.mask[cube.mask].all()
    np.testing.assert_array_equal(cleaned.data[cube.mask], cube.data[cube.mask])
    assert cleaned.data[0, 16, 17] != cube.data[0, 16, 17]


def test_remove_dust_independent_copy(sns_sjicube_1330):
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


@pytest.mark.parametrize("per_second", [False, True])
def test_remove_dust_max_frame_distance(clipped_sji_file, per_second):
    cube = read_sji(clipped_sji_file)
    # Only the last frame has a usable measurement at this pixel.
    expected = cube.data[4, 16, 18] / cube.exposure_time[4].value
    if per_second:
        cube = cube.apply_exposure_time_correction()
    else:
        expected *= cube.exposure_time[2].value
    local = remove_dust(cube, max_frame_distance=1, spatial_box=1)
    assert local.mask[2, 16, 18]
    assert local.data[2, 16, 18] == cube.data[2, 16, 18]
    repaired = remove_dust(cube, spatial_box=1)
    assert not repaired.mask[2, 16, 18]
    assert repaired.data[2, 16, 18] == pytest.approx(expected, rel=1e-7)


def test_remove_dust_temporal_median(dust_sji_2796_file):
    cube = read_sji(dust_sji_2796_file)
    np.testing.assert_array_equal(calculate_dust_mask(cube)[:, 10, 87], [False, True, False])
    rates = cube.data[:, 10, 87] / cube.exposure_time
    expected = np.median(rates[[0, 2]]) * cube.exposure_time[1]
    assert remove_dust(cube).data[1, 10, 87] == pytest.approx(expected.value)


@figure_test
def test_remove_dust_before_after_figure(dust_sji_2796_file):
    cube = read_sji(dust_sji_2796_file)
    images = cube[1], remove_dust(cube)[1]
    fig = plt.figure(figsize=(9, 4), layout="constrained")
    for index, (image, title) in enumerate(zip(images, ("Original", "Dust removed"), strict=True), start=1):
        region = image[:, 65:110]
        ax = fig.add_subplot(1, 2, index, projection=region.wcs)
        region.plot(axes=ax, vmin=0, vmax=180)
        ax.set_title(title)
    return fig


def test_local_median(dust_sji_2796_file):
    cube = read_sji(dust_sji_2796_file)
    frame = cube.data[0]
    invalid = cube.mask[0] | calculate_dust_mask(cube)[0] | ~np.isfinite(frame)
    # A 9-pixel box reaches past the dust spot on the left of the frame.
    spot = np.where(invalid, np.nan, frame)[:, :60]
    expected = ndimage.generic_filter(spot, np.nanmedian, size=9, mode="nearest")
    rows, cols = np.nonzero(invalid[:, :60])
    np.testing.assert_array_equal(_local_median(frame, invalid, rows, cols, 9), expected[rows, cols])

    # Columns 132 onward are missing. Only the fourth box (17 pixels wide) reaches valid data.
    box = np.s_[14:31, 129:146]
    assert _local_median(frame, invalid, np.array([22]), np.array([137]), 3) == np.median(frame[box][~invalid[box]])


def _dark_fraction(frame, where):
    """
    Return the fraction of the pixels at ``where`` that are darker than half the median
    of the 15 by 15 pixels around them.
    """
    frame = np.asarray(frame, dtype=float)
    local = ndimage.median_filter(np.nan_to_num(frame, nan=np.nanmedian(frame)), 15)
    return float(((frame / np.maximum(local, 1)) < 0.5)[where].mean())


@pytest.mark.remote_data
@pytest.mark.parametrize("channel", ["SJI_1330", "SJI_1400", "SJI_2796", "SJI_2832"])
def test_remove_dust_sample_images(channel):
    from irispy.data import sample  # NOQA: PLC0415

    cube = read_sji(str(getattr(sample, channel)))
    dust_mask = calculate_dust_mask(cube)
    cleaned = remove_dust(cube)

    core = ndimage.binary_erosion(dust_mask[0], np.ones((3, 3)))
    elsewhere = ~dust_mask[0] & np.isfinite(np.asarray(cube.data[0]))
    assert _dark_fraction(cube.data[0], core) > _dark_fraction(cube.data[0], elsewhere) + 0.2
    assert _dark_fraction(cleaned.data[0], core) < _dark_fraction(cube.data[0], elsewhere) + 0.05


@pytest.mark.parametrize("fixture", ["dust_sji_2796_file", "dust_sji_2832_file"])
def test_remove_dust_unsummed_nuv(request, fixture):
    # iris_prep sets the bad pixels to zero and then shifts each image. The file records the shift.
    cube = read_sji(request.getfixturevalue(fixture))
    dust_mask = calculate_dust_mask(cube)
    cleaned = remove_dust(cube)
    valid = np.isfinite(np.asarray(cube.data))
    assert _dark_fraction(cube.data[0], valid[0]) > 0.02
    for frame in range(cube.shape[0]):
        assert _dark_fraction(cube.data[frame], valid[frame] & ~dust_mask[frame]) == 0
        assert _dark_fraction(cleaned.data[frame], valid[frame]) == 0


def test_calculate_dust_mask_summed_by_8(dust_sji_2796_summed_file):
    # The center of a summed pixel is at (sum - 1) / 2 detector pixels. IRIS_DUSTBUSTER shifts it the other way.
    cube = read_sji(dust_sji_2796_summed_file)
    dust_mask = calculate_dust_mask(cube)
    for frame in range(cube.shape[0]):
        valid = np.isfinite(np.asarray(cube.data[frame]))
        assert _dark_fraction(cube.data[frame], valid) > 0.01
        assert _dark_fraction(cube.data[frame], valid & ~dust_mask[frame]) == 0


@pytest.mark.parametrize("fixture", ["bursts_sji_1400_file", "dust_sji_2796_summed_file"])
def test_remove_dust_wide_spots(request, fixture):
    # The same dust spots cover these pixels in neighboring frames.
    cube = read_sji(request.getfixturevalue(fixture))
    in_every_frame = calculate_dust_mask(cube).all(axis=0)
    cleaned = remove_dust(cube)
    assert not cleaned.mask[:, in_every_frame].any()
    for frame in range(cube.shape[0]):
        assert _dark_fraction(cube.data[frame], in_every_frame) > 0.1
        assert _dark_fraction(cleaned.data[frame], in_every_frame) == 0


def test_remove_dust_spatial_box(bursts_sji_1400_file):
    image = read_sji(bursts_sji_1400_file)[0]
    valid = ~(image.mask | calculate_dust_mask(image))
    cleaned = remove_dust(image)

    # At these pixels in one dust spot, the first usable boxes are 3, 5 and 9 pixels wide.
    for row, radius in [(319, 1), (320, 2), (324, 4)]:
        box = np.s_[row - radius : row + radius + 1, 294 - radius : 294 + radius + 1]
        assert cleaned.data[row, 294] == np.median(image.data[box][valid[box]])
        assert not cleaned.mask[row, 294]

    # For the first of these pixels, a box of 5 pixels gives another value.
    box = np.s_[317:322, 292:297]
    assert remove_dust(image, spatial_box=5).data[319, 294] == np.median(image.data[box][valid[box]])


def test_remove_dust_missing_neighbor(dust_sji_2796_file):
    cube = read_sji(dust_sji_2796_file)
    # Frame 0 has a gap, frame 1 is clear and frame 2 has dust.
    assert np.isnan(cube.data[0, 10, 135])
    np.testing.assert_array_equal(calculate_dust_mask(cube)[:, 10, 135], [False, False, True])
    expected = cube.data[1, 10, 135] * cube.exposure_time[2] / cube.exposure_time[1]
    assert remove_dust(cube).data[2, 10, 135] == pytest.approx(expected.value)
    cube.mask[1, 10, 135] = True
    assert not remove_dust(cube).mask[2, 10, 135]


@pytest.mark.remote_data
def test_calculate_dust_mask_sliced():
    from irispy.data import sample  # NOQA: PLC0415

    cube = read_sji(str(sample.SJI_2832))
    dust_mask = calculate_dust_mask(cube)
    assert dust_mask.shape == cube.shape
    assert dust_mask.any()
    np.testing.assert_array_equal(calculate_dust_mask(cube[2:5, 30:, 40:]), dust_mask[2:5, 30:, 40:])
    np.testing.assert_array_equal(calculate_dust_mask(cube[3]), dust_mask[3])
    # The mask of a cutout includes the dilation of bad pixels just outside its edge
    rows, columns = np.nonzero(dust_mask[3])
    y0, x0 = rows.min() + 1, columns.min() + 1
    np.testing.assert_array_equal(calculate_dust_mask(cube[3, y0:, x0:]), dust_mask[3, y0:, x0:])


def test_calculate_dust_mask_other_instrument(aia_1700_file):
    with pytest.raises(ValueError, match="No bad-pixel table"):
        calculate_dust_mask(read_sji(aia_1700_file))


def test_calculate_dust_mask_reprojected_image(sns_sjicube_1330):
    reprojected = sns_sjicube_1330[0].reproject_to(sns_sjicube_1330[40].wcs)
    with pytest.raises(ValueError, match="not rebinned or reprojected"):
        calculate_dust_mask(reprojected)


def test_calculate_dust_mask_nan_pixels(dust_sji_2796_file):
    cube = read_sji(dust_sji_2796_file)
    dust_mask = calculate_dust_mask(cube)
    assert dust_mask.shape == cube.shape
    assert dust_mask.dtype == bool
    assert dust_mask.any()
    missing = np.isnan(cube.data)
    assert missing.any()
    assert not dust_mask[missing].any()
    # A pixel that has no value is not dust, even where the dust would be.
    cube.data[dust_mask] = np.nan
    assert not calculate_dust_mask(cube).any()
