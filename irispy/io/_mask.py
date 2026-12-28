"""
Lazy arrays, fill masks and the scaling check for raw, memory-mapped Level 2 data.
"""

import numpy as np

from irispy.utils.constants import BAD_PIXEL_VALUES_SCALED


class _MappedArray:
    def __init__(self, data):
        self.data = data
        self.shape, self.dtype, self.ndim = data.shape, data.dtype, data.ndim

    def __getitem__(self, item):
        return self.data[item]


def _fill_mask_values(data, raw_m200, raw_m199):
    mask = (data == raw_m200) | (data == raw_m199)
    return mask | np.isnan(data) if data.dtype.kind == "f" else mask


def _raw_fill_values(header):
    raw_fill = (np.asarray(BAD_PIXEL_VALUES_SCALED) - header.get("BZERO", 0)) / header.get("BSCALE", 1)
    # Integral raw codes compare directly as integers, without converting the data.
    return tuple(int(value) if value.is_integer() else value for value in raw_fill)


def _memmap_data_and_mask(data, header, *, nan_only=False):
    # Dask copies NumPy arrays at graph construction. Hide the mapped array behind
    # a slice-only wrapper, and skip tokenizing its contents or probing a slice.
    import dask.array as da  # NOQA: PLC0415

    mapped = da.from_array(
        _MappedArray(data),
        chunks=(1, *data.shape[1:]),
        name=False,
        meta=np.empty((0,) * data.ndim, dtype=data.dtype),
    )
    if nan_only:
        return mapped, da.isnan(mapped)
    mask = mapped.map_blocks(
        _fill_mask_values, *_raw_fill_values(header), dtype=bool, meta=np.empty((0,) * data.ndim, dtype=bool)
    )
    return mapped, mask


def _is_scaled(header):
    # astropy drops BSCALE and BZERO once it scales the data, but keeps an identity scaling, as in the AIA and SOT cubes
    return header.get("BSCALE", 1) == 1 and header.get("BZERO", 0) == 0


def _check_scaled(header):
    if not _is_scaled(header):
        msg = "An HDU list opened with do_not_scale_image_data=True needs memmap=True"
        raise ValueError(msg)
