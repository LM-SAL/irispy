"""
Read the exposures of Level 2 images in DN when they are used.
"""

from uuid import uuid4

import numpy as np

from astropy.io import fits

__all__ = []


class _StoredImage:
    """
    Read one exposure of an uncompressed FITS image in DN, opening the file each time.
    """

    def __init__(self, filename, hdu, steps):
        header = hdu.header
        self.filename = filename.resolve()
        self.version = self._version()
        self.offset = hdu.fileinfo()["datLoc"]
        self.steps = range(hdu.shape[0])[steps]
        self.shape, self.dtype = hdu.shape, hdu.section.dtype
        self.stored = np.dtype(fits.BITPIX2DTYPE[header["BITPIX"]]).newbyteorder(">")
        self.scaling = header.get("BSCALE", 1), header.get("BZERO", 0)
        if self.scaling != (1, 0):
            # Astropy does the same when it scales the data, so that the header describes DN
            del header["BSCALE"], header["BZERO"]
            header["BITPIX"] = fits.DTYPE2BITPIX[self.dtype.name]

    def _version(self):
        stat = self.filename.stat()
        return stat.st_size, stat.st_mtime_ns

    def __getitem__(self, step):
        size = self.shape[1] * self.shape[2]
        offset = self.offset + self.steps[step] * size * self.stored.itemsize
        pixels = np.fromfile(self.filename, self.stored, size, offset=offset)
        # Checked after reading, as the file can also change meanwhile
        if self._version() != self.version:
            msg = f"{self.filename} has changed since it was read with memmap=True. Read it again."
            raise OSError(msg)
        pixels = pixels.reshape(self.shape[1:]).astype(self.dtype)
        if self.scaling != (1, 0):
            scale, zero = self.scaling
            pixels = pixels * scale + zero
        return pixels


def _stored_image(filename, hdu, steps=slice(None)):
    """
    The exposures of ``hdu`` to read later, or in memory if the file is compressed.
    """
    if hdu.fileinfo()["file"].compression:
        return hdu.data[steps]
    return _StoredImage(filename, hdu, steps)


def _lazy_images(images):
    """
    A Dask array of ``(image, exposure, *pixels)`` that reads one exposure per chunk.
    """
    import dask.array as da  # NOQA: PLC0415

    dtype = images[0].dtype.newbyteorder("=")

    def read(block_id=None):
        image, step = block_id[:2]
        return np.asarray(images[image][step], dtype)[None, None]

    steps, *pixels = images[0].shape
    chunks = ((1,) * len(images), (1,) * steps, *((size,) for size in pixels))
    # A unique name avoids hashing the pixels of compressed files
    return da.map_blocks(
        read, chunks=chunks, dtype=dtype, meta=np.empty((0,) * 4, dtype=dtype), name=f"level2-{uuid4().hex}"
    )
