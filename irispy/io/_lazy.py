"""
Read the exposures of Level 2 images in DN when they are used.
"""

from uuid import uuid4

import numpy as np

from astropy.io import fits

__all__ = []

# Dask takes longer to handle a small exposure than to read it, so one chunk holds several
_CHUNK_BYTES = 2**22


class _StoredImage:
    """
    Read a slice of the exposures of an uncompressed FITS image in DN, opening the file
    each time.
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
            # Make the header describe data in DN, as Astropy does when it scales the data
            del header["BSCALE"], header["BZERO"]
            header["BITPIX"] = fits.DTYPE2BITPIX[self.dtype.name]

    def _version(self):
        stat = self.filename.stat()
        return stat.st_size, stat.st_mtime_ns

    def __getitem__(self, steps):
        steps = self.steps[steps]
        size = self.shape[1] * self.shape[2]
        offset = self.offset + min(steps) * size * self.stored.itemsize
        pixels = np.fromfile(self.filename, self.stored, len(steps) * size, offset=offset)
        # Check after reading, as the file could also change during the read
        if self._version() != self.version:
            msg = f"{self.filename} has changed since it was read with lazy=True. Read it again."
            raise OSError(msg)
        scale, zero = self.scaling
        # The steps of a V34 scan can run backward
        return pixels.reshape(-1, *self.shape[1:])[:: steps.step].astype(self.dtype) * scale + zero


def _stored_image(filename, hdu, steps=slice(None)):
    """
    Return an object that reads the exposures of ``hdu`` when they are used.

    If the file is compressed, return the exposures themselves, in memory.
    """
    if hdu.fileinfo()["file"].compression:
        return hdu.data[steps]
    return _StoredImage(filename, hdu, steps)


def _lazy_images(images):
    """
    Return a Dask array with axes ``(image, exposure, *pixels)``.

    Each chunk reads a few exposures.
    """
    import dask.array as da  # NOQA: PLC0415

    dtype = images[0].dtype.newbyteorder("=")

    def read(block_id=None):
        image, chunk = block_id[:2]
        return np.asarray(images[image][chunk * size : (chunk + 1) * size], dtype)[None]

    shape = (len(images), *images[0].shape)
    chunks = da.core.normalize_chunks((1, "auto", -1, -1), shape, limit=_CHUNK_BYTES, dtype=dtype)
    size = chunks[1][0]
    # A unique name avoids hashing the pixels of compressed files
    return da.map_blocks(
        read, chunks=chunks, dtype=dtype, meta=np.empty((0,) * 4, dtype=dtype), name=f"level2-{uuid4().hex}"
    )
