from pathlib import Path

import numpy as np

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import StdDevUncertainty
from astropy.time import Time

from ndcube import NDCollection
from sunpy import log as logger
from sunpy.coordinates.ephemeris import get_body_heliographic_stonyhurst
from sunpy.coordinates.frames import Helioprojective

from irispy._gwcs import _create_raster_gwcs
from irispy.calibration import calculate_uncertainty
from irispy.constants import DN_UNIT, MISSING_PIXEL_VALUES, READOUT_NOISE, SATURATION_LIMIT
from irispy.io._archive import _download_error, _extract_tarfile
from irispy.io._lazy import _lazy_images, _stored_image
from irispy.io._level2 import _exposure_midpoints, _file_paths, _fits_errors, _open_level2, _window_names
from irispy.meta import SGMeta
from irispy.spectrograph import SGCube

__all__ = ["read_raster"]


def _nuv_t_obs_from_source_filenames(source_data, exposure_times, auxiliary_times, *, filename):
    """
    Return the NUV exposure midpoints (T_OBS).

    They are read from the names of the Level 1 source files. An exposure time of 0 s
    has no usable source filename, so it keeps its planned time from
    ``auxiliary_times``.
    """
    valid_rows = exposure_times > 0 * u.s
    t_obs = auxiliary_times.copy()
    if np.any(valid_rows):
        if len(source_data) != len(exposure_times):
            msg = f"{filename}: Expected {len(exposure_times)} NUV source filename rows, found {len(source_data)}"
            raise ValueError(msg)
        try:
            timestamps = [
                Path(source_filename).name[4:21] for source_filename in source_data["NUVfilename"][valid_rows]
            ]
            t_obs[valid_rows] = Time.strptime(timestamps, "%Y%m%d_%H%M%S%f")
        except (KeyError, TypeError, ValueError) as error:
            msg = f"{filename}: Invalid timestamp in NUV source filenames"
            raise ValueError(msg) from error
    missing_rows = np.flatnonzero(~valid_rows)
    if missing_rows.size:
        logger.warning(
            f"EXPTIMEN is 0 s at row(s) {missing_rows.tolist()} in {filename}; frames retained with auxiliary times."
        )
    return t_obs


def _auxiliary_times(hdulist):
    """
    Return the start of each exposure of a raster file, half an exposure before its
    midpoint.
    """
    # A raster needs one extension per window followed by two auxiliary tables.
    if len(hdulist) < hdulist[0].header["NWIN"] + 3:
        msg = _download_error(hdulist.filename(), "is missing spectral windows or auxiliary tables")
        raise ValueError(msg)
    auxiliary = hdulist[-2]
    durations = auxiliary.data[:, auxiliary.header["EXPTIMEF"]] * u.s
    # If an exposure began during a leap second, STARTOBS + TIME is 1 s early, but its midpoint is right
    return _exposure_midpoints(hdulist[0].header, auxiliary, "EXPTIMEF") - durations / 2


def _exposure_times(hdulist, band, auxiliary_times, *, no_data, filename):
    """
    Return the duration and the midpoint of each exposure of a detector.
    """
    auxiliary = hdulist[-2]
    durations = auxiliary.data[:, auxiliary.header[f"EXPTIME{band[0]}"]] * u.s
    if band == "FUV":
        return durations, auxiliary_times + durations / 2
    if no_data:
        # read_raster already gives a warning for a file without data
        return durations, auxiliary_times
    # In a file without NUV exposures, the NUV source filenames are A0 columns, which astropy cannot read
    source = hdulist[-1].data if np.any(durations > 0 * u.s) else None
    return durations, _nuv_t_obs_from_source_filenames(source, durations, auxiliary_times, filename=filename)


def _exposure_pointing(auxiliary_data, auxiliary_header):
    """
    Return the ``XCENIX`` and ``YCENIX`` of each exposure.

    Both are 0 in the file for an exposure missing on both detectors. These become NaN.
    """
    x, y = auxiliary_data[:, auxiliary_header["XCENIX"]], auxiliary_data[:, auxiliary_header["YCENIX"]]
    unknown = (x == 0) & (y == 0)
    return np.where(unknown, np.nan, x), np.where(unknown, np.nan, y)


def _slit_geometry(header, auxiliary, steps):
    """
    Return each exposure's sky position at ``CRPIX2`` and displacement per slit pixel,
    in arcsec.
    """
    data = auxiliary.data[steps]
    x, y = _exposure_pointing(data, auxiliary.header)
    # The PC matrix of a sit-and-stare is not scaled. Its CDELT3 is zero, or a small drift in a focus scan.
    sine = data[:, auxiliary.header["PC3_2IX"]]
    unscaled = np.isclose(sine, -data[:, auxiliary.header["PC2_3IX"]])
    dx = np.where(unscaled, header["CDELT2"], header["CDELT3"]) * sine
    dy = header["CDELT2"] * data[:, auxiliary.header["PC2_2IX"]]
    return x, y, dx, dy


def _pixel_arrays(data, band, *, uncertainty):
    """
    Return the data, mask, uncertainties and saturation flags for a NumPy or Dask array
    in DN.
    """
    missing = np.isin(data, MISSING_PIXEL_VALUES)
    saturated = data >= SATURATION_LIMIT.value
    data[missing] = np.nan
    arrays = {"data": data, "mask": missing | saturated}
    if uncertainty:
        arrays["error"] = calculate_uncertainty(data, READOUT_NOISE[band], DN_UNIT[band])
    # Looking for a saturated pixel would read every exposure of a lazy cube
    if not isinstance(data, np.ndarray) or saturated.any():
        arrays["saturated"] = saturated
    return arrays


class _RasterWindow:
    """
    Combine the scans of one spectral window into a cube, without a second copy of the
    pixels.
    """

    def __init__(self, count):
        self.count = count
        self.header = None
        self.has_pointing = False
        self.scans = []
        self.arrays = {}
        self.images = []  # with lazy=True, in place of the arrays

    def check_grid(self, header, *, pointing, filename, window):
        # A file without pointing has a placeholder CRPIX2. Use the first measured one.
        if self.header is not None:
            keys = ("NAXIS1", "NAXIS2", "NAXIS3", "CRPIX1", "CRVAL1", "CUNIT1", "CDELT1", "CDELT2")
            if self.has_pointing and pointing:
                keys += ("CRPIX2",)
            for key in keys:
                if header[key] != self.header[key]:
                    msg = (
                        f"{filename}, window {window}: {key} is {header[key]}, expected {self.header[key]}. "
                        "Read rasters with different detector grids separately."
                    )
                    raise ValueError(msg)
        if self.header is None or (pointing and not self.has_pointing):
            self.header = header
            self.has_pointing = pointing

    def store(self, index, key, array):
        if self.count == 1:
            self.arrays[key] = array[None]
        else:
            if key not in self.arrays:
                # Scans without saturated pixels store no flags, so all flags start as False.
                allocate = np.zeros if key == "saturated" else np.empty
                self.arrays[key] = allocate((self.count, *array.shape), dtype=array.dtype)
            np.copyto(self.arrays[key][index], array, casting="safe")

    def cube(self, name, observer, *, uncertainty):
        header = self.header
        filenames, headers, primaries, geometries, times, columns = zip(*self.scans, strict=True)
        geometry = tuple(np.stack(component) for component in zip(*geometries, strict=True))
        wcs = _create_raster_gwcs(header, geometry, np.stack(times), observer, filenames=filenames)
        meta = SGMeta(primaries[0], name, data_shape=wcs.array_shape)
        # Link the keywords that differ between files to the scan axis, so that they are sliced with the cube.
        originals = np.empty(len(headers), dtype=object)
        originals[:] = headers
        meta.add("scan headers", originals, axes=0)
        meta.add("file name", np.array([filename.name for filename in filenames]), axes=0)
        for key in headers[0]:
            values = [primary.get(key) for primary in primaries]
            if any(v != values[0] for v in values[1:]):
                meta.add(key, np.asarray(values), axes=0, overwrite=True)
        for key in columns[0]:
            meta.add(key, np.stack([scan[key] for scan in columns]), axes=(0, 1))
        arrays = self.arrays
        if self.images:
            arrays = _pixel_arrays(_lazy_images(self.images), meta.detector_band, uncertainty=uncertainty)
        if "saturated" in arrays:
            meta.add("saturated", arrays["saturated"], axes=(0, 1, 2, 3))
        # Link the slit geometry to the scan, step and slit axes, so that it is sliced with the cube.
        meta.add("slit geometry", np.rec.fromarrays(geometry, names="x,y,dx,dy"), axes=(0, 1))
        meta.add("slit row", np.arange(header["NAXIS2"]), axes=2)
        meta["slit reference pixel"] = header["CRPIX2"]
        meta["slit pixel scale"] = header["CDELT2"] * u.arcsec
        meta["raster binning"] = dict.fromkeys(wcs.pixel_axis_names, 1)

        uncertainty = StdDevUncertainty(arrays["error"], copy=False) if "error" in arrays else None
        return SGCube(
            arrays["data"],
            wcs,
            meta=meta,
            unit=DN_UNIT[meta.detector_band],
            mask=arrays["mask"],
            uncertainty=uncertainty,
        )


def _window_indices(header, names, filename):
    """
    Map window names to FITS extensions in the requested order.
    """
    windows = SGMeta._window_extensions(header)
    if names is None:
        return windows
    # Keep the first occurrence of each name and use plain strings for NumPy input.
    requested = dict.fromkeys(map(str, names))
    missing = [name for name in requested if name not in windows]
    if missing:
        msg = f"Spectral windows {missing} not in {filename}, which has {list(windows)}"
        raise ValueError(msg)
    return {name: windows[name] for name in requested}


def read_raster(
    filenames,
    *,
    spectral_windows=None,
    uncertainty=False,
    lazy=False,
    keep_v34_order=False,
    extract_dir=None,
    progress=None,
):
    """
    Read one IRIS Level 2 observation into a cube per spectral window.

    Parameters
    ----------
    filenames : `str`, `pathlib.Path` or a list of either
        A raster tarball, or the FITS files of one observation, one for each scan. All scans must have the
        same number of steps and the same detector grid, and each exposure must have a unique time.
        The scans are sorted by time.
        The reader warns if the headers report different processing versions (``IPRPVER``).
    spectral_windows : `str`, `int` or iterable of them, optional
        One or more window names, such as ``"Si IV 1403"`` or ``2832``, which set the order of
        the result. Repeated names are ignored. The default (``None``) reads all windows in file order.
    uncertainty : `bool`, optional
        Compute uncertainties for each pixel. Defaults to `False`.
    lazy : `bool`, optional
        If `True`, pixels are read from the file only when they are used, in blocks of
        about 4 MB. The data, mask, uncertainties and saturation flags are then Dask
        arrays. Do not move or change the files while the cube is in use. Gzip files are
        loaded into memory. Defaults to `False`. See :ref:`irispy-known-issues-memory`.
    keep_v34_order : `bool`, optional
        If `True`, keep the steps of each V34 scan in acquisition order.
        By default, the reader reverses the steps, including the exposure
        times, pointing and other per-step metadata.
    extract_dir : `str` or `pathlib.Path`, optional
        Folder for the files extracted from a raster tarball. Defaults to the irispy
        cache. See :ref:`irispy-known-issues-extracted-archives`.
    progress : `callable`, optional
        Pass ``tqdm.tqdm`` to show a progress bar. Any function works that takes the list of
        files and returns an iterable of the same files in the same order. If the iterable
        raises an exception, the reading stops. A tarball is extracted before the bar starts.

    Returns
    -------
    `ndcube.NDCollection`
        Each window is an `~irispy.spectrograph.SGCube` with axes
        (scan, step, slit row, wavelength), even for a single file. Missing pixels (the
        ``-200`` DN fill value and the ``-199`` DN lower clipping limit) are masked and NaN.
        Pixels at or above `irispy.constants.SATURATION_LIMIT` are masked and keep their
        value. If there are any, ``meta["saturated"]`` flags them (see :ref:`irispy-tutorial-saturated-data`).
        ``meta["file name"]`` has the name of the file of each scan.

    Examples
    --------
    >>> from irispy.data.test import get_test_filepath
    >>> from irispy.io import read_raster
    >>> filename = get_test_filepath(
    ...     "sns/iris_l2_20210905_001833_3620258102_raster_t000_r00000_test.fits"
    ... )
    >>> raster = read_raster(filename, spectral_windows=["Si IV 1403", "Mg II k 2796"])
    >>> cube = raster["Si IV 1403"]
    >>> cube.shape, cube[0].shape, cube[:, 3].shape
    ((1, 187, 40, 29), (187, 40, 29), (1, 40, 29))
    >>> raster["Si IV 1403"][0].unit, raster["Mg II k 2796"][0].unit
    (Unit("DN_IRIS_FUV"), Unit("DN_IRIS_NUV"))
    """
    spectral_windows = _window_names(spectral_windows)
    filenames = _file_paths(filenames)
    if len(filenames) == 1 and filenames[0].name.endswith(".tar.gz"):
        filenames = _extract_tarfile(filenames[0], extract_dir)
    if not filenames:
        msg = "filenames is empty: give at least one raster file"
        raise ValueError(msg)
    if len(filenames) > 1:
        # A file list from a glob can be out of time order.
        date_obs = []
        for filename in filenames:
            with _fits_errors(filename, "raster"):
                header = fits.getheader(filename)
                date_obs.append(header["DATE_OBS"])
            if not date_obs[-1]:  # a file with no data
                with _open_level2(filename, "raster") as hdulist:
                    date_obs[-1] = _auxiliary_times(hdulist)[0].isot
        filenames = [filenames[i] for i in Time(date_obs).argsort()]
    processing_versions = set()
    for file_index, filename in enumerate(filenames if progress is None else progress(filenames)):
        with _open_level2(filename, "raster") as hdulist:
            aux_times = _auxiliary_times(hdulist)
            header = hdulist[0].header
            # The windows share one dict of the primary header, as it is slow to make. Some files write NaN as text.
            primary = {key: np.nan if str(value).upper() == "NAN" else value for key, value in header.items()}
            no_data = not header["DATE_OBS"]
            if no_data:
                # Such a file has an empty DATE_OBS and DATE_END, and zeros for its pointing and roll
                primary.update(
                    DATE_OBS=aux_times[0].isot, DATE_END=aux_times[-1].isot, XCEN=np.nan, YCEN=np.nan, SAT_ROT=np.nan
                )
                logger.warning(f"{filename} has no data: its exposures are masked and its pointing and roll are NaN.")
            if primary.get("IPRPVER"):  # it can be 0 in a scan whose last exposures are missing
                processing_versions.add(f"{primary['IPRPVER']:g}")
            if file_index == 0:
                # The IRIS team agreed that STEPS_AV below -0.01, rather than the OBS ID, identifies V34 observations.
                v34 = header["STEPS_AV"] < -0.01
                # Reverse the steps of V34 rasters. Everything with a step axis has to use this slice.
                steps = slice(None, None, -1) if v34 and not keep_v34_order else slice(None)
                windows = _window_indices(header, spectral_windows, filename)
                data_dict = {name: _RasterWindow(len(filenames)) for name in windows}
                base_time = Time(header["DATE_OBS"] or aux_times[0])
                observer = get_body_heliographic_stonyhurst("Earth", base_time)
                start = header.get("STARTOBS")
            else:
                if (actual := header["STARTOBS"]) != start:
                    msg = f"{filename}: STARTOBS is {actual}, expected {start}. Read each observation separately."
                    raise ValueError(msg)
                for name, idx in windows.items():
                    if (actual := header.get(f"TDESC{idx}")) != name:
                        msg = f"{filename}: spectral window {idx} is {actual!r}, expected {name!r}."
                        raise ValueError(msg)
            auxiliary = hdulist[-2]
            columns = {
                "FUV start time": aux_times[steps],
                "exposure FOV center": SkyCoord(
                    *_exposure_pointing(auxiliary.data, auxiliary.header),
                    unit=u.arcsec,
                    frame=Helioprojective,
                    observer=observer,
                    obstime=base_time,
                )[steps],
                "observer radial velocity": auxiliary.data[steps, auxiliary.header["OBS_VRIX"]] * u.m / u.s,
                "orbital phase": auxiliary.data[steps, auxiliary.header["OPHASEIX"]],
            }
            # All windows share the slit pointing and pixel scale. Windows of one detector share the exposure times.
            geometry = _slit_geometry(hdulist[next(iter(windows.values()))].header, auxiliary, steps)
            exposures = {}
            for name, idx in windows.items():
                hdu = hdulist[idx]
                window = data_dict[name]
                window.check_grid(hdu.header, pointing=not no_data, filename=filename, window=name)
                band = primary[f"TDET{idx}"][:3]
                if band not in exposures:
                    exposures[band] = _exposure_times(hdulist, band, aux_times, no_data=no_data, filename=filename)
                exposure, times = (values[steps] for values in exposures[band])
                if lazy:
                    window.images.append(_stored_image(filename, hdu, steps))
                else:
                    arrays = _pixel_arrays(hdu.data[steps], band, uncertainty=uncertainty)
                    for key, array in arrays.items():
                        window.store(file_index, key, array)
                window.scans.append((filename, header, primary, geometry, times, columns | {"exposure time": exposure}))
    if len(processing_versions) > 1:
        versions = ", ".join(sorted(processing_versions))
        logger.warning(
            f"Raster headers report different processing versions (IPRPVER = {versions}). "
            "Check the input files before comparing scans."
        )
    return NDCollection(
        [(name, window.cube(name, observer, uncertainty=uncertainty)) for name, window in data_dict.items()],
        aligned_axes=(0, 1, 2),
    )
