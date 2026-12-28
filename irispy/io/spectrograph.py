import os
from uuid import uuid4
from pathlib import Path
from contextlib import nullcontext

import numpy as np

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import StdDevUncertainty
from astropy.time import Time, TimeDelta

from sunpy import log as logger
from sunpy.coordinates.ephemeris import get_body_heliographic_stonyhurst
from sunpy.coordinates.frames import Helioprojective

from irispy._gwcs import _create_raster_gwcs
from irispy.io._archive import _extract_tarfile
from irispy.io._level2 import _check_level2
from irispy.io._mask import _check_scaled, _fill_mask_values, _memmap_data_and_mask, _raw_fill_values
from irispy.meta import SGMeta
from irispy.spectrograph import RasterCollection, SpectrogramCube
from irispy.utils import calculate_uncertainty
from irispy.utils.constants import BAD_PIXEL_VALUES_SCALED, DN_UNIT, READOUT_NOISE, SATURATION_LIMIT

__all__ = ["read_raster"]


def _nuv_t_obs_from_source_filenames(source_data, exposure_times, auxiliary_times, *, filename):
    """
    Return NUV exposure midpoints (T_OBS).

    The midpoints are parsed from the Level 1 source filenames, which encode the
    exposure midpoint. Rows with an exposure time of 0 s have no usable source filename,
    so they fall back to their planned ``auxiliary_times``.
    """
    valid_rows = exposure_times > 0 * u.s
    t_obs = auxiliary_times.copy()
    if np.any(valid_rows):
        if source_data is None or len(source_data) != len(exposure_times):
            found = 0 if source_data is None else len(source_data)
            msg = f"Expected {len(exposure_times)} NUV source filename rows, found {found}"
            raise ValueError(msg)
        try:
            timestamps = [
                Path(source_filename).name[4:21] for source_filename in source_data["NUVfilename"][valid_rows]
            ]
            t_obs[valid_rows] = Time.strptime(timestamps, "%Y%m%d_%H%M%S%f")
        except (KeyError, TypeError, ValueError) as error:
            msg = "Invalid timestamp in NUV source filenames"
            raise ValueError(msg) from error
    missing_rows = np.flatnonzero(~valid_rows)
    if missing_rows.size:
        logger.warning(
            f"EXPTIMEN is 0 s at row(s) {missing_rows.tolist()} in {filename}; frames retained with auxiliary times."
        )
    return t_obs


def _auxiliary_times(hdulist):
    """
    Return the time of each exposure of a raster file: ``STARTOBS`` plus the auxiliary ``TIME``.
    """
    # A raster needs one extension per window followed by two auxiliary tables.
    if len(hdulist) < hdulist[0].header["NWIN"] + 3:
        msg = f"{hdulist.filename() or 'The raster'} is missing spectral windows or auxiliary tables."
        raise ValueError(msg)
    auxiliary = hdulist[-2]
    return Time(hdulist[0].header["STARTOBS"]) + TimeDelta(auxiliary.data[:, auxiliary.header["TIME"]], format="sec")


def _exposure_pointing(auxiliary_data, auxiliary_header):
    """
    Return the ``XCENIX`` and ``YCENIX`` of each exposure, NaN for an exposure missing
    on both detectors, which has them as 0.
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
    # Sit-and-stare files have zero CDELT3 and an unscaled PC matrix.
    dx = (header["CDELT3"] or header["CDELT2"]) * data[:, auxiliary.header["PC3_2IX"]]
    dy = header["CDELT2"] * data[:, auxiliary.header["PC2_2IX"]]
    return x, y, dx, dy


class _RasterFile:
    """
    Read one step from a plain FITS image in its original storage dtype.
    """

    def __init__(self, filename, offset, data, steps):
        self.filename = Path(os.fsdecode(filename)).resolve()
        self.offset = offset
        self.shape, self.dtype = data.shape, data.dtype
        self.steps = range(data.shape[0])[steps]

    def __getitem__(self, step):
        # A step is contiguous on disk. V34 scans can run in reverse order.
        pixels = np.empty(self.shape[1:], dtype=self.dtype)
        with self.filename.open("rb") as stream:
            stream.seek(self.offset + self.steps[step] * pixels.nbytes)
            if stream.readinto(pixels) != pixels.nbytes:
                msg = f"Could not read all pixels for step {step} from {self.filename}"
                raise OSError(msg)
        return pixels


def _lazy_raster(scans, fills):
    """
    Share one read per scan and step between the data and the fill mask.
    """
    import dask.array as da  # NOQA: PLC0415

    steps, rows, wavelengths = scans[0].shape
    chunks = ((1,) * len(scans), (1,) * steps, (rows,), (wavelengths,))
    dtype = np.result_type(*(scan.dtype for scan in scans))

    def read_step(block_id=None):
        scan, step = block_id[:2]
        return np.asarray(scans[scan][step], dtype=dtype)[None, None]

    def mask_step(data, block_id=None):
        return _fill_mask_values(data, *fills[block_id[0]])

    # Give the graph a unique name so Dask does not hash pixels from open HDU lists.
    data = da.map_blocks(
        read_step, chunks=chunks, dtype=dtype, meta=np.empty((0,) * 4, dtype=dtype), name=f"raster-{uuid4().hex}"
    )
    mask = data.map_blocks(mask_step, dtype=bool, meta=np.empty((0,) * 4, dtype=bool))
    return {"data": data, "mask": mask}


class _RasterWindow:
    """
    Assemble one spectral window in scan order without retaining a second copy of the
    pixels.
    """

    def __init__(self, count, *, memmap):
        self.count = count
        self.memmap = memmap
        self.header = None
        self.has_pointing = False
        self.scans = []
        self.arrays = {}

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
        elif self.memmap:
            self.arrays.setdefault(key, []).append(array)
        else:
            if key not in self.arrays:
                # The first saturated pixel may occur several scans into the observation.
                allocate = np.zeros if key == "saturated" else np.empty
                self.arrays[key] = allocate((self.count, *array.shape), dtype=array.dtype)
            np.copyto(self.arrays[key][index], array, casting="safe")

    def cube(self, observer):
        header = self.header
        metas, times, units, filenames = zip(*self.scans, strict=True)
        first = metas[0]
        if any(unit != units[0] for unit in units[1:]):
            msg = (
                f"Cannot combine scaled DN and raw FITS integers in {first.spectral_window}. "
                "Pass filenames with memmap=False to read all scans in DN."
            )
            raise ValueError(msg)
        geometry = tuple(np.stack(component) for component in zip(*(m["slit geometry"] for m in metas), strict=True))
        wcs = _create_raster_gwcs(header, geometry, np.stack(times), observer, filenames=filenames)
        meta = SGMeta(dict(first), first.spectral_window, data_shape=wcs.array_shape)
        # Keep file-specific keywords aligned with the raster axis, including after an integer slice.
        originals = np.empty(len(metas), dtype=object)
        originals[:] = [m.fits_header for m in metas]
        meta.add("raster headers", originals, axes=0)
        for key in first.fits_header:
            values = [m.get(key) for m in metas]
            if any(v != values[0] for v in values[1:]):
                meta.add(key, np.asarray(values), axes=0, overwrite=True)
        for key in first.axes:
            meta.add(key, np.stack([m[key] for m in metas]), axes=(0, 1), overwrite=True)
        arrays = self.arrays
        if self.memmap and self.count > 1:
            arrays = _lazy_raster(arrays["data"], [_raw_fill_values(m) for m in metas])
        if "saturated" in arrays:
            meta.add("saturated", arrays["saturated"], axes=(0, 1, 2, 3))
        # Keep each exposure and detector row aligned through slicing and wavelength rebinning.
        meta.add("slit geometry", np.rec.fromarrays(geometry, names="x,y,dx,dy"), axes=(0, 1), overwrite=True)
        meta.add("slit row", np.arange(header["NAXIS2"]), axes=2)
        meta["slit reference pixel"] = header["CRPIX2"]
        meta["raster binning"] = dict.fromkeys(wcs.pixel_axis_names, 1)

        uncertainty = StdDevUncertainty(arrays["error"], copy=False) if "error" in arrays else None
        return SpectrogramCube(
            arrays["data"], wcs, meta=meta, unit=units[0], mask=arrays["mask"], uncertainty=uncertainty
        )


def read_raster(
    filenames,
    *,
    spectral_windows=None,
    uncertainty=False,
    memmap=False,
    revert_v34=False,
    extract_dir=None,
):
    """
    Read one IRIS Level 2 observation into a cube per spectral window.

    Parameters
    ----------
    filenames : `str`, `pathlib.Path`, `astropy.io.fits.HDUList` or a `list` of them
        A raster tarball or the FITS scans of one observation with matching step counts and detector grids.
        Scans are sorted by observation time. Each exposure must have a unique time.
        All scans in a spectral window must have the same unit.
        The reader warns if scans have different processing versions (``IPRPVER``).
        Open FITS files stay open. For an open file, set ``do_not_scale_image_data``
        to match ``memmap`` and use ``decompress_in_memory=True`` for gzip files.
    spectral_windows : `str` or iterable of `str`, optional
        Names of the spectral windows to read. By default, read all windows.
    uncertainty : `bool`, optional
        Compute uncertainties for each pixel. Ignored when ``memmap=True``.
        Defaults to `False`.
    memmap : `bool`, optional
        If `True`, keep raw pixel values without applying FITS scaling.
        A single uncompressed file uses a memory map. For multiple files, Dask
        opens each file to read the requested steps, then closes it.
        Keep the files in place and unchanged while using the cube.
        Gzip files are decompressed into memory.
        Raw integers have units of ``DN_IRIS_FUV_UNSCALED`` or ``DN_IRIS_NUV_UNSCALED``.
        Both modes mask the fill value (-200 DN) and the lower clipping limit
        (-199 DN) without changing the pixel values. With ``memmap=True``, the
        mask is a lazy Dask array and the raw integer codes are -32768 and -32764.
        With ``memmap=False`` (the default), the reader also masks pixels at or above
        `irispy.utils.constants.SATURATION_LIMIT` and flags them in ``meta["saturated"]``
        if any are present. See :ref:`irispy-tutorial-saturated-data`.
    revert_v34 : `bool`, optional
        If `True`, keep the steps of each V34 scan in acquisition order.
        By default, the reader reverses the steps, including the exposure
        times, pointing and other per-step metadata.
    extract_dir : `str` or `pathlib.Path`, optional
        Folder for the files extracted from a raster tarball. Defaults to the irispy
        cache. See :ref:`irispy-known-issues-extracted-archives`.

    Returns
    -------
    `irispy.spectrograph.RasterCollection`
        Each window is a `~irispy.spectrograph.SpectrogramCube` with axes
        (raster, step, slit row, wavelength), even for a single file.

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
    if isinstance(filenames, (str, bytes, Path, fits.HDUList)):
        filenames = [filenames]
    filenames = list(filenames)
    if len(filenames) == 1 and isinstance(filenames[0], (str, Path)) and str(filenames[0]).endswith(".tar.gz"):
        filenames = _extract_tarfile(filenames[0], extract_dir)
    if not filenames:
        msg = "filenames is empty: give at least one raster file"
        raise ValueError(msg)
    if len(filenames) > 1:
        # A file list from a glob can be out of time order.
        date_obs = []
        for filename in filenames:
            try:
                header = filename[0].header if isinstance(filename, fits.HDUList) else fits.getheader(filename)
                date_obs.append(header["DATE_OBS"])
            except (OSError, ValueError, TypeError):
                # A directory or a file that is not FITS: raises the Level 2 error, chained to this one
                _check_level2(filename, None, "raster")
            if not date_obs[-1]:  # a file with no data
                with nullcontext(filename) if isinstance(filename, fits.HDUList) else fits.open(filename) as hdulist:
                    date_obs[-1] = _auxiliary_times(hdulist)[0].isot
        filenames = [filenames[i] for i in Time(date_obs).argsort()]
    processing_versions = set()
    for file_index, filename in enumerate(filenames):
        if isinstance(filename, fits.HDUList):
            context = nullcontext(filename)
        else:
            try:
                # The extensions are read out of order, which rewinds a gzip stream: inflate it once instead.
                context = fits.open(filename, memmap=memmap, do_not_scale_image_data=memmap, decompress_in_memory=True)
            except (OSError, ValueError, TypeError):
                # A directory or a file that is not FITS: raises the Level 2 error, chained to this one
                _check_level2(filename, None, "raster")
        with context as hdulist:
            # An HDU list made in memory has no filename, so name what was given
            given = hdulist.filename() or f"The data given ({type(filename).__name__})"
            _check_level2(given, hdulist[0].header, "raster")
            # Files made before SolarSoft's sxaddpar saved non-finite values as strings (June 2018) write a NaN
            # as an unquoted NAN, such as STEPT_DV, which astropy cannot parse: it becomes the string "NAN",
            # as IDL's sxpar reads it
            hdulist[0].verify("silentfix")
            aux_times = _auxiliary_times(hdulist)
            # The archive writes a file with no data with DATE_OBS and DATE_END empty and its pointing and roll as 0
            no_data = {}
            if not hdulist[0].header["DATE_OBS"]:
                no_data = {
                    "DATE_OBS": (aux_times[0].isot, "STARTOBS plus the auxiliary TIME of the first exposure"),
                    "DATE_END": (aux_times[-1].isot, "STARTOBS plus the auxiliary TIME of the last exposure"),
                    **dict.fromkeys(("XCEN", "YCEN", "SAT_ROT"), (np.nan, "Unknown: the file has no data")),
                }
                logger.warning(f"{given} has no data: its exposures are masked and its pointing and roll are NaN.")
            if file_index == 0:
                # After a discussion with the IRIS team, it was decided that STEPS_AV less than
                # -0.01, instead of the OBS ID, identifies V34 observations.
                v34 = hdulist[0].header["STEPS_AV"] < -0.01
                # V34 rasters are flipped along the step axis: everything indexed by step must follow.
                steps = slice(None, None, -1) if v34 and not revert_v34 else slice(None)
                windows_in_obs = np.array(
                    [hdulist[0].header[f"TDESC{i}"] for i in range(1, hdulist[0].header["NWIN"] + 1)],
                )
                # If spectral_windows is not set then get every window.
                # Else take the appropriate windows
                if spectral_windows is not None and not isinstance(spectral_windows, str):
                    # A NumPy array has no truth value
                    spectral_windows = list(spectral_windows)
                if not spectral_windows:
                    spectral_windows_req = windows_in_obs
                    window_fits_indices = range(1, len(hdulist) - 2)
                else:
                    spectral_windows_req = [spectral_windows] if isinstance(spectral_windows, str) else spectral_windows
                    spectral_windows_req = np.asarray(list(dict.fromkeys(spectral_windows_req)), dtype="U")
                    window_is_in_obs = np.asarray([window in windows_in_obs for window in spectral_windows_req])
                    if not all(window_is_in_obs):
                        missing_windows = spectral_windows_req[~window_is_in_obs]
                        msg = (
                            f"Spectral windows {missing_windows.tolist()} not in {given}, "
                            f"which has {windows_in_obs.tolist()}"
                        )
                        raise ValueError(msg)
                    # Indices must follow the order of the requested windows, not the file order,
                    # since they are zipped with ``spectral_windows_req`` below.
                    window_fits_indices = [
                        int(np.nonzero(windows_in_obs == window)[0][0]) + 1 for window in spectral_windows_req
                    ]
                spectral_windows_req = spectral_windows_req.tolist()  # the keys are str, not numpy.str_
                data_dict = {name: _RasterWindow(len(filenames), memmap=memmap) for name in spectral_windows_req}
                base_time = Time(hdulist[0].header["DATE_OBS"] or aux_times[0])
                observer = get_body_heliographic_stonyhurst("Earth", base_time)
                start = hdulist[0].header.get("STARTOBS")
            else:
                if (actual := hdulist[0].header["STARTOBS"]) != start:
                    msg = f"{given}: STARTOBS is {actual}, expected {start}. Read each observation separately."
                    raise ValueError(msg)
                for idx, name in zip(window_fits_indices, spectral_windows_req, strict=True):
                    if (actual := hdulist[0].header.get(f"TDESC{idx}")) != name:
                        msg = f"{given}: spectral window {idx} is {actual!r}, expected {name!r}."
                        raise ValueError(msg)
            # Extract axis-aligned metadata.
            fov_center = SkyCoord(
                *_exposure_pointing(hdulist[-2].data, hdulist[-2].header),
                unit=u.arcsec,
                frame=Helioprojective,
                observer=observer,
                obstime=base_time,
            )
            obs_vrix = hdulist[-2].data[:, hdulist[-2].header["OBS_VRIX"]] * u.m / u.s
            # A view of this column would keep each scan mapped until the metadata are stacked.
            ophaseix = hdulist[-2].data[:, hdulist[-2].header["OPHASEIX"]].copy()
            exposure_times_fuv = hdulist[-2].data[:, hdulist[-2].header["EXPTIMEF"]] * u.s
            exposure_times_nuv = hdulist[-2].data[:, hdulist[-2].header["EXPTIMEN"]] * u.s
            t_obs_nuv = None
            slit_geometry = None
            # The meta of each window copies one dict of the primary header: walking its cards is slow
            primary = dict(hdulist[0].header.items())
            if "IPRPVER" in primary:
                processing_versions.add(f"{primary['IPRPVER']:g}")
            for i, window_name in enumerate(spectral_windows_req):
                hdu = hdulist[window_fits_indices[i]]
                header = hdu.header
                window = data_dict[window_name]
                window.check_grid(header, pointing=not no_data, filename=given, window=window_name)
                meta = SGMeta(
                    primary,
                    window_name,
                    data_shape=hdu.shape,
                )
                # As if made from the header itself, which NDMeta keeps as the meta's original_meta
                meta._original_meta = meta._fits_header = hdulist[0].header
                for key, (value, comment) in no_data.items():
                    meta.add(key, value, comment, overwrite=True)
                meta.add("auxiliary times", aux_times[steps], None, 0)
                if "FUV" in meta.detector:
                    exposure_times = exposure_times_fuv
                    dn_unit = DN_UNIT["FUV"]
                    readout_noise = READOUT_NOISE["FUV"]
                    t_obs = aux_times + exposure_times_fuv / 2
                else:
                    exposure_times = exposure_times_nuv
                    dn_unit = DN_UNIT["NUV"]
                    readout_noise = READOUT_NOISE["NUV"]
                    if no_data:
                        # Its own warning covers the missing NUV exposures
                        t_obs_nuv = aux_times
                    elif t_obs_nuv is None:
                        # The archive writes the NUV source filenames of a file without NUV exposures as A0 columns,
                        # which astropy cannot read
                        t_obs_nuv = _nuv_t_obs_from_source_filenames(
                            hdulist[-1].data if np.any(exposure_times > 0 * u.s) else None,
                            exposure_times,
                            aux_times,
                            filename=given,
                        )
                    t_obs = t_obs_nuv
                meta.add("exposure time", exposure_times[steps], None, 0)
                meta.add("exposure FOV center", fov_center[steps], None, 0)
                meta.add("observer radial velocity", obs_vrix[steps], None, 0)
                meta.add("orbital phase", ophaseix[steps], None, 0)
                times = t_obs[steps]
                # All windows in a file share the slit pointing and spatial pixel scale.
                if slit_geometry is None:
                    slit_geometry = _slit_geometry(header, hdulist[-2], steps)
                meta["slit geometry"] = slit_geometry
                meta["slit reference pixel"] = header["CRPIX2"]
                meta["spectral dispersion"] = u.Quantity(header["CDELT1"], header["CUNIT1"])
                meta["slit pixel scale"] = header["CDELT2"] * u.arcsec
                data = hdu.data[steps]
                out_uncertainty = None
                if memmap:
                    # Astropy can remove the scaling keywords when it loads an open HDU's data.
                    meta["BSCALE"], meta["BZERO"] = header.get("BSCALE", 1), header.get("BZERO", 0)
                    data_mask = None
                    if len(filenames) == 1:
                        _, data_mask = _memmap_data_and_mask(data, header)
                    elif not isinstance(filename, fits.HDUList):
                        info = hdu.fileinfo()
                        # Only a plain image stores contiguous pixel rows at the FITS data offset.
                        if type(hdu) is fits.ImageHDU and info["file"].memmap and not info["file"].compression:
                            data = _RasterFile(given, info["datLoc"], data, steps)
                    if np.issubdtype(data.dtype, np.integer):  # the FITS integers, not DN
                        dn_unit = DN_UNIT[f"{meta.detector_band}_UNSCALED"]
                else:
                    _check_scaled(header)
                    saturated = data >= SATURATION_LIMIT.value
                    data_mask = np.isin(data, BAD_PIXEL_VALUES_SCALED) | saturated
                    if uncertainty:
                        out_uncertainty = calculate_uncertainty(data, readout_noise, dn_unit)
                window.store(file_index, "data", data)
                if data_mask is not None:
                    window.store(file_index, "mask", data_mask)
                if out_uncertainty is not None:
                    window.store(file_index, "error", out_uncertainty)
                if not memmap and saturated.any():
                    window.store(file_index, "saturated", saturated)
                window.scans.append((meta, times, dn_unit, given))
    if len(processing_versions) > 1:
        versions = ", ".join(sorted(processing_versions))
        logger.warning(
            f"Raster scans use different IRIS processing versions {versions} (IPRPVER). "
            "For consistent processing, read scans from a single raster archive."
        )
    return RasterCollection(
        [(name, window.cube(observer)) for name, window in data_dict.items()],
        aligned_axes=(0, 1, 2),
    )
