from copy import copy, deepcopy
from pathlib import Path
from contextlib import nullcontext

import numpy as np

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import StdDevUncertainty
from astropy.time import Time, TimeDelta
from astropy.wcs import WCS

from sunpy import log as logger
from sunpy.coordinates.ephemeris import get_body_heliographic_stonyhurst
from sunpy.coordinates.frames import Helioprojective
from sunpy.coordinates.wcs_utils import _set_wcs_aux_obs_coord

from irispy._gwcs import _create_raster_gwcs
from irispy.io._level2 import _check_level2
from irispy.io._mask import _check_scaled, _memmap_data_and_mask
from irispy.meta import SGMeta
from irispy.spectrograph import RasterCollection, SpectrogramCube, SpectrogramCubeSequence
from irispy.utils import calculate_uncertainty
from irispy.utils.constants import BAD_PIXEL_VALUES_SCALED, DN_UNIT, READOUT_NOISE, SATURATION_LIMIT

__all__ = ["read_spectrograph_lvl2"]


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


def _create_tabular_wcs(header, slit_geometry, *, date_obs):
    """
    Create a FITS-TAB WCS from the two ends of each exposure's slit.
    """
    header = copy(header)
    # FITS-TAB does not convert table units, and celestial WCS values must be degrees.
    arcsec_to_deg = u.arcsec.to(u.deg)
    spatial_pixels = np.array([1, header["NAXIS2"]], dtype=float)
    spatial_offsets = spatial_pixels - header["CRPIX2"]
    x, y, dx, dy = slit_geometry
    longitude = x[:, None] + dx[:, None] * spatial_offsets
    latitude = y[:, None] + dy[:, None] * spatial_offsets
    coordinates = np.stack((latitude, longitude), axis=-1) * arcsec_to_deg

    spatial_index = (header["CRVAL2"] + header["CDELT2"] * (spatial_pixels - header["CRPIX2"])) * arcsec_to_deg
    table_data = np.array(
        [(coordinates, spatial_index)],
        dtype=[
            ("COORDS", float, coordinates.shape),
            ("SPATIAL", float, spatial_index.shape),
        ],
    )
    table = fits.BinTableHDU(table_data, name="WCS-TABLE")
    table.header["TUNIT1"] = "deg"
    table.header["TUNIT2"] = "deg"

    header["CTYPE2"] = "HPLT-TAB"
    header["CTYPE3"] = "HPLN-TAB"
    header["CUNIT2"] = "deg"
    header["CUNIT3"] = "deg"
    header["DATE-OBS"] = date_obs
    header["MJD-OBS"] = Time(date_obs).mjd
    header["CRVAL2"] *= arcsec_to_deg
    header["CDELT2"] *= arcsec_to_deg
    header["CRPIX3"] = 1
    header["CRVAL3"] = 1
    header["CDELT3"] = 1
    for row in range(1, 4):
        for column in range(1, 4):
            header[f"PC{row}_{column}"] = float(row == column)
    for axis in (2, 3):
        header[f"PS{axis}_0"] = table.name
        header[f"PS{axis}_1"] = "COORDS"
        header[f"PV{axis}_3"] = axis - 1
    # The step axis has no index vector: FITS-TAB then indexes COORDS directly by the
    # 1-based step. wcslib searches an index vector linearly, so an explicit 1..N index
    # made every lookup cost O(step).
    header["PS2_2"] = "SPATIAL"

    return WCS(header, fits.HDUList([fits.PrimaryHDU(), table]))


def _with_spectral_axis(wcs, header):
    """
    Return a copy of the FITS-TAB ``wcs`` of a window of the same file, with the
    wavelength axis of ``header``.
    """
    wcs = deepcopy(wcs)
    # In the header's unit: wcslib converts them to SI, as it did those of the header the WCS was built from
    wcs.wcs.cunit[0] = header["CUNIT1"]
    wcs.wcs.crval[0], wcs.wcs.cdelt[0], wcs.wcs.crpix[0] = header["CRVAL1"], header["CDELT1"], header["CRPIX1"]
    wcs.wcs.set()
    wcs.pixel_shape = (header["NAXIS1"], *wcs.pixel_shape[1:])
    return wcs


def read_spectrograph_lvl2(
    filenames,
    *,
    spectral_windows=None,
    uncertainty=False,
    memmap=False,
    revert_v34=False,
):
    """
    Read either a single IRIS Level 2 spectrograph FITS file or a list of them.

    Does not handle tar files.

    Parameters
    ----------
    filenames: `str`, `pathlib.Path`, `astropy.io.fits.HDUList` or a `list` of them
        Files to be read, or files already opened, which are left open. They must all be
        associated with the same OBS ID. They are read in order of their ``DATE_OBS``,
        whatever their order here. Open files with ``do_not_scale_image_data=True`` when using
        ``memmap=True``, and without it otherwise. Open gzipped files with ``decompress_in_memory=True``.
    spectral_windows: iterable of `str` or `str`
        Spectral windows to extract from files.
        Defaults to `None`, which extracts all spectral windows.
    uncertainty : `bool`, optional
        If `True`, compute the uncertainty for the data (slower and uses more memory).
        If ``memmap=True``, the uncertainty is never computed. Defaults to `False`.
    memmap : `bool`, optional
        If `True`, do not load arrays into memory, and only read from the file into memory when
        needed. This option is faster and uses a lot less memory. Because FITS scaling is not done
        on the fly, integer data stay unscaled, in ``DN_IRIS_FUV_UNSCALED`` or
        ``DN_IRIS_NUV_UNSCALED``, not the usual DN.
        The ``-200`` DN fill value and the ``-199`` DN floor that lower pixels are clipped to (the
        raw integers ``-32768`` and ``-32764`` with ``memmap=True``) keep their value and are marked
        in the mask in either mode; with ``memmap=True`` it is a lazy Dask array, computed only for
        the slices that are used.
        With ``memmap=False``, the pixels at the Level 2 ceiling,
        `irispy.utils.constants.SATURATION_LIMIT`, keep their value and are marked in the mask
        and, if there are any, in ``meta["saturated"]`` (see :ref:`irispy-tutorial-saturated-data`).
        Defaults to `False`.
    revert_v34 : `bool`, optional.
        Undo the flipping of the raster step axis made to V34 observations
        (data, mask, uncertainty, WCS, times and per-step metadata).
        Defaults to `False`.

    Returns
    -------
    `irispy.spectrograph.RasterCollection`

    Examples
    --------
    >>> from irispy.data.test import get_test_filepath
    >>> from irispy.io import read_spectrograph_lvl2
    >>> filename = get_test_filepath(
    ...     "sns/iris_l2_20210905_001833_3620258102_raster_t000_r00000_test.fits"
    ... )
    >>> raster = read_spectrograph_lvl2(
    ...     filename, spectral_windows=["Si IV 1403", "Mg II k 2796"]
    ... )
    >>> len(raster), raster["Si IV 1403"][0].shape, raster["Mg II k 2796"][0].shape
    (2, (187, 40, 29), (187, 40, 52))
    >>> raster["Si IV 1403"][0].unit, raster["Mg II k 2796"][0].unit
    (Unit("DN_IRIS_FUV"), Unit("DN_IRIS_NUV"))
    """
    return _read_spectrograph_lvl2(
        filenames,
        spectral_windows=spectral_windows,
        uncertainty=uncertainty,
        memmap=memmap,
        revert_v34=revert_v34,
        use_gwcs=False,
    )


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
            # Stack Dask arrays without reading the mapped pixels.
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
            arrays = {key: np.stack(scans) for key, scans in arrays.items()}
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


def _read_spectrograph_lvl2(
    filenames, *, use_gwcs, spectral_windows=None, uncertainty=False, memmap=False, revert_v34=False
):
    if isinstance(filenames, (str, bytes, Path, fits.HDUList)):
        filenames = [filenames]
    filenames = list(filenames)
    if not filenames:
        msg = "filenames is empty: give at least one raster file"
        raise ValueError(msg)
    if len(filenames) > 1:
        # The sequence follows time whatever the order given, such as that of an unsorted glob.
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
                data_dict = {
                    name: _RasterWindow(len(filenames), memmap=memmap) if use_gwcs else []
                    for name in spectral_windows_req
                }
                base_time = Time(hdulist[0].header["DATE_OBS"] or aux_times[0])
                observer = get_body_heliographic_stonyhurst("Earth", base_time)
                start = hdulist[0].header.get("STARTOBS")
            elif use_gwcs:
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
            ophaseix = hdulist[-2].data[:, hdulist[-2].header["OPHASEIX"]]
            exposure_times_fuv = hdulist[-2].data[:, hdulist[-2].header["EXPTIMEF"]] * u.s
            exposure_times_nuv = hdulist[-2].data[:, hdulist[-2].header["EXPTIMEN"]] * u.s
            t_obs_nuv = None
            slit_geometry = None
            file_wcs = None
            # The meta of each window copies one dict of the primary header: walking its cards is slow
            primary = dict(hdulist[0].header.items())
            for i, window_name in enumerate(spectral_windows_req):
                hdu = hdulist[window_fits_indices[i]]
                header = hdu.header
                window = data_dict[window_name]
                if use_gwcs:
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
                if memmap:  # the data stay the FITS integers, which these scale to DN
                    meta["BSCALE"], meta["BZERO"] = header.get("BSCALE", 1), header.get("BZERO", 0)
                times = t_obs[steps]
                try:
                    if slit_geometry is None:
                        slit_geometry = _slit_geometry(header, hdulist[-2], steps)
                    if use_gwcs:
                        meta["slit geometry"] = slit_geometry
                        meta["slit reference pixel"] = header["CRPIX2"]
                        meta["spectral dispersion"] = u.Quantity(header["CDELT1"], header["CUNIT1"])
                        meta["slit pixel scale"] = header["CDELT2"] * u.arcsec
                    else:
                        # Building the FITS-TAB WCS is most of the read, and the windows of a raster file differ only in
                        # NAXIS1, CRVAL1, CDELT1 and CRPIX1 (3374 files of 20 observations, 2013-2026, checked)
                        if file_wcs is None:
                            file_wcs = _create_tabular_wcs(header, slit_geometry, date_obs=base_time.utc.isot)
                        wcs = _with_spectral_axis(file_wcs, header)
                except Exception as e:
                    if use_gwcs:
                        raise
                    logger.warning(f"Skipping window {window_name} in {given} because its WCS could not be built: {e}")
                    continue
                data = hdu.data[steps]
                out_uncertainty = None
                if memmap:
                    mapped, data_mask = _memmap_data_and_mask(data, header)
                    # Stacking NumPy views would copy every file into memory.
                    if use_gwcs and len(filenames) > 1:
                        data = mapped
                    if np.issubdtype(data.dtype, np.integer):  # the FITS integers, not DN
                        dn_unit = DN_UNIT[f"{meta.detector_band}_UNSCALED"]
                else:
                    _check_scaled(header)
                    saturated = data >= SATURATION_LIMIT.value
                    data_mask = np.isin(data, BAD_PIXEL_VALUES_SCALED) | saturated
                    if uncertainty:
                        out_uncertainty = calculate_uncertainty(data, readout_noise, dn_unit)
                if use_gwcs:
                    window.store(file_index, "data", data)
                    window.store(file_index, "mask", data_mask)
                    if out_uncertainty is not None:
                        window.store(file_index, "error", out_uncertainty)
                    if not memmap and saturated.any():
                        window.store(file_index, "saturated", saturated)
                    window.scans.append((meta, times, dn_unit, given))
                    continue
                if not memmap and saturated.any():
                    meta.add("saturated", saturated, "Pixels at the level 2 ceiling, also masked", (0, 1, 2))
                if out_uncertainty is not None:
                    out_uncertainty = StdDevUncertainty(out_uncertainty)
                _set_wcs_aux_obs_coord(wcs, observer)
                cube = SpectrogramCube(
                    data,
                    wcs=wcs,
                    uncertainty=out_uncertainty,
                    unit=dn_unit,
                    meta=meta,
                    mask=data_mask,
                )
                cube.extra_coords.add("time", 0, times, physical_types="time")
                window.append(cube)
    if use_gwcs:
        return RasterCollection(
            [(name, window.cube(observer)) for name, window in data_dict.items()],
            aligned_axes=(0, 1, 2),
        )
    window_data_pairs = [
        (window_name, SpectrogramCubeSequence(data_dict[window_name], common_axis=0, meta=hdulist[0].header))
        for window_name in spectral_windows_req
    ]
    return RasterCollection(window_data_pairs, aligned_axes=(0, 1, 2))
