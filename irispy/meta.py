import textwrap
import warnings
from copy import copy
from types import MappingProxyType
from typing import override

import dask.array as da
import numpy as np

import astropy.units as u
from astropy.constants import R_sun as _R_SUN
from astropy.coordinates import SkyCoord
from astropy.nddata import block_reduce

from ndcube.meta import NDMeta
from sunpy.coordinates import Helioprojective, get_earth
from sunpy.coordinates.utils import get_heliocentric_angle
from sunpy.time import parse_time
from sunpy.util.exceptions import SunpyUserWarning

from irispy.lines import get_lines

__all__ = ["BaseMeta", "MosaicMeta", "SGMeta", "SJIMeta"]


def _drop_binned_samples(meta, binned):
    # ndcube keeps the original arrays but no longer links them to the binned axes.
    if "slit row" in meta.axes and "slit row" not in binned.axes:
        del binned["slit row"]
    if "saturated" in meta.axes and "saturated" not in binned.axes:
        axes = meta.axes["saturated"]
        factors = meta.data_shape[axes] // binned.data_shape[axes]
        flags = meta["saturated"]
        if isinstance(flags, da.Array):  # block_reduce would read every exposure
            flags = da.coarsen(np.any, flags, dict(enumerate(factors)))
        else:
            flags = block_reduce(flags, factors, func=np.any)
        binned.add("saturated", flags, axes=axes, overwrite=True)
    return binned


def _mu(center):
    """
    Cosine of the heliocentric angle at the helioprojective ``center``.
    """
    # sunpy warns when every point is off the disk, where mu is NaN
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SunpyUserWarning)
        return np.cos(get_heliocentric_angle(center)).to_value(u.one)


def _observing_mode_id(header):
    obsid = header.get("OBSID")
    # Aligned AIA and SOT files use DATE_TIME_OBSID, which int() would read as one number.
    return int(str(obsid).split("_")[-1]) if obsid else None


class BaseMeta(NDMeta):
    """
    Metadata of a Level 2 file, read from its primary FITS header.

    The cubes from `irispy.io.read_observation` carry this dictionary as ``cube.meta``.
    Its properties give common keywords descriptive names, units and types.
    A property that reads one keyword returns `None` when that keyword is missing or blank.
    Derived properties require their input keywords.

    Pixel counts and detector summing factors describe the original file, even after
    slicing or rebinning. Missing pixels include padding at the edges.
    Entries with a value for each exposure are sliced with the cube (see `ndcube.meta.NDMeta`).

    Parameters
    ----------
    header : `astropy.io.fits.Header` or `dict`
        The primary header of the Level 2 file.
    **kwargs
        Passed to `ndcube.meta.NDMeta`.

    Notes
    -----
    The properties are in these groups.

    * The file: `fits_header`, `processing_level`, `data_type`, `data_unit`, `data_status`,
      `build_version`, `reformat_version`, `reformat_date`.
    * The instrument: `instrument`, `observatory`, `camera`, `detector`, `detector_band`,
      `wavelength_range`, `rest_wavelength`.
    * The times: `date_start`, `date_end`, `cadence_planned_average`,
      `cadence_planned_stddev`, `cadence_executed_average`, `cadence_executed_stddev`.
    * The observing mode: `observing_mode_id`, `observing_mode_description`, `observing_label`,
      `observing_title`, `observation_start`, `observation_end`, `lut_id`,
      `automatic_exposure_control_enabled`, `exposure_time_average`,
      `exposure_time_min`, `exposure_time_max`.
    * The pointing and the Sun: `fov_center`, `fov_width_x`, `fov_width_y`,
      `sun_angular_radius`, `distance_to_sun`, `observer_radial_velocity`, `mu`,
      `roll_angle`, `high_latitude_zone_code`, `mostly_in_saa`.
    * The raster: `number_of_unique_raster_positions`, `number_of_raster_repetitions`,
      `number_of_exposures`, `exposures_per_position`, `number_of_exposures_in_observation`,
      `number_of_missing_observation_files`, `exposure_control_triggers_in_raster`,
      `exposure_control_triggers_in_observation`.
    * Statistics of the data: `file_mean`, `file_rms`, `file_median`, `file_min`, `file_max`,
      `file_recorded_pixels`, `file_missing_pixels`, `file_percent_present`,
      `file_saturated_pixels`, `file_spikes`.
    """

    _iwin = 1

    def __init__(self, header, **kwargs) -> None:
        super().__init__(header, **kwargs)
        self._fits_header = header

    def __repr__(self) -> str:
        return f"{object.__repr__(self)}\n{self!s}"

    @property
    @override
    def slice(self):
        # Other entries, such as the slit-jaw frame headers, are copied, so that a slice can be edited on its own.
        keys = self.keys() & {"scan headers", "saturated"}
        if not keys:
            return super().slice
        meta = copy(self)
        for key in keys:
            meta[key] = _SliceView(self[key])
        return super(BaseMeta, meta).slice

    @override
    def rebin(self, bin_shape):
        return _drop_binned_samples(self, super().rebin(bin_shape))

    def _nonblank(self, key):
        # Aligned AIA and Hinode files leave some IRIS fields blank. Keep numeric zeros.
        value = self.get(key)
        if isinstance(value, str):
            return value.strip() or None
        return value

    def _construct_time(self, key):
        val = self.get(key)
        # SOT-SP dates can use SolarSoft's "8-Jan-2016 19:13:48.658" format.
        return parse_time(val, scale="utc") if val is not None and str(val).strip() else None

    def _quantity(self, key, unit):
        """
        The header value in ``unit``, or `None` if blank or missing.
        """
        val = self._nonblank(key)
        return None if val is None else np.asarray(val, dtype=float) * unit

    @property
    def fits_header(self):
        """
        The primary header of the file.

        It is an `astropy.io.fits.Header` for the cubes from
        `irispy.io.read_observation`.
        """
        return self._fits_header

    @property
    def detector(self):
        return self._nonblank(f"TDET{self._iwin}")

    @property
    def instrument(self):
        return self._nonblank("INSTRUME")

    @property
    def observatory(self):
        return self._nonblank("TELESCOP")

    @property
    def processing_level(self):
        level = self._nonblank("DATA_LEV")
        return None if level is None else int(level)

    @property
    def camera(self):
        """
        Camera ID in the primary header (1 for FUV, 2 for NUV or SJI).

        Use `detector` for the selected window.
        """
        return self._nonblank("CAMERA")

    @property
    def sun_angular_radius(self):
        """
        Apparent angular radius of the Sun at the observer location.
        """
        rsun = self._quantity("RSUN_OBS", u.arcsec)
        if rsun is not None:
            return rsun
        dsun = self.distance_to_sun
        if dsun is None:
            return None
        return np.arcsin(_R_SUN / dsun).to(u.arcsec)

    @property
    def observer_radial_velocity(self):
        """
        Radial velocity of the observer relative to the Sun (m/s).

        For rasters and slit-jaw images this is the velocity of each exposure
        (``OBS_VRIX``), which the readers store as ``meta["observer radial velocity"]``.
        `None` if the file has no velocity.
        """
        velocity = self._quantity("OBS_VR", u.m / u.s)
        if velocity is None:
            velocity = self.get("observer radial velocity")
        return velocity

    @property
    def distance_to_sun(self):
        # SOT files use DSUN_OBS = 0 for an unknown distance.
        return self._quantity("DSUN_OBS", u.m).to(u.AU) if np.any(self.get("DSUN_OBS")) else None

    @property
    def date_start(self):
        """
        Start of the data in this file (``DATE_OBS``).
        """
        return self._construct_time("DATE_OBS")

    @property
    def date_end(self):
        return self._construct_time("DATE_END")

    @property
    def cadence_planned_average(self):
        """
        Mean planned cadence in seconds.
        """
        return self._quantity("CADPL_AV", u.s)

    @property
    def cadence_planned_stddev(self):
        """
        Standard deviation of the planned cadence in seconds.
        """
        return self._quantity("CADPL_DV", u.s)

    @property
    def cadence_executed_average(self):
        """
        Mean cadence reported in the header (``CADEX_AV``), in seconds.

        For a scanning raster this is the raster cadence. For sit-and-stare observations
        and slit-jaw images it is the exposure cadence.
        """
        return self._quantity("CADEX_AV", u.s)

    @property
    def cadence_executed_stddev(self):
        """
        Standard deviation of the measured cadence in seconds.
        """
        return self._quantity("CADEX_DV", u.s)

    @property
    def observing_mode_id(self):
        return _observing_mode_id(self)

    # ---------- IRIS-specific metadata properties ----------
    @property
    def observing_mode_description(self):
        return self._nonblank("OBS_DESC")

    @property
    def observation_start(self):
        """
        Start of the whole observation, estimated from the time of its first recorded
        exposure.

        It is not the planned start.
        """
        # irisl12_getkeywords.pro: DATE_OBS of the first exposure it has, minus the planned offset of that exposure
        return self._construct_time("STARTOBS")

    @property
    def observation_end(self):
        """
        End of the whole observation, estimated from the time of its last recorded
        exposure.

        It is not the planned end.
        """
        # irisl12_getkeywords.pro: DATE_OBS of the last exposure it has, plus the planned time from there to the end
        return self._construct_time("ENDOBS")

    @property
    def mostly_in_saa(self):
        """
        Whether IRIS spent most of the observation in the South Atlantic Anomaly.

        A short passage can still occur when this is `False`. A blank or missing ``SAA``
        flag gives `None`.
        """
        flag = self._nonblank("SAA")
        return None if flag is None else int(flag) == 1

    @property
    def roll_angle(self):
        """
        Satellite roll from solar north.
        """
        return self._quantity("SAT_ROT", u.deg)

    @property
    def exposure_control_triggers_in_observation(self):
        """
        Number of times automatic exposure control triggered during the observation.
        """
        return self._nonblank("AECNOBS")

    @property
    def exposure_control_triggers_in_raster(self):
        """
        Number of times automatic exposure control was triggered during this raster.
        """
        return self._nonblank("AECNRAS")

    @property
    def number_of_unique_raster_positions(self):
        """
        Number of unique positions in raster.
        """
        return self._nonblank("NRASTERP")

    @property
    def number_of_raster_repetitions(self):
        """
        Total number of raster repetitions reported in the header (``RASNRPT``).
        """
        return self._nonblank("RASNRPT")

    @property
    def wavelength_range(self):
        """
        First and last wavelength of the spectral window or passband.
        """
        wmin, wmax = self.get(f"TWMIN{self._iwin}"), self.get(f"TWMAX{self._iwin}")
        if wmin is None or wmax is None:
            return None
        return [wmin, wmax] * u.AA

    @property
    def detector_band(self):
        """
        Detector band - ``'FUV'``, ``'NUV'``, or ``'SJI'``.
        """
        det_upper = self.detector.upper()
        return next(
            (band for band in ("FUV", "NUV", "SJI") if det_upper.startswith(band)),
            det_upper,
        )

    @property
    def rest_wavelength(self):
        """
        Rest wavelength of the spectral line for this window.

        `None` when the window has no usable ``TWAVE`` keyword.
        """
        twave = self.get(f"TWAVE{self._iwin}")
        # SOT files use TWAVE1 = 0 for an unspecified wavelength.
        if not twave:
            return None
        try:
            return float(twave) * u.AA
        except (TypeError, ValueError):
            return None

    @property
    def fov_width_y(self):
        """
        Width of the field of view along Y, which is along the slit.
        """
        return self._quantity("FOVY", u.arcsec)

    @property
    def fov_width_x(self):
        """
        Width of the field of view along X, which is across the slit.
        """
        return self._quantity("FOVX", u.arcsec)

    @property
    def fov_center(self):
        """
        Center of the field of view, as seen from Earth at `date_start`.

        It is `None` if the header has no pointing.
        """
        if self.get("XCEN") is None:
            return None
        return SkyCoord(
            Tx=self.get("XCEN"),
            Ty=self.get("YCEN"),
            unit=u.arcsec,
            frame=Helioprojective,
            observer="earth",
            obstime=self.date_start,
        )

    @property
    def mu(self):
        """
        Cosine of the angle between the line of sight and the local vertical at
        `fov_center`.

        `fov_center` is the pointing in the header (``XCEN``, ``YCEN``), so a cropped or
        sliced cube keeps the value of the full field of view. The value is 1 at disk
        center, 0 at the limb and NaN off the disk. It is `None` if the header has no
        pointing.

        For mu at each pixel, use `sunpy.coordinates.utils.get_heliocentric_angle` with
        the coordinates of the cube. Slice the cube first, as this is slow for a whole
        slit-jaw cube:

        .. code-block:: python

            np.cos(get_heliocentric_angle(cube[0].axis_world_coords("lon")[0]))
        """
        center = self.fov_center
        return None if center is None else _mu(center)

    @property
    def automatic_exposure_control_enabled(self):
        """
        Whether automatic exposure control was enabled, or `None` if the header has no
        ``IAECFLAG``.
        """
        flag = self._nonblank("IAECFLAG")
        return None if flag is None else flag == "YES"

    @property
    def high_latitude_zone_code(self):
        """
        High-latitude zone of the Earth in which IRIS spent most of the observation
        (``HLZ``).

        It is 1 for the northern zone, 2 for the southern zone and 0 for neither. A
        blank or missing keyword gives `None`.
        """
        # build_lev1_iris.c of the JSOC sets the code, and irisl12_getkeywords.pro takes its most common value
        return self._nonblank("HLZ")

    @property
    def exposure_time_average(self):
        """
        Mean exposure duration (shutter open time).
        """
        return self._quantity("EXPTIME", u.s)

    @property
    def exposure_time_min(self):
        """
        Minimum exposure duration in this raster/SJI.
        """
        return self._quantity("EXPMIN", u.s)

    @property
    def exposure_time_max(self):
        """
        Maximum exposure duration in this raster/SJI.
        """
        return self._quantity("EXPMAX", u.s)

    @property
    def data_type(self):
        """
        Type of data, such as ``'Intensity'``.
        """
        return self._nonblank("BTYPE")

    @property
    def data_unit(self):
        """
        Unit of the data values.
        """
        return self._nonblank("BUNIT")

    @property
    def data_status(self):
        """
        Processing status.
        """
        return self._nonblank("STATUS")

    @property
    def build_version(self):
        """
        Build version from ``jsoc_version.h``.
        """
        return self._nonblank("BLD_VERS")

    @property
    def reformat_version(self):
        """
        Version of the software that reformatted the data to Level 2.
        """
        return self._nonblank("VER_RF2")

    @property
    def reformat_date(self):
        """
        Date of reformatting to Level 2.
        """
        return self._construct_time("DATE_RF2")

    @property
    def observing_label(self):
        """
        Observing list string.
        """
        return self._nonblank("OBSLABEL")

    @property
    def observing_title(self):
        """
        Title given by the planner.
        """
        return self._nonblank("OBSTITLE")

    @property
    def lut_id(self):
        """
        Look-up table ID.
        """
        return self._nonblank("LUTID")

    @property
    def number_of_exposures(self):
        """
        Number of exposures in this raster/SJI.
        """
        return self._nonblank("NEXP")

    @property
    def exposures_per_position(self):
        """
        Number of exposures per raster position reported in the header (``NEXP_PRP``).
        """
        return self._nonblank("NEXP_PRP")

    @property
    def number_of_exposures_in_observation(self):
        """
        Expected total number of exposures in the whole observation.
        """
        return self._nonblank("NEXPOBS")

    @property
    def number_of_missing_observation_files(self):
        """
        Number of missing Level 1 files in the whole observation.
        """
        return self._nonblank("MISSOBS")

    @property
    def file_saturated_pixels(self):
        """
        Saturated pixel count from the FITS ``NSATPIX`` keyword.

        The number of pixels flagged in ``cube.meta["saturated"]`` can differ. See
        :ref:`irispy-tutorial-saturated-data`.
        """
        return self._nonblank("NSATPIX")

    @property
    def file_spikes(self):
        """
        Number of pixels in the file identified as noise (cosmic-ray) spikes.
        """
        return self._nonblank("NSPIKES")

    @property
    def file_recorded_pixels(self):
        """
        Number of pixels recorded across all windows in the original file.
        """
        return self._nonblank("DATAVALS")

    @property
    def file_missing_pixels(self):
        """
        Number of pixels the file reports as missing, including edge padding.
        """
        return self._nonblank("MISSVALS")

    @property
    def file_percent_present(self):
        """
        Percentage of pixels recorded across all windows in the original file.
        """
        return self._nonblank("PERCENTD")

    @property
    def file_mean(self):
        """
        Mean value of all pixels in the file.
        """
        return self._nonblank("DATAMEAN")

    @property
    def file_rms(self):
        """
        RMS deviation from the mean value of all pixels in the file.
        """
        return self._nonblank("DATARMS")

    @property
    def file_median(self):
        """
        Median value of all pixels in the file.
        """
        return self._nonblank("DATAMEDN")

    @property
    def file_min(self):
        """
        Minimum value of all pixels in the file.

        For IRIS data, it is calculated before the pipeline sets all values below -199
        DN to -199 DN.
        """
        return self._nonblank("DATAMIN")

    @property
    def file_max(self):
        """
        Maximum value of all pixels in the file.
        """
        return self._nonblank("DATAMAX")


class SJIMeta(BaseMeta):
    """
    Metadata of an IRIS slit-jaw image file (also AIA and Hinode/SOT files).

    In addition to the properties of `~irispy.meta.BaseMeta`, images have `passband`,
    `x_summing_factor`, `y_summing_factor` and `number_of_missing_frames`.

    Parameters
    ----------
    header : `astropy.io.fits.Header` or `dict`
        The primary header of the file.
    **kwargs
        Passed to `ndcube.meta.NDMeta`.
    """

    def __str__(self) -> str:
        return textwrap.dedent(
            f"""
                SJIMeta
                -------
                Observatory:     {self.observatory}
                Instrument:      {self.instrument}
                Detector:        {self.detector}
                Passband:        {self.passband}
                Wavelengths:     {self.wavelength_range}
                Dimensions:      {self.data_shape}
                Date:            {self.date_start}
                OBS ID:          {self.observing_mode_id}
                OBS description: {self.observing_mode_description}
                """,
        )

    @property
    def passband(self):
        """
        Passband without the ``SJI_`` prefix, such as ``"1330"``.

        For AIA and Hinode/SOT files it is the name of the channel or filter, such as
        ``"1700"``.
        """
        return self._nonblank("TDESC1").replace("SJI_", "")

    @property
    def x_summing_factor(self):
        """
        Number of detector pixels summed along the image X axis.
        """
        return self._nonblank("SUMSPTRL")

    @property
    def y_summing_factor(self):
        """
        Number of detector pixels summed along the image Y axis.
        """
        return self._nonblank("SUMSPAT")

    @property
    def number_of_missing_frames(self):
        """
        Number of missing frames in the original slit-jaw file.
        """
        return self._nonblank("MISSRAS")


class _SliceView:
    """
    Wrapper that lets ndcube slice a FITS header or array without copying it first.
    """

    def __init__(self, value):
        self.value = value
        self.shape = getattr(value, "shape", ())

    def __len__(self):
        return len(self.value)

    def __deepcopy__(self, memo):
        # NDMeta copies all values before slicing the ones that still have axes.
        return self.value

    def __getitem__(self, item):
        return self.value[item]


class _SpectralMeta(BaseMeta):
    @property
    def spatial_summing_factor(self):
        """
        Number of detector pixels summed along the slit.
        """
        return self._nonblank("SUMSPAT")

    @property
    def spectral_summing_factor(self):
        """
        Number of detector pixels summed along the wavelength axis.
        """
        if "fuv" in self.detector.lower():
            return self._nonblank("SUMSPTRF")
        return self._nonblank("SUMSPTRN")


class SGMeta(_SpectralMeta):
    """
    Metadata of one spectral window of an IRIS raster file.

    The statistics in `~irispy.meta.BaseMeta` describe the whole file.
    For example, `~irispy.meta.BaseMeta.file_mean` covers all windows and
    `window_mean` covers the selected window.
    A keyword that differs between scans has one value per scan, and slicing the cube
    also slices these values.

    * The scan: `observer_coordinate`, `exposure_mu`, `number_of_spectral_windows`, `raster_repetition`,
      `raster_type_index`, `number_of_raster_types`, `number_of_missing_raster_files`.
    * The steps: `step_size_average`, `step_size_stddev`, `step_time_average`, `step_time_stddev`.
    * The detector: `spatial_summing_factor`, `spectral_summing_factor`.
    * The window: `spectral_window`, `window_nominal_wavelength`, `window_recorded_pixels`,
      `window_missing_pixels`, `window_percent_present`, `window_mean`, `window_rms`, `window_median`, `window_min`,
      `window_max`, `window_saturated_pixels`, `window_spikes`.

    All windows and slices of a raster, and the maps made from them, share the original FITS headers.
    Slices also share the saturation flags. To edit these for one cube or map only, make a copy first
    with ``copy.deepcopy(cube)``.

    Parameters
    ----------
    header : `astropy.io.fits.Header` or `dict`
        The primary header of the file.
    spectral_window : `str`
        Full name of the spectral window in the header, such as ``"Mg II k 2796"``.
    **kwargs
        Passed to `ndcube.meta.NDMeta`.

    Raises
    ------
    ValueError
        If the header has no window with that name.
    """

    def __init__(self, header, spectral_window, **kwargs) -> None:
        super().__init__(header, **kwargs)
        windows = self._window_extensions(header)
        if spectral_window not in windows:
            msg = f"Unknown spectral window {spectral_window!r}. Choose one of {list(windows)}."
            raise ValueError(msg)
        self._iwin = windows[spectral_window]

    @staticmethod
    def _window_extensions(header):
        return {header[f"TDESC{i}"]: i for i in range(1, header["NWIN"] + 1)}

    @property
    def fits_header(self):
        """
        The primary FITS header of each scan, or a single header after selecting a scan.
        """
        return self.get("scan headers", self._fits_header)

    @property
    def original_meta(self):
        if "scan headers" not in self:
            return super().original_meta
        if "scan headers" in self.axes:
            headers = self.fits_header
            return MappingProxyType({k: tuple(h.get(k) for h in headers) for k in headers[0]})
        return MappingProxyType(self.fits_header)

    @property
    def spectral_window(self):
        """
        Name of the spectral window, such as ``"Mg II k 2796"``.
        """
        return self._nonblank(f"TDESC{self._iwin}")

    @property
    def window_nominal_wavelength(self):
        """
        Nominal wavelength of the selected window from the FITS header.
        """
        return super().rest_wavelength

    @property
    def rest_wavelength(self):
        """
        Rest wavelength of the window's line from the IRIS line catalog.

        Continuum windows such as ``'2832'`` use `window_nominal_wavelength`. Both
        properties are `None` if the header has no usable wavelength.

        Maps of moments, fits, red-blue asymmetry, non-thermal velocity, Mg II features
        and burst labels store the value that was used as ``meta["rest wavelength"]``,
        and this property returns it.
        """
        if "rest wavelength" in self:
            return self["rest wavelength"]
        twave = self.window_nominal_wavelength
        if twave is None:
            return None
        # TWAVE is a rounded planning value, at most 0.152 Å from the line of its window (Mg II k) in real files.
        # The TWAVE of a continuum window is at least 5.34 Å from a published line (2786 Å to Mg II 2791.599 Å).
        # A search within 1 Å therefore finds the line of a window and nothing for a continuum window.
        lines = get_lines(twave + [-1, 1] * u.AA, published_only=True)["wavelength"]
        if not len(lines):
            return twave
        return lines[np.argmin(np.abs(lines - twave))]

    @property
    def observer_coordinate(self):
        """
        Earth's position at the start of each scan, used as the IRIS observer location.
        """
        date = self.date_start
        return get_earth(self.observation_start if date is None else date)

    @property
    def exposure_mu(self):
        """
        `~irispy.meta.BaseMeta.mu` at the center of the field of view of each exposure.

        It is calculated from ``meta["exposure FOV center"]``, which has the same step
        order as the cube. It is `None` if that entry is missing.
        """
        center = self.get("exposure FOV center")
        return None if center is None else _mu(center)

    @property
    def number_of_spectral_windows(self):
        """
        Number of spectral windows in this observation.
        """
        return self._nonblank("NWIN")

    @property
    def raster_repetition(self):
        """
        Current raster repetition counter.
        """
        return self._nonblank("RASRPT")

    @property
    def step_size_average(self):
        """
        Average of the basic raster step size, in arcsec.
        """
        return self._quantity("STEPS_AV", u.arcsec)

    @property
    def step_size_stddev(self):
        """
        Standard deviation of the basic raster step size, in arcsec.
        """
        return self._quantity("STEPS_DV", u.arcsec)

    @property
    def step_time_average(self):
        """
        Average of the basic raster step time, in seconds.
        """
        return self._quantity("STEPT_AV", u.s)

    @property
    def step_time_stddev(self):
        """
        Standard deviation of the basic raster step time, in seconds.
        """
        return self._quantity("STEPT_DV", u.s)

    @property
    def raster_type_index(self):
        """
        Raster type number.
        """
        return self._nonblank("RASTYPDX")

    @property
    def number_of_raster_types(self):
        """
        Total number of raster types.
        """
        return self._nonblank("RASTYPNX")

    @property
    def number_of_missing_raster_files(self):
        """
        Number of missing Level 1 files in this raster.
        """
        return self._nonblank("MISSRAS")

    @property
    def window_recorded_pixels(self):
        """
        Number of pixels recorded in this spectral window in the original file.
        """
        return self._nonblank(f"TDVALS{self._iwin}")

    @property
    def window_missing_pixels(self):
        """
        Number of missing pixels in this spectral window, including edge padding.
        """
        return self._nonblank(f"TMISSV{self._iwin}")

    @property
    def window_percent_present(self):
        """
        Percentage of pixels recorded in this spectral window in the original file.
        """
        return self._nonblank(f"TPCTD{self._iwin}")

    @property
    def window_mean(self):
        """
        Mean value of all pixels in this spectral window.
        """
        return self._nonblank(f"TDMEAN{self._iwin}")

    @property
    def window_rms(self):
        """
        RMS deviation from the mean value of all pixels in this spectral window.
        """
        return self._nonblank(f"TDRMS{self._iwin}")

    @property
    def window_median(self):
        """
        Median value of all pixels in this spectral window.
        """
        return self._nonblank(f"TDMEDN{self._iwin}")

    @property
    def window_min(self):
        """
        Minimum value of all pixels in this spectral window.
        """
        return self._nonblank(f"TDMIN{self._iwin}")

    @property
    def window_max(self):
        """
        Maximum value of all pixels in this spectral window.
        """
        return self._nonblank(f"TDMAX{self._iwin}")

    @property
    def window_saturated_pixels(self):
        """
        Number of saturated pixels in this spectral window.
        """
        return self._nonblank(f"TSATPX{self._iwin}")

    @property
    def window_spikes(self):
        """
        Number of pixels identified as noise spikes in this spectral window.
        """
        return self._nonblank(f"TSPIKE{self._iwin}")

    def __str__(self) -> str:
        return textwrap.dedent(
            f"""
                SGMeta
                ------
                Observatory:     {self.observatory}
                Instrument:      {self.instrument}
                Detector:        {self.detector}
                Spectral window: {self.spectral_window}
                Wavelengths:     {self.wavelength_range}
                Dimensions:      {self.data_shape}
                Date:            {self.date_start}
                OBS ID:          {self.observing_mode_id}
                OBS description: {self.observing_mode_description}
                """,
        )


class MosaicMeta(_SpectralMeta):
    """
    Metadata of an IRIS full-disk mosaic.

    A mosaic file has only a few of the Level 2 keywords. Only `fits_header`, `detector`,
    `detector_band`, `rest_wavelength`, `date_start`, `date_end`, `observing_mode_id`,
    `exposure_time_average`, `spatial_summing_factor` and `spectral_summing_factor` have a
    value. The other properties of `~irispy.meta.BaseMeta` are `None`.

    Parameters
    ----------
    header : `astropy.io.fits.Header` or `dict`
        The primary header of the mosaic file.
    **kwargs
        Passed to `ndcube.meta.NDMeta`.
    """

    def __str__(self) -> str:
        return textwrap.dedent(
            f"""
                MosaicMeta
                ----------
                Detector:        {self.detector}
                Rest wavelength: {self.rest_wavelength}
                Dimensions:      {self.data_shape}
                Date:            {self.date_start} -- {self.date_end}
                OBS ID:          {self.observing_mode_id}
                """,
        )

    @property
    def rest_wavelength(self):
        """
        ``meta["rest wavelength"]`` if a map of the mosaic stores it, or the wavelength
        of the mosaic window (``LAMREF``).
        """
        return self.get("rest wavelength", self._quantity("LAMREF", u.AA))

    @property
    def detector(self):
        """
        ``'FUV'`` or ``'NUV'``, from the wavelength of the mosaic window (``LAMREF``).
        """
        return "NUV" if self._quantity("LAMREF", u.AA) > 200 * u.nm else "FUV"
