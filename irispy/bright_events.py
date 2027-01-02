"""
Detection of compact bright events, such as UV bursts, in IRIS spectra and slit-jaw
images.
"""

import warnings
from copy import deepcopy

import numpy as np
from scipy import ndimage

import astropy.units as u
from astropy.table import QTable, vstack
from astropy.time import Time

from irispy._pixels import _in_memory, _missing_pixels
from irispy._spectral import (
    _to_unit,
    check_velocity_range,
    make_map_cube,
    make_spatial_template,
    resolve_rest_wavelength,
)
from irispy._wcs import _wavelength_indices
from irispy.constants import DN_UNIT
from irispy.mosaic import MosaicCube
from irispy.response import _interpolated_effective_area, get_response

__all__ = ["find_bright_image_events", "find_bright_spectral_events"]

_SI_IV = 1402.77 * u.AA
# The default threshold of 500 DN/s was chosen for this observation, which is summed by 2 in wavelength
_REFERENCE_TIME = Time("2013-10-22T21:00")
_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


@u.quantity_input
def find_bright_spectral_events(
    cube,
    *,
    threshold=None,
    rest_wavelength: u.AA = None,
    velocity_range: u.km / u.s = (-50, 50) * u.km / u.s,
    max_mean_to_median=10,
):
    """
    Find compact bright events, such as UV bursts, in the spectra of one line.

    A step and slit row is part of an event if the mean intensity within ``velocity_range`` is
    at least ``threshold`` and less than ``max_mean_to_median`` times the median of the same pixels.
    The second condition rejects particle hits.

    Neighboring pixels, including diagonal neighbors, form one event within a scan.
    In sit-and-stare data, adjacent steps are consecutive exposures.
    Saturated pixels are used at their recorded value (see :ref:`irispy-tutorial-saturated-data`).
    Other masked pixels are left out, and so are all masked pixels of binned data.

    Parameters
    ----------
    cube : `~irispy.spectrograph.SGCube`
        Level 2 spectra of one window, in DN or in photons, with axes (step, slit, wavelength)
        or (scan, step, slit, wavelength). To select one step across all scans,
        keep the step axis with a slice such as ``cube[:, 5:6]``.
    threshold : `~astropy.units.Quantity`, optional
        Threshold for the mean intensity per wavelength pixel, such as ``80 * u.DN / u.s``. Only the
        default is scaled for summing. ``u.DN`` means the DN of the data. Any other unit must be convertible to
        ``DN_UNIT[band] / u.s``, with ``DN_UNIT`` from `irispy.constants`.
        Only Si IV 1402.77 Å has a default, which comes from ``iris_burst_check.pro``: 500 DN/s for data
        of 2013-10-22 21:00 that are summed by 2 in wavelength and not along the slit. The default is
        scaled to the summing of the data and to the effective area on the date of the first selected scan.
    rest_wavelength : `~astropy.units.Quantity`, optional
        Rest wavelength of the line. Pass it if the :ref:`default rest wavelength <irispy-default-rest-wavelength>`
        is ambiguous or unavailable.
    velocity_range : `~astropy.units.Quantity`, optional
        ``(lower, upper)`` Doppler velocities relative to ``rest_wavelength``. The pixels between them,
        ends included, are averaged, except those below -10 DN, as in IDL.
    max_mean_to_median : `float` or `None`, optional
        Largest ratio of the mean to the median of these pixels. A larger ratio counts as a particle hit.
        `None` turns the test off.

    Returns
    -------
    labels : `~irispy.spectrograph.SGCube`
        Map of event labels with axes (step, slit row), or (scan, step, slit row) for a
        four-dimensional window. Events are numbered from 1 across all scans.
        Pixels outside events have label 0.
    events : `~astropy.table.QTable`
        One row per event: ``label``, ``scan`` index, number of pixels ``n_pixels``, and the
        ``step``, ``slit_row``, ``time``, ``coordinate`` and mean ``intensity`` of its brightest pixel.
        Indices are relative to the input. Coordinates use the cube's reference frame.
        ``events.meta["threshold"]`` gives the detection threshold and
        ``events.meta["rest wavelength"]`` gives the rest wavelength in Å.

    Notes
    -----
    For Si IV 1402.77 Å, this is a port of
    `iris_burst_check.pro <https://sohoftp.nascom.nasa.gov/solarsoft/iris/idl/nrl/iris_burst_check.pro>`__.
    It finds the same burst pixels and events as IDL on the reference data, with these deliberate differences:

    * IDL multiplies every threshold by the summing along the slit. Here only the default is scaled,
      by the summing along the slit and in wavelength.
    * The median leaves out missing pixels. IDL includes the -200 fill values.
    * The median of an even number of pixels is the mean of the two middle values. IDL uses the
      upper one.
    * IDL's ``/no_median`` sets the largest ratio to 1e10, which still rejects every pixel whose median is
      not positive. ``max_mean_to_median=None`` does not reject them.
    * Labels are 32-bit integers numbered by step, then slit position. IDL numbers them by slit
      position, then step, in bytes that overflow after 255.
    * Times are the midpoints of the exposures, and coordinates use the pointing of each step from the WCS.
      IDL reports the start of each exposure, its XCEN, and positions along the slit computed from the header.

    References
    ----------
    * :cite:t:`young2018`
    """
    if isinstance(cube, MosaicCube):
        msg = "find_bright_spectral_events needs the exposure time of each raster step, which a mosaic does not have"
        raise TypeError(msg)
    # One step selected across scans also gives three dimensions, but neighboring scans are not neighboring steps
    if cube._raster_binning and not {"step", "slit row"}.issubset(cube.wcs.low_level_wcs.pixel_axis_names):
        msg = "Burst detection needs both step and slit axes. To keep either axis, slice with a range such as 5:6."
        raise ValueError(msg)
    first = cube[0] if cube.data.ndim == 4 else cube
    meta = first.meta
    rest_wavelength = resolve_rest_wavelength(first, rest_wavelength)
    dn = DN_UNIT[meta.detector_band]
    unit = dn / u.s
    if threshold is None:
        # Allow only for the float32 rounding of the headers, as the nearest other line is 0.001 Å away
        if not u.isclose(rest_wavelength, _SI_IV, rtol=1e-7):
            msg = f"Pass a threshold for the line at {rest_wavelength.to(u.AA):.3f}; only Si IV 1402.77 Å has a default"
            raise ValueError(msg)
        now, then = (
            _interpolated_effective_area(get_response(time), "FUV", _SI_IV)
            for time in (meta.date_start, _REFERENCE_TIME)
        )
        summing = meta.spatial_summing_factor * meta.spectral_summing_factor / 2
        threshold = 500 * (now / then).to_value(u.one) * summing * unit
    threshold = _to_unit(threshold, unit, "threshold")
    check_velocity_range(velocity_range)
    if not dn.is_equivalent(cube.unit):
        msg = f"The spectra must be in DN, not {cube.unit}; do not correct or calibrate them first"
        raise ValueError(msg)
    cutoff = (-10 * dn).to_value(cube.unit)
    limits = velocity_range.to(u.AA, equivalencies=u.doppler_optical(rest_wavelength))
    bins = _wavelength_indices(cube.spectral_axis, limits, allow_empty=True)
    if not bins.size:
        msg = (
            f"The spectral window has no wavelength bins between {velocity_range[0]} and {velocity_range[1]} "
            f"from {rest_wavelength}"
        )
        raise ValueError(msg)
    cube = _in_memory(cube)
    maps, tables, offset = [], [], 0
    for index, scan in enumerate(cube if cube.data.ndim == 4 else [cube]):
        duration = scan.exposure_time.to_value(u.s)
        data = scan.data[..., bins]
        # Leave out NaN and, as iris_getwindata.pro does, values below -10 DN
        data = np.ma.masked_where(~(data >= cutoff), data)
        if scan.mask is not None:
            data[_missing_pixels(scan)[..., bins]] = np.ma.masked
        mean = data.mean(axis=-1, dtype=float)
        intensity = (mean / duration[:, np.newaxis]).filled(np.nan)
        limit = threshold.to_value(scan.unit / u.s)
        # In photons, the conversion rounds the intensity and the limit, so allow for that at the limit
        burst = intensity >= limit - 1e-12 * abs(limit)
        if max_mean_to_median is not None:
            burst[burst] = mean[burst] < max_mean_to_median * np.ma.median(data[burst], axis=-1)
        labels, count = ndimage.label(burst, structure=_EIGHT_CONNECTED)
        label, n_pixels, (step, slit_row) = _events(intensity, labels, count)
        labels[labels > 0] += offset
        # Read peak coordinates from the scan so the label cube only needs one spatial WCS.
        _, coordinate, *times = scan.wcs.array_index_to_world(step, slit_row, 0)
        time = times[0] if times else scan.time[step]
        table = QTable(
            {
                "label": label + offset,
                "scan": np.full(count, index),
                "n_pixels": n_pixels,
                "step": step,
                "slit_row": slit_row,
                "time": time,
                "coordinate": coordinate,
                "intensity": intensity[step, slit_row] * scan.unit / u.s,
            },
            meta={"threshold": threshold, "rest wavelength": rest_wavelength.to(u.AA)},
        )
        maps.append(labels)
        tables.append(table)
        offset += count
    template = make_spatial_template(cube, cube._wavelength_axis)
    template.meta["rest wavelength"] = rest_wavelength.to(u.AA)
    if cube.data.ndim == 4:
        return make_map_cube(template, np.stack(maps), u.one), vstack(tables)
    return make_map_cube(template, maps[0], u.one), tables[0]


def find_bright_image_events(cube, *, sigma_factor=10, min_pixels=2):
    """
    Find compact bright events in images.

    A pixel is part of an event if it is at least ``sigma_factor`` standard deviations above
    the median of its frame. Neighboring pixels in a frame, including diagonal neighbors, form one event.
    An event gets a new label in each frame. To join events in time, label the event pixels again:
    ``scipy.ndimage.label(labels.data > 0, structure=np.ones((3, 3, 3)))``.
    Saturated pixels are used at their recorded value (see :ref:`irispy-tutorial-saturated-data`).
    Other masked pixels are left out, and so are all masked pixels of binned data.

    Parameters
    ----------
    cube : `~irispy.sji.SJICube`
        Slit-jaw images of any band, or IRIS-aligned AIA images, with axes (frame, y, x).
    sigma_factor : `float`, optional
        Threshold above the median, in standard deviations.
    min_pixels : `int`, optional
        Events with fewer pixels are dropped.

    Returns
    -------
    labels : `~irispy.sji.SJICube`
        Event labels with the WCS and metadata of ``cube``. Events are numbered from 1,
        and pixels outside events have label 0.
    events : `~astropy.table.QTable`
        One row per event: ``label``, ``frame``, number of pixels ``n_pixels``, the frame's ``threshold``,
        and the ``y``, ``x``, ``time``, ``coordinate`` and ``intensity`` of its brightest pixel.

    Notes
    -----
    The defaults are for UV bursts in 1400 Å slit-jaw images.
    This is a port of `iris_sji_burst_check.pro <https://sohoftp.nascom.nasa.gov/solarsoft/iris/idl/nrl/iris_sji_burst_check.pro>`__,
    which always uses these values. The differences from IDL are deliberate:

    * Pixels at the edge of a frame can belong to events. IDL's ``REGION_GROW`` ignores them, and the IDL
      loop never ends if one is above the threshold.
    * Missing pixels, stored as -200 or -199, are left out of the median and the standard deviation.
      IDL leaves out only -200, so its thresholds can differ.
    * The median of an even number of pixels is the mean of the two middle values, where IDL uses the
      upper one. The standard deviation is calculated in double precision.
    * Labels are unique in the whole cube. IDL numbers the events of each frame from 1, in bytes
      that overflow after 255.

    The default of 10 standard deviations is only for a quick look, as it can find events in every frame
    of active-region data. :cite:t:`young2018` recommend a threshold chosen for each dataset.

    References
    ----------
    * :cite:t:`young2018`
    """
    if cube.data.ndim != 3:
        msg = "The slit-jaw cube must have axes (frame, y, x); slice with a range, such as [0:1], not an index"
        raise ValueError(msg)
    cube = _in_memory(cube)
    data, missing = cube.data, _missing_pixels(cube)
    with warnings.catch_warnings():
        # Expected for frames with no valid pixel or only one
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        warnings.filterwarnings("ignore", "Degrees of freedom <= 0", RuntimeWarning)
        # One frame at a time, as NumPy makes several copies of its input
        frames = (np.where(m, np.nan, f) for f, m in zip(data, missing, strict=True))
        threshold = np.array([np.nanmedian(f) + sigma_factor * np.nanstd(f, ddof=1, dtype=float) for f in frames])
    within_frame = np.stack([np.zeros_like(_EIGHT_CONNECTED), _EIGHT_CONNECTED, np.zeros_like(_EIGHT_CONNECTED)])
    burst = (data >= threshold[:, np.newaxis, np.newaxis]) & ~missing
    labels, _ = ndimage.label(burst, structure=within_frame)
    burst[burst] = np.bincount(labels[burst])[labels[burst]] >= min_pixels
    count = ndimage.label(burst, structure=within_frame, output=labels)
    label, n_pixels, (frame, y, x) = _events(data, labels, count)
    coordinate, time = cube.wcs.array_index_to_world(frame, y, x)
    events = QTable(
        {
            "label": label,
            "frame": frame,
            "n_pixels": n_pixels,
            "threshold": threshold[frame] * cube.unit,
            "y": y,
            "x": x,
            "time": time,
            "coordinate": coordinate,
            # FITS files with floats give big-endian data, which pandas cannot rank
            "intensity": data[frame, y, x].astype(data.dtype.newbyteorder("=")) * cube.unit,
        }
    )
    coords = {"extra_coords": deepcopy(cube.extra_coords), "global_coords": deepcopy(cube.global_coords)}
    return type(cube)(labels, cube.wcs, unit=u.one, meta=deepcopy(cube.meta), **coords), events


def _events(values, labels, count):
    """
    Return the label and number of pixels of each event, and the array index of its
    brightest pixel.
    """
    # Pass only the labeled pixels, as maximum_position makes several copies of its input
    where = np.flatnonzero(labels)
    event = labels.ravel()[where]
    label = np.arange(1, count + 1)
    peak = ndimage.maximum_position(values.ravel()[where], event, label) if count else []
    n_pixels = np.bincount(event, minlength=count + 1)[1:]
    return label, n_pixels, np.unravel_index(where[np.array(peak, dtype=int).reshape(-1)], labels.shape)
