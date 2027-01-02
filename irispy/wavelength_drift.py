"""
Utilities for measuring and removing the orbital drift of the IRIS spectrograph
wavelength scale.
"""

import warnings
from copy import copy, deepcopy

import numpy as np
from scipy.optimize import least_squares

import astropy.units as u
from astropy.convolution import Box1DKernel, convolve
from astropy.nddata import StdDevUncertainty
from astropy.table import QTable
from astropy.utils.exceptions import AstropyUserWarning

from irispy._pixels import _boolean_mask, _in_memory
from irispy._spectral import make_map_cube, standard_deviation

__all__ = ["calculate_wavelength_drift", "remove_wavelength_drift"]

# Name: rest wavelength (Å), fit range (Å), minimum slit-mean intensity (DN), sign (-1 absorption, 1 emission)
_LINES = {
    "Ni I": (2799.474, (2799.3, 2799.8), 5, -1),
    "Mn I": (2801.902, (2801.6, 2802.4), 5, -1),
    "Fe I": (2805.346, (2805.1, 2805.7), 5, -1),
    "O I": (1355.60, (1355.4, 1355.9), 0.5, 1),
    "Fe II": (1392.82, (1392.6, 1393.1), 0.5, 1),
}
# Drift: the line it is fitted to, and the outlier distance from the median (Å)
_DRIFTS = {"NUV": ("Ni I", 0.08), "FUV": ("O I", 0.05)}
_ORBIT = 5856  # IRIS orbital period in seconds
_SMOOTHING = 300  # running mean width in seconds


def calculate_wavelength_drift(raster):
    """
    Measure the orbital drift of the NUV and FUV wavelength scales.

    The spectrum of every exposure is averaged along the slit. A Gaussian on a constant or linear
    background is then fitted to the Ni I 2799.474, Mn I 2801.902 and Fe I 2805.346 Å absorption
    lines (NUV) and the O I 1355.60 and Fe II 1392.82 Å emission lines (FUV). The shift of a line
    is its rest wavelength minus the fitted center.

    The NUV drift comes from the Ni I shifts and the FUV drift from the O I shifts. Shifts more
    than 0.08 Å (NUV) or 0.05 Å (FUV) from the median are dropped, and a 5-minute running mean
    removes oscillations. A sine with the 5856 s orbital period plus a polynomial is then fitted.
    The order of the polynomial is the number of whole orbits that the remaining shifts cover, at
    most 3. If they cover less than a quarter of an orbit, the drift is constant, the mean of the
    smoothed shifts, and a warning is given.

    Parameters
    ----------
    raster : `~ndcube.NDCollection`
        The full Level 2 raster collection returned by `irispy.io.read_raster`.
        Keep all four axes. For one scan, use ``raster[:1]``.
        To exclude rows with strong flows from the slit average, slice the collection
        first, for example ``raster[:, :, 300:700]``.

    Returns
    -------
    `~astropy.table.QTable`
        One row per exposure, sorted by time, with these columns:

        * ``"time"``: the start of the FUV exposure if there is one. The NUV exposure can start some
          seconds earlier or later.
        * ``"scan"`` and ``"step"``: the indices of the exposure.
        * ``"Ni I"``, ``"Mn I"``, ``"Fe I"``, ``"O I"`` and ``"Fe II"``: the shift of each line in Å,
          before smoothing. It is NaN if the line is in no window or has too few pixels, if its fit is
          rejected, or if the mean over the slit and the fitted wavelengths is too faint: 5 DN or less in the
          NUV, 0.5 DN or less in the FUV.
        * ``"NUV"`` and ``"FUV"``: the drift of each detector in Å, which includes the constant offset of
          the wavelength scale. Add it to the wavelengths of the detector to correct them. It is NaN if the
          line is in no window. It is also NaN, with a warning, if there are too few shifts for the fit or if
          their median distance from the median is over 0.04 Å (NUV) or 0.025 Å (FUV), as when noise hides
          the line.

        The column for a window ``cube`` is ``cube.meta.detector_band``.

    Raises
    ------
    ValueError
        If a slice drops an axis or no window contains a reference line.

    Notes
    -----
    This is a port of `iris_prep_wavecorr_l2.pro <https://sohoftp.nascom.nasa.gov/solarsoft/iris/idl/lmsal/calibration/iris_prep_wavecorr_l2.pro>`__
    with these differences:

    * The drift is fitted by linear least squares, which needs no starting guess. Exposures that still
      have no shift after the running mean are left out. IDL's ``MPFIT`` keeps them and then returns its
      starting guess without a warning. For OBS ID 4000005156, the IDL drift is therefore
      0.1 + 0.01 sin(2πt/5856 s + 1) Å.
    * IDL always fits the sine and polynomial, even if the observation is short or the shifts are
      scattered, so it also gives a drift if noise hides the line.
    * IDL drops only outliers above the median. Its ``MEDIAN`` of an even number of shifts
      is the upper middle value, where `numpy.median` averages the two.
    * The Gaussian fits run until they converge, while IDL's ``CURVEFIT`` stops early. For OBS ID
      3824262996, its Ni I shifts differ by 1.3 ± 0.3 mÅ and its NUV drift by up to 1.7 mÅ.
      Fits to faint spectra, and to the weak Fe II line, can differ by tens of mÅ.
    * A fit range of fewer than 5 pixels is extended to 5 from its first pixel, as in IDL. If the window
      ends before that, IDL repeats the edge pixel. Here only the existing pixels are used, and the shift is
      NaN if there are fewer than 4, the number of parameters of a Gaussian on a constant background.
    * Masked pixels are left out of the slit average. IDL counts bad pixels as zero, so exposures with many
      bad pixels can be too faint to measure. It also moves the O I line by a few mÅ in windows that end
      near 1355.85 Å, where the edge is slanted along the slit.
    * On rasters rolled by 90° or 270°, IDL divides the slit sum by the number of raster steps
      instead of the number of slit pixels.
    * For rasters that step backward, irispy reverses the data and the times. IDL reverses only the data.
    * IDL's ``/nosmooth`` and ``/nosine`` options are not ported.
    """
    if any(len(window.shape) != 4 for window in raster.values()):
        msg = "For wavelength drift, retain the scan, step, slit and wavelength axes. Use raster[:1] for one scan."
        raise ValueError(msg)
    windows = {name: _window(raster, rest) for name, (rest, *_) in _LINES.items()}
    used = [key for key in dict.fromkeys(windows.values()) if key is not None]
    if not used:
        msg = f"The raster has no window with any of the reference lines {list(_LINES)}"
        raise ValueError(msg)
    times = raster[used[0]].meta["FUV start time"]
    scan, step = np.indices(times.shape)
    table = QTable({"time": times.ravel(), "scan": scan.ravel(), "step": step.ravel()})
    shifts = {name: [] for name in windows}
    for key in used:
        names = [name for name, window in windows.items() if window == key]
        for cube in raster[key]:
            near = _near_lines(cube, names)
            for name in names:
                shifts[name].append(_line_shifts(*near, *_LINES[name]))
    for name, found in shifts.items():
        table[name] = (np.concatenate(found) if found else np.nan) * u.AA
    table.sort("time")
    seconds = (table["time"] - table["time"][0]).to_value(u.s)
    for drift, (name, outlier) in _DRIFTS.items():
        fitted = _fit_drift(seconds, table[name].to_value(u.AA), outlier, drift) if windows[name] else np.nan
        table[drift] = fitted * u.AA
    return table


def remove_wavelength_drift(raster, drift=None):
    """
    Correct the wavelengths of a raster for their drift during the observation.

    The spectra of each exposure are interpolated linearly onto the wavelengths of their window.
    An exposure whose drift is a whole number of pixels is copied, with its masks and uncertainties.
    This averages neighboring pixels, which makes narrow lines wider and correlates their noise.
    Measure line widths on the original raster, because the drift does not change them.

    Parameters
    ----------
    raster : `~ndcube.NDCollection`
        The raster to correct.
    drift : `~astropy.table.QTable`, optional
        The table from `calculate_wavelength_drift`. By default, it is calculated from ``raster``.
        It can come from another slice of the same observation if it has every exposure of ``raster``.

    Returns
    -------
    `~ndcube.NDCollection`
        A new collection, in memory. Pixels interpolated from a masked pixel, or from outside the
        window, are masked and NaN. The drift removed from each exposure is stored in
        ``meta["wavelength drift"]`` of each corrected window. If the drift of a detector is not known
        for every exposure, its windows are not corrected and a warning is given.

    Raises
    ------
    ValueError
        If the drift of ``raster`` has been removed already or ``drift`` lacks one of its exposures.
    """
    if any("wavelength drift" in cube.meta for cube in raster.values()):
        msg = "The wavelength drift of this raster has been removed already"
        raise ValueError(msg)
    if drift is None:
        drift = calculate_wavelength_drift(raster)
    drift = drift[np.argsort(drift["time"])]
    windows, uncorrected = [], set()
    for key, cube in raster.items():
        shifts = _drift_of_exposures(cube, drift)
        unknown = np.isnan(shifts).any()
        if unknown:
            uncorrected.add(cube.meta.detector_band)
        windows.append((key, deepcopy(_in_memory(cube)) if unknown else _shift_spectra(cube, shifts)))
    for band in sorted(uncorrected):
        msg = f"The {band} drift is not known for every exposure, so the {band} windows are not corrected"
        warnings.warn(msg, UserWarning, stacklevel=2)
    # A raster cut to one spectrum has no aligned axes
    return type(raster)(windows, raster.aligned_axes and tuple(raster.aligned_axes.values()))


def _drift_of_exposures(cube, drift):
    """
    Return the drift of each exposure of ``cube``.

    Exposures are matched by time, because the step numbers change when a raster is
    sliced.
    """
    known, wanted = ((times - drift["time"][0]).to_value(u.s) for times in (drift["time"], cube.meta["FUV start time"]))
    row = np.searchsorted(known, wanted - 1e-3).clip(max=len(known) - 1)
    if np.any(np.abs(known[row] - wanted) > 1e-3):
        msg = "The drift table does not hold every exposure of the raster"
        raise ValueError(msg)
    return drift[cube.meta.detector_band][row]


def _shift_spectra(cube, shifts):
    """
    Return a copy of ``cube`` with the spectra of each exposure moved by ``shifts``.
    """
    cube = _in_memory(cube)
    old, old_mask = cube.data, _boolean_mask(cube)
    data = np.full(old.shape, np.nan, np.result_type(old, np.float32))
    mask = np.zeros(cube.shape, dtype=bool)
    old_sigma = standard_deviation(cube, dtype=None)
    sigma = None if old_sigma is None else np.full_like(old_sigma, np.nan)
    old_saturated = cube.meta.get("saturated")
    saturated = None if old_saturated is None else np.zeros(cube.shape, dtype=bool)
    size = cube.shape[-1]
    dispersion = cube.spectral_dispersion
    pixels = (-shifts / dispersion).to_value(u.one)
    # A drift given in another unit can miss a whole pixel by the rounding of the conversion.
    nearest = np.rint(pixels)
    pixels = np.where(np.isclose(pixels, nearest, rtol=1e-12, atol=1e-12), nearest, pixels)
    for exposure, shift in np.ndenumerate(pixels):
        first, part = divmod(float(shift), 1)
        first = int(first)
        # The new pixels that lie between two old ones, left and right
        start = max(-first, 0)
        stop = min(size - first - int(part > 0), size)
        if start >= stop:  # the drift is wider than the window
            continue
        new = (*exposure, ..., slice(start, stop))
        left = (*exposure, ..., slice(start + first, stop + first))
        if not part:
            # A zero-weight neighbor can be missing or outside the window.
            data[new] = old[left]
            mask[new] = old_mask[left]
            if sigma is not None:
                sigma[new] = old_sigma[left]
            if saturated is not None:
                saturated[new] = old_saturated[left]
            continue
        right = (*exposure, ..., slice(start + first + 1, stop + first + 1))
        data[new] = np.where(old_mask[left] | old_mask[right], np.nan, (1 - part) * old[left] + part * old[right])
        if sigma is not None:
            sigma[new] = np.hypot((1 - part) * old_sigma[left], part * old_sigma[right])
        if saturated is not None:
            saturated[new] = old_saturated[left] | old_saturated[right]
    template = copy(cube)
    template.mask = mask  # Interpolated and out-of-window NaNs are masked below.
    uncertainty = None if sigma is None else StdDevUncertainty(sigma)
    result = make_map_cube(template, data, cube.unit, uncertainty=uncertainty, mask_invalid=True)
    if saturated is not None:
        result.meta["saturated"] = saturated
    result.meta.add("wavelength drift", shifts, axes=tuple(range(shifts.ndim)) or None)
    return result


def _near_lines(cube, names):
    """
    Return the pixels of ``cube`` that are needed to fit the lines ``names``, in memory,
    and their wavelengths.
    """
    wavelength = cube.spectral_axis.value
    low, high = np.transpose([_LINES[name][1] for name in names])
    # A fit range of few pixels is extended to 5
    kept = slice(np.searchsorted(wavelength, low.min()), np.searchsorted(wavelength, high.max()) + 5)
    return _in_memory(cube[..., kept]), wavelength[kept]


def _window(raster, wavelength):
    """
    Return the key of the first window that covers ``wavelength``, or `None`.
    """
    for key, window in raster.items():
        grid = window[0].spectral_axis.value
        if grid.min() <= wavelength <= grid.max():
            return key
    return None


def _line_shifts(cube, wavelength, rest, fit_range, min_intensity, sign):
    """
    Measure the shift of one reference line in each exposure of a raster, in Å.
    """
    shifts = np.full(len(cube.data), np.nan)
    bins = np.flatnonzero((wavelength >= fit_range[0]) & (wavelength <= fit_range[1]))
    if 0 < bins.size < 5:  # as in IDL, fit at least 5 pixels
        bins = np.arange(bins[0], min(bins[0] + 5, wavelength.size))
    if bins.size < 4:  # fewer pixels than parameters of the Gaussian
        return shifts
    # Negative pixels count as zero, as in IDL
    data = np.ma.masked_invalid(cube.data[..., bins]).clip(0)
    data[_boolean_mask(cube)[..., bins]] = np.ma.masked
    profiles = data.mean(axis=1, dtype=float)
    bright = profiles.mean(axis=1).filled(0) > min_intensity
    offset = wavelength[bins] - rest
    for step in np.flatnonzero(bright & (profiles.count(axis=1) >= 4)):
        x = offset[~np.ma.getmaskarray(profiles)[step]]
        amplitude, center = _fit_gaussian(x, profiles[step].compressed(), background_order=int(x.size >= 7))
        if amplitude * sign > 0 and abs(center) <= (fit_range[1] - fit_range[0]) / 4:
            shifts[step] = -center
    return shifts


def _fit_gaussian(x, y, background_order):
    """
    Fit a Gaussian on a polynomial background to ``y``, and return its amplitude and
    center.
    """
    background = np.polynomial.polynomial.polyfit(x, y, background_order)
    line = y - np.polynomial.polynomial.polyval(x, background)
    peak = np.argmax(np.abs(line))
    fwhm = max(np.count_nonzero(np.abs(line) > np.abs(line[peak]) / 2), 1) * np.ptp(x) / (x.size - 1)

    powers = x ** np.arange(background_order + 1)[:, np.newaxis]

    def residuals(p):
        return p[0] * np.exp(-0.5 * ((x - p[1]) / p[2]) ** 2) + p[3:] @ powers - y

    def jacobian(p):
        z = (x - p[1]) / p[2]
        gaussian = np.exp(-0.5 * z**2)
        center = p[0] * gaussian * z / p[2]
        return np.column_stack([gaussian, center, center * z, *powers])

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        fit = least_squares(residuals, [line[peak], x[peak], fwhm / 2.355, *background], jacobian, method="lm")
    return fit.x[:2] if fit.success else (np.nan, np.nan)


def _fit_drift(seconds, shifts, outlier, name):
    """
    Fit the orbital drift to the shifts of one line, and return it for every exposure.
    """
    finite = np.isfinite(shifts)
    distance = np.abs(shifts - (np.median(shifts[finite]) if finite.any() else 0))
    outliers = distance > outlier
    smoothed = np.where(outliers, np.nan, shifts)
    # IDL: SMOOTH(shifts, width, /EDGE_TRUNCATE, /NAN), whose width is odd and covers 5 minutes
    width = int(_SMOOTHING / np.gradient(seconds, edge_order=2).mean()) if len(seconds) > 2 else 1
    if width < np.count_nonzero(~outliers):
        with warnings.catch_warnings(action="ignore", category=AstropyUserWarning):  # windows with no shift
            smoothed = convolve(smoothed, Box1DKernel(width | 1), boundary="extend")
    measured = finite & ~outliers
    coverage = np.ptp(seconds[measured]) if measured.any() else 0
    if coverage < _ORBIT / 4:
        design = np.ones((len(seconds), 1))
    else:
        phase = 2 * np.pi * seconds / _ORBIT
        order = min(int(coverage // _ORBIT), 3)
        design = np.column_stack([np.sin(phase), np.cos(phase), *((seconds / _ORBIT) ** np.arange(order + 1)[:, None])])
    # Fits to noise have centers spread over the whole allowed range, so reject scattered shifts
    if np.count_nonzero(measured) <= design.shape[1] or np.median(distance[finite]) > outlier / 2:
        msg = f"Too few shifts to fit the {name} drift, or they are too scattered"
        warnings.warn(msg, UserWarning, stacklevel=3)
        return np.full(len(seconds), np.nan)
    if design.shape[1] == 1:
        msg = f"The measured coverage is too short for an orbital fit, so the {name} drift is constant"
        warnings.warn(msg, UserWarning, stacklevel=3)
    fitted = ~outliers & np.isfinite(smoothed)
    coefficients = np.linalg.lstsq(design[fitted], smoothed[fitted])[0]
    return design @ coefficients
