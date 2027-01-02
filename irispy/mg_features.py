"""
Line centers and emission peaks of the Mg II h and k lines in IRIS spectra.
"""

import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d

import astropy.units as u

from ndcube import NDCollection

from irispy._pixels import _boolean_mask, _in_memory, _saturated_pixels
from irispy._spectral import _to_unit, check_positive_scalar, check_velocity_range, make_map_cube, make_spatial_template
from irispy.spectrograph import SGCube

__all__ = ["calculate_mg_features"]

_REST_WAVELENGTH = {"k": 2796.352 * u.AA, "h": 2803.53 * u.AA}  # vacuum, as in the line catalog (NIST)
# Numbers of (minima, maxima) for which the line center is the middle minimum, or the lowest minimum between the two
# highest maxima.
_MIDDLE_MINIMUM = [(1, 2), (3, 1), (3, 2), (3, 4), (5, 4), (7, 6)]
_BETWEEN_MAXIMA = [(2, 2), (2, 3), (3, 3), (4, 2), (4, 3), (4, 4)]


@u.quantity_input
def calculate_mg_features(
    cube, *, velocity_range: u.km / u.s = (-40, 40) * u.km / u.s, lines=("k", "h"), rest_wavelength=None
):
    """
    Find the line centers and emission peaks of the Mg II h and k lines.

    The method follows :cite:t:`pereira2013`. Each spectrum is interpolated to a fine velocity grid.
    The line center is chosen from its local minima and maxima, and refined with a parabola.
    Line centers that jump along the slit are measured again, starting from a guess based on their neighbors.

    In noisy spectra, the line centers are biased toward 0 km/s. In simulated Mg II k spectra with 50 DN at the
    peaks, the center of a line shifted by 15 km/s was often wrong by more than 5 km/s. Averaging slit rows
    first usually helps, such as with ``cube.rebin((1, 4, 1))`` on a slit trimmed to a multiple of 4 rows.

    Parameters
    ----------
    cube : `~irispy.spectrograph.SGCube`
        One Mg II raster. For a 4D window, pass one scan
        (``cube[0]``) or one step across scans (``cube[:, 3]``). Select slit rows from the
        result, not from ``cube``, because the method uses neighboring rows.
    velocity_range : `~astropy.units.Quantity`, optional
        ``(lower, upper)`` Doppler velocities relative to the rest wavelength of each line. The search
        extends up to 3 km/s beyond them. As in IDL, peaks within about 10 km/s of the ends are ignored
        when finding the line center. For bright lines with a peak beyond 30 km/s, use
        ``(-50, 50) * u.km / u.s``. In faint spectra, this wider range finds more noise.
    lines : `tuple` of `str`, optional
        The lines to measure, ``"k"`` (2796.35 Å) and/or ``"h"`` (2803.53 Å, both in vacuum).
    rest_wavelength : `dict`, optional
        Rest wavelengths to use in place of those of `~irispy.lines.get_lines`, such as
        ``{"k": 2796.354 * u.AA, "h": 2803.531 * u.AA}``.

    Returns
    -------
    `~ndcube.NDCollection`
        (step, slit) or (scan, slit) maps keyed ``"{feature}_velocity"`` (km/s) and ``"{feature}_intensity"`` (the
        unit of ``cube``) for the blue peak, line center and red peak of each measured line:
        ``"k2v"``, ``"k3"``, ``"k2r"`` and ``"h2v"``, ``"h3"``, ``"h2r"``. Features that are not
        found are NaN and masked. ``"{line}_saturated"`` is `True` where a pixel in the searched range
        is saturated (see :ref:`irispy-tutorial-saturated-data`). The features of that line are then
        NaN too. ``meta["rest wavelength"]`` of each map is the rest wavelength of its line.

    Notes
    -----
    As in IDL, a line is left out if the window does not cover its whole ``velocity_range``.
    A `ValueError` is raised if this leaves no line.

    With the rest wavelengths of IDL, 2796.3509493 and 2803.5297192 Å, the line centers match IDL's for almost every
    spectrum. Deliberate differences from IDL:

    * The default rest wavelengths are from NIST. IDL uses values without a source, with which the velocities
      are 0.11 km/s (k) and 0.03 km/s (h) higher. In seven observations, up to 15% of the k line centers and 2% of
      the h line centers also differ by more than 1 km/s. For k, this is because the velocity range begins or ends
      at another pixel.
    * The peaks are the highest maxima within 50 km/s on either side of the line center. IDL has a separate rule
      for each number of maxima. If there are more than four, it uses only the middle four, and it can choose
      both peaks on the same side of the center. Noise adds maxima, so these rules often miss the peaks in faint
      spectra. In simulated spectra of lines at rest with 10 DN, they found 34 to 61% of the peaks to within
      5 km/s, and the method used here found 82 to 95%. For bright lines, both methods agree in almost all spectra
      summed by 2 and in 85 to 98% of unsummed spectra.
    * Each peak is refined with the parabola through its highest grid point and the two neighbors.
      IDL evaluates a spline at decreasing velocities, which ``SPLINE`` does not support. It then
      extrapolates the last interval, which moves the peaks by about 0.1 km/s, rarely more than 0.7 km/s.
    * Spectra with missing data (masked or non-finite pixels) in the velocity range give no features.
      IDL interpolates through the -200 fill values, and uses the line centers it finds there to guess
      others along the slit. Here, the guess beyond the first or last good line center is that line center.
    * Line centers that are measured again start from a spline along the slit through the good line centers.
      If the good slit positions are unevenly spaced, IDL's ``SPLINE`` uses the first interval instead of the
      last in the last row of its equations, so its guesses near and beyond the last good position can differ.
    * These errors in IDL are not reproduced. ``/onlyk`` uses 2796.44 Å for k. Reversed (V34) rasters
      are scaled to DN twice. The search for jumps along the slit takes the last line center as 0 km/s when
      none is missing. The minimum near a guessed line center is misplaced when the guess is less than
      15 grid points (7 in some cases) from the blue end of the grid.
    * There is no keyword for IDL's ``wave_comp`` wavelength offset. Subtract it from ``rest_wavelength`` instead.

    References
    ----------
    * :cite:t:`pereira2013`
    * :cite:t:`cline1974`
    * `iris_get_mg_features.pro <https://sohoftp.nascom.nasa.gov/solarsoft/iris/idl/uio/utils/iris_get_mg_features.pro>`__
    """
    if not isinstance(cube, SGCube):
        msg = f"cube must be an SGCube, not a {type(cube).__name__}; index it, e.g. raster['Mg II k 2796'][0]"
        raise TypeError(msg)
    if cube._raster_binning and "slit row" not in cube.wcs.low_level_wcs.pixel_axis_names:
        msg = "Mg II features require the slit axis. Select individual rows from the feature maps after fitting."
        raise ValueError(msg)
    if cube.data.ndim != 3 or cube._wavelength_axis != 2:
        msg = "Expected (step, slit, wavelength) or (scan, slit, wavelength). Keep the slit axis when slicing."
        raise ValueError(msg)
    check_velocity_range(velocity_range)
    if not lines or not set(lines) <= set(_REST_WAVELENGTH):
        msg = f"lines must be 'k', 'h' or both, not {lines!r}"
        raise ValueError(msg)
    rest = dict(_REST_WAVELENGTH)
    if rest_wavelength is not None:
        if not isinstance(rest_wavelength, dict) or not set(rest_wavelength) <= set(rest):
            msg = f"rest_wavelength must be a dictionary with the keys 'k' and/or 'h', not {rest_wavelength!r}"
            raise ValueError(msg)
        for line, value in rest_wavelength.items():
            rest[line] = _to_unit(value, u.AA, "rest_wavelength")
            check_positive_scalar(rest[line], "rest_wavelength")
    low, high = velocity_range.to_value(u.km / u.s)
    wavelength = cube.axis_world_coords(cube._wavelength_axis)[0]
    if not np.all(np.diff(wavelength) > 0):
        msg = "The wavelengths must increase along the cube, as in Level 2 data"
        raise ValueError(msg)
    velocities = {
        line: u.Quantity(wavelength).to_value(u.km / u.s, equivalencies=u.doppler_optical(rest[line])) for line in lines
    }
    covered = {line: velocity for line, velocity in velocities.items() if velocity[0] <= low < high <= velocity[-1]}
    if not covered:
        msg = f"The spectral window does not cover Mg II {' or '.join(lines)} from {low} to {high} km/s"
        raise ValueError(msg)
    selected = {line: (velocity >= low - 3) & (velocity <= high + 3) for line, velocity in covered.items()}
    for line, inside in selected.items():
        if np.count_nonzero(inside) < 3:
            msg = f"Too few wavelength points of Mg II {line} between {low} and {high} km/s"
            raise ValueError(msg)
    cube = _in_memory(cube)
    template = make_spatial_template(cube, cube._wavelength_axis)
    maps = []
    for line, inside in selected.items():
        velocity = covered[line]
        template.meta["rest wavelength"] = rest[line]
        window = np.asarray(cube.data[..., inside])
        masked = _boolean_mask(cube)[..., inside]
        missing = ~np.isfinite(window) | masked
        # Saturated pixels are masked, so these spectra also count as missing and get no features
        saturated = np.any(_saturated_pixels(cube)[..., inside], axis=-1)
        grid = np.linspace(velocity[inside][0], velocity[inside][-1], 300)
        features = np.full((*window.shape[:2], 3, 2), np.nan)  # blue peak, center, red peak
        for step, (data, bad) in enumerate(zip(window, missing, strict=True)):
            valid = ~bad.any(axis=-1)
            if valid.any():
                spectra = _spline(velocity[inside], data[valid].T, grid, tension=0).T
                features[step, valid] = _slit_features(grid, spectra, valid)
        maps += [
            (f"{line}{feature}_{kind}", make_map_cube(template, features[..., index, part], unit, mask_invalid=True))
            for index, feature in enumerate(("2v", "3", "2r"))
            for part, (kind, unit) in enumerate([("velocity", u.km / u.s), ("intensity", cube.unit)])
        ]
        maps.append((f"{line}_saturated", make_map_cube(template, saturated, u.dimensionless_unscaled)))
    return NDCollection(maps, aligned_axes=(0, 1))


def _slit_features(grid, spectra, valid):
    """
    Return the (velocity, intensity) of the blue peak, line center and red peak of each
    spectrum along the slit.
    """
    maxima, minima = _maxima(spectra), _maxima(-spectra)
    center = _centers(grid, spectra, maxima, minima, 0.0)
    positions = np.flatnonzero(valid)
    blended = np.count_nonzero(maxima & (grid > grid[0] + 20) & (grid < grid[-1] - 20), axis=-1) == 1
    for _ in range(2):
        # Measure centers again if they differ from the average along the slit, in which missing centers count as
        # 0 km/s. Start from a spline through the others. As in IDL, slits shorter than the 17-pixel kernel are not
        # smoothed.
        slit = np.zeros(valid.size)
        slit[positions] = np.nan_to_num(center[:, 0])
        average = gaussian_filter1d(slit, 2, mode="nearest") if valid.size >= 17 else slit
        good = np.abs(center[:, 0] - average[positions]) <= 3
        if np.count_nonzero(good) >= 3:
            # Beyond the first and last good centers, use their values, because the spline would extrapolate there
            knots = positions[good]
            guess = _spline(knots, center[good, 0], np.clip(positions, knots[0], knots[-1]), tension=1)
            center[~good] = np.nan  # blended peaks stay NaN here
            redo = ~good & ~blended
            center[redo] = _center_vertex(grid, spectra[redo], guess[redo], 15)
    redo = np.isnan(center[:, 0])
    center[redo] = _centers(grid, spectra[redo], maxima[redo], minima[redo], 5.0, use_derivative=True)
    blue, red = _peaks(grid, spectra, maxima, center[:, 0])
    return np.stack([blue, center, red], axis=1)


def _maxima(spectra):
    """
    Return a mask of the local maxima of each spectrum, as ``lclxtrem.pro`` finds them.

    Of maxima within 10 grid points of each other, the one with the largest absolute
    value is kept. For minima, found with ``_maxima(-spectra)``, this is the shallowest.
    """
    turn = np.diff(np.sign(np.diff(spectra, axis=-1)), axis=-1)
    candidate = np.pad(turn < 0, ((0, 0), (1, 1)))
    flat = ~candidate.any(axis=-1)  # no turning point: the highest value is the maximum
    candidate[flat, np.argmax(spectra[flat], axis=-1)] = True
    order = np.argsort(np.where(candidate, -np.abs(spectra), np.inf), axis=-1)[:, : candidate.sum(axis=-1).max()]
    kept = np.take_along_axis(candidate, order, axis=-1)
    for rank in range(1, order.shape[1]):
        close = np.abs(order[:, :rank] - order[:, rank, np.newaxis]) <= 10
        kept[:, rank] &= ~(close & kept[:, :rank]).any(axis=-1)
    np.put_along_axis(candidate, order, kept, axis=-1)  # order holds every candidate
    return candidate


def _centers(grid, spectra, maxima, minima, guess, *, use_derivative=False):
    """
    Find the line centers as IDL's ``mg_single`` does, and return (velocity, intensity)
    for each.

    The numbers of minima and maxima away from the ends of the grid decide the first
    guess. The center is the vertex of a parabola fitted near it. A single blended peak
    gives NaN, or with ``use_derivative`` the flattest point on its higher side.
    """
    rows = np.arange(len(spectra))
    inner = (grid > grid[0] + 10) & (grid < grid[-1] - 10)
    maxima, minima = maxima & inner, minima & inner
    counts = np.stack([np.count_nonzero(minima, axis=-1), np.count_nonzero(maxima, axis=-1)], axis=-1)
    middle = (counts[:, np.newaxis] == _MIDDLE_MINIMUM).all(axis=-1).any(axis=-1)
    between = ~middle & (counts[:, np.newaxis] == _BETWEEN_MAXIMA).all(axis=-1).any(axis=-1)
    pair = ~middle & ~between & (counts == (2, 1)).all(axis=-1)
    index = np.arange(grid.size)
    rank = np.cumsum(minima, axis=-1) - 1
    guess = np.where(middle, grid[np.argmax(minima & (rank == counts[:, :1] // 2), axis=-1)], guess)
    highest = np.sort(np.argpartition(np.where(maxima, spectra, -np.inf), -2, axis=-1)[:, -2:], axis=-1)
    enclosed = minima & (index > highest[:, :1]) & (index < highest[:, 1:])
    found = between & enclosed.any(axis=-1)  # otherwise the guess stays
    guess = np.where(found, grid[np.argmin(np.where(enclosed, spectra, np.inf), axis=-1)], guess)
    lowest = np.argmin(np.where(minima, spectra, np.inf), axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        contrast = np.where(minima, spectra, -np.inf).max(axis=-1) / spectra[rows, lowest]
    deep = pair & (contrast > 1.3)
    single = ~middle & ~between & ~pair & (counts[:, 0] == 1) & (counts[:, 1] != 1)
    guess = np.where(deep | single, grid[lowest], guess)
    half_width = np.where(middle | deep, 7, 15)
    blended = (pair & ~deep) | (~middle & ~between & ~pair & (counts[:, 1] == 1))
    center = np.full((rows.size, 2), np.nan)
    center[~blended] = _center_vertex(grid, spectra[~blended], guess[~blended], half_width[~blended])
    if use_derivative:
        center[blended] = _flattest(grid, spectra[blended], np.argmax(maxima[blended], axis=-1))
    return center


def _center_vertex(grid, spectra, guess, half_width):
    """
    Return the vertex of a parabola fitted to 7 points around the lowest point near
    ``guess``.
    """
    spacing = grid[1] - grid[0]
    nearest = np.clip(np.rint((guess - grid[0]) / spacing), 0, grid.size - 1).astype(int)
    index = np.arange(grid.size)
    near = (index >= (nearest - half_width)[:, np.newaxis]) & (index < (nearest + half_width)[:, np.newaxis])
    lowest = np.argmin(np.where(near, spectra, np.inf), axis=-1)
    points = lowest[:, np.newaxis] + np.arange(-3, 4)
    used = (points >= 0) & (points < grid.size)
    points = np.clip(points, 0, grid.size - 1)
    x = grid[points] - grid[lowest, np.newaxis]
    powers = np.where(used[..., np.newaxis], x[..., np.newaxis] ** np.arange(3), 0)  # leaves out the clipped points
    normal = np.einsum("nki,nkj->nij", powers, powers)
    moments = np.einsum("nki,nk->ni", powers, np.take_along_axis(spectra, points, axis=-1))
    a = np.linalg.solve(normal, moments[..., np.newaxis])[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        vertex = -a[:, 1] / (2 * a[:, 2])
        value = a[:, 0] - a[:, 2] * vertex**2
    close = np.abs(vertex) <= 4 * spacing
    return np.where(close[:, np.newaxis], np.column_stack([grid[lowest] + vertex, value]), np.nan)


def _flattest(grid, spectra, peak):
    """
    Return the flattest point within 15 km/s of a single blended peak, on its higher
    side.
    """
    rows = np.arange(len(spectra))
    margin = 15  # in grid points, as in IDL
    reach = int(15 / (grid[1] - grid[0]))
    first, last = np.maximum(peak - reach, 0), np.minimum(peak + reach, grid.size - 1)
    blue = spectra[rows, first] > spectra[rows, last]
    start = np.where(blue, first, peak) + margin
    stop = np.where(blue, peak, last) - margin - 1
    change = np.abs(np.diff(spectra, axis=-1))
    index = np.arange(change.shape[-1])
    searched = (index >= start[:, np.newaxis]) & (index <= stop[:, np.newaxis])
    flattest = np.argmin(np.where(searched, change, np.inf), axis=-1) + 1
    found = stop >= start
    return np.where(found[:, np.newaxis], np.column_stack([grid[flattest], spectra[rows, flattest]]), np.nan)


def _peaks(grid, spectra, maxima, center):
    """
    Return the blue and red emission peaks, the highest maxima within 50 km/s on each
    side of the line center.

    An unknown line center is taken as 0 km/s.
    """
    # The rules of IDL's mg_peaks_single are not used, because they often select noise in faint spectra
    center = np.nan_to_num(center)[:, np.newaxis]
    near = maxima & (np.abs(grid - center) < 50)
    return [_peak_vertex(grid, spectra, near & side) for side in (grid < center, grid > center)]


def _peak_vertex(grid, spectra, maxima):
    """
    Return the vertex (velocity, intensity) of the parabola through the highest maximum
    and its neighbors.
    """
    rows = np.arange(len(spectra))
    index = np.argmax(np.where(maxima, spectra, -np.inf), axis=-1)
    left, right = np.maximum(index - 1, 0), np.minimum(index + 1, grid.size - 1)
    before, top, after = spectra[rows, left], spectra[rows, index], spectra[rows, right]
    curvature = before - 2 * top + after
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where((left < index) & (index < right) & (curvature < 0), 0.5 * (before - after) / curvature, 0)
    vertex = np.column_stack([grid[index] + shift * (grid[1] - grid[0]), top - 0.25 * (before - after) * shift])
    return np.where(maxima.any(axis=-1)[:, np.newaxis], vertex, np.nan)


def _spline(x, y, t, *, tension):
    """
    Interpolate ``y`` from ``x`` to ``t`` along its first axis, with the spline under
    tension of :cite:t:`cline1974`.

    The slopes at the ends come from 3-point formulas. A tension of 0 gives a cubic
    spline. IDL's ``SPLINE`` differs for unevenly spaced ``x`` (see
    `calculate_mg_features`).
    """
    sigma = max(tension, 1e-3) * (x.size - 1) / (x[-1] - x[0])
    shape = (-1,) + (1,) * (y.ndim - 1)
    h = np.diff(x)
    slope = np.diff(y, axis=0) / h.reshape(shape)
    sinh = np.sinh(sigma * h)
    off_diagonal = (1 / h - sigma / sinh) / sigma**2
    diagonal = (sigma * np.cosh(sigma * h) / sinh - 1 / h) / sigma**2
    first, last = np.gradient(y, x, axis=0, edge_order=2)[[0, -1]]
    bands = np.zeros((3, x.size))
    bands[0, 1:] = bands[2, :-1] = off_diagonal
    bands[1] = np.concatenate([diagonal[:1], diagonal[:-1] + diagonal[1:], diagonal[-1:]])
    rhs = np.concatenate([slope[:1] - first, np.diff(slope, axis=0), last - slope[-1:]])
    moments = solve_banded((1, 1), bands, rhs)
    i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, x.size - 2)
    left, right, width = (t - x[i]).reshape(shape), (x[i + 1] - t).reshape(shape), h[i].reshape(shape)
    return (
        (moments[i] * np.sinh(sigma * right) + moments[i + 1] * np.sinh(sigma * left))
        / (sigma**2 * sinh[i].reshape(shape))
        + (y[i] - moments[i] / sigma**2) * right / width
        + (y[i + 1] - moments[i + 1] / sigma**2) * left / width
    )
