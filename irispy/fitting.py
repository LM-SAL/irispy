"""
Starting models for fitting IRIS spectral lines with astropy, and maps of the results.
"""

import warnings

import numpy as np
from scipy.special import beta, digamma

import astropy.units as u
from astropy import constants
from astropy.modeling import models
from astropy.modeling.fitting import FitInfoArrayContainer, LevMarLSQFitter
from astropy.nddata import StdDevUncertainty

from ndcube import NDCollection

from irispy._pixels import _boolean_mask, _in_memory
from irispy._spectral import (
    _QualityFlag,
    _to_unit,
    check_positive_scalar,
    make_map_cube,
    make_spatial_template,
    standard_deviation,
)
from irispy.constants import ATOMIC_MASS, INSTRUMENTAL_FWHM, PASSBAND_LIMITS
from irispy.lines import _BLEND_WIDTH, _load_lines, get_lines

__all__ = [
    "FitQualityFlag",
    "calculate_non_thermal_velocity",
    "estimate_starting_values",
    "make_fit_maps",
    "make_line_model",
]

_SPEED_OF_LIGHT = constants.c.to(u.km / u.s)
_LINE_PROFILES = (models.Gaussian1D, models.Lorentz1D, models.Moffat1D)
# The backgrounds and the name of the constant term of each.
_BACKGROUNDS = {models.Const1D: "amplitude", models.Linear1D: "intercept", models.Polynomial1D: "c0"}
# The x_0 of a power law is a reference wavelength and not the center of a line.
_POWER_LAWS = (models.PowerLaw1D, models.ExponentialCutoffPowerLaw1D, models.LogParabola1D)
# The lines fitted as their blue and red emission peaks, k2v and k2r or h2v and h2r.
_MG_II_PEAKS = {"Mg II k": "Mg II 2796", "Mg II h": "Mg II 2803"}
_NAMED_LINES = _MG_II_PEAKS | {f"{line[-1]}2{side}": name for line, name in _MG_II_PEAKS.items() for side in "vr"}


def _rest_wavelength(line):
    """
    Return the rest wavelength in Å of a published line from its name.

    A name is an ion and a wavelength within 1 Å of the line, as in ``"Si IV 1403"``.
    """
    ion, _, near = str(line).rpartition(" ")
    lines = get_lines(published_only=True)
    wavelength = lines["wavelength"][lines["ion"] == ion].to_value(u.AA)
    distance = np.abs(wavelength - float(near)) if near.replace(".", "", 1).isdigit() else np.inf
    close = wavelength[distance <= 1]
    if not close.size or np.ptp(close) > _BLEND_WIDTH.to_value(u.AA):
        msg = (
            f"No single published line {line!r}; name one by its ion and wavelength in Å, such as "
            "'Si IV 1403' or 'C II 1335.71', or pass rest_wavelength to make_fit_maps."
        )
        raise ValueError(msg)
    return wavelength[np.argmin(distance)]


def _spectra(cube):
    """
    Return the data with wavelength as the last axis, and masked or infinite pixels as
    NaN.
    """
    cube = _in_memory(cube)
    data = np.asarray(cube.data, dtype=float)
    kept = np.isfinite(data) & ~_boolean_mask(cube)
    return np.moveaxis(np.where(kept, data, np.nan), cube._wavelength_axis, -1)


def _background_level(spectra, percentile):
    """
    Estimate the background of each spectrum as a percentile of its pixels.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)  # Fully masked spectra.
        return np.nanpercentile(spectra, percentile, axis=-1)


def make_line_model(lines):
    """
    Make a starting model for published IRIS lines, with a Gaussian for each line on a
    constant background.

    Pass the model to `estimate_starting_values` to adapt it to every spectrum of a cube.

    Parameters
    ----------
    lines : `list` of `str`
        Names of published lines in the line catalog (`~irispy.lines.get_lines`). A name is
        ``"Mg II k"``, ``"Mg II h"``, or an ion and a wavelength within 1 Å of the line, such as
        ``"Si IV 1403"``. If the ion has separate lines within 1 Å of the wavelength, as for
        ``"C II 1335"``, give more digits, such as ``"C II 1335.71"``.

    Returns
    -------
    `~astropy.modeling.CompoundModel`
        A `~astropy.modeling.functional_models.Const1D` background, ``amplitude_0``, plus the
        Gaussians in the order of ``lines``, numbered from 1, with means and standard deviations
        in Å. The background is named ``"background"`` and each Gaussian has the name of its line,
        such as ``"Si IV 1403"``. The Mg II peaks are named ``"k2v"``, ``"k2r"``, ``"h2v"`` and ``"h2r"``.

    Notes
    -----
    Each Gaussian starts at its line's rest wavelength in the catalog with a standard deviation
    of 0.05 Å. Mg II k and h get two Gaussians each, for the blue and red emission peaks (k2v
    and k2r, or h2v and h2r) as in the Gaussian decomposition of :cite:t:`itn39`. They start
    0.15 Å on either side of the rest wavelength. Their means are limited to within 40 km/s of it,
    the search range of :cite:t:`leenaarts2013`, and their amplitudes cannot be negative. They only
    approximate the peaks. :cite:t:`itn39` warns that the peaks are hard to recover in complex
    spectra, such as those of flare ribbons.

    Pass the wavelengths to the fitter in Å; see :ref:`irispy-tutorial-fitting`.
    """
    model = models.Const1D(0, name="background")
    for line in lines:
        rest = _rest_wavelength(_MG_II_PEAKS.get(line, line)) * u.AA
        if line not in _MG_II_PEAKS:
            model += models.Gaussian1D(1, rest, 0.05 * u.AA, name=line)
            continue
        limits = rest * (1 + [-40, 40] * u.km / u.s / _SPEED_OF_LIGHT)
        for peak, offset in (("2v", -0.15), ("2r", 0.15)):
            model += models.Gaussian1D(
                1,
                rest + offset * u.AA,
                0.05 * u.AA,
                name=line[-1] + peak,
                bounds={"mean": limits, "amplitude": (0, None)},
            )
    return model


def _components(model):
    """
    Pair each component with its parameter names in the full model.
    """
    if model.n_submodels == 1:
        return [(model, model.param_names)]
    return [(leaf, tuple(f"{name}_{i}" for name in leaf.param_names)) for i, leaf in enumerate(model)]


def _height_and_center(leaf, names):
    """
    Return the full-model names of the height and center parameters of a line.
    """
    height = [name for own, name in zip(leaf.param_names, names, strict=True) if own.startswith("amplitude")]
    center = [name for own, name in zip(leaf.param_names, names, strict=True) if own in ("mean", "x_0")]
    if len(height) != 1 or len(center) != 1 or isinstance(leaf, _POWER_LAWS):
        msg = (
            f"{type(leaf).__name__} is not supported. Use Const1D, Linear1D or Polynomial1D for a background. A line "
            "needs one parameter whose name starts with 'amplitude', and one named 'mean' or 'x_0'."
        )
        raise TypeError(msg)
    return height[0], center[0]


def _moffat_fwhm(alpha):
    """
    Full width at half maximum in units of the absolute value of gamma.
    """
    return 2 * np.sqrt(np.expm1(np.log(2) / alpha))


def estimate_starting_values(model, cube):
    """
    Estimate starting values for fitting a model to each spectrum in a cube.

    Parameters
    ----------
    model : `~astropy.modeling.Model`
        A line, or a sum of lines and constant, linear or polynomial backgrounds, with one
        value per parameter. Use `make_line_model` or a model fitted to one spectrum.
        A line can be any profile that peaks at a parameter called ``mean`` or ``x_0`` and has one
        height parameter, called ``amplitude`` or, as in
        `~astropy.modeling.functional_models.Voigt1D`, ``amplitude_L``.
        Bounds, and parameters without units, must be in Å and the unit of ``cube``.
    cube : `~irispy.spectrograph.SGCube`
        The cube to fit, cropped to the wavelengths to fit.

    Returns
    -------
    `~astropy.modeling.Model`
        A copy of ``model`` for `astropy.modeling.fitting.parallel_fit_dask`.
        Each parameter has the spatial shape of ``cube``, in Å and the unit of ``cube``
        if ``model`` has units. The copy keeps the fixed parameters, ties and bounds of ``model``.

    Raises
    ------
    TypeError
        If a component is neither a line nor a constant, linear or polynomial background.
    ValueError
        If a line is centered outside the wavelength range of ``cube`` or has no peak at its center,
        such as one with a width of zero, if a parameter with bounds has units other than Å and the
        unit of ``cube``, or if ``model`` is not a sum with one value per parameter.

    Notes
    -----
    A constant background starts at the 10th percentile of each spectrum, or at the 90th if every
    line of the model is in absorption. For a linear
    or polynomial background, the slope and higher-order terms are subtracted before
    estimating the constant term. Line heights are measured relative to the
    background after applying the model's constraints.

    Each line starts at the strongest peak within two widths of its model center. The
    width is the standard deviation for a Gaussian and the full width at half maximum for
    any other profile. The amplitude is set so that the height of the line is the peak intensity
    minus the background at that wavelength. The other parameters, such as the widths, keep their
    model values. An absorption line starts at the lowest pixel. If the bounds allow both emission
    and absorption, a negative amplitude selects absorption.

    In a blend, each line searches the pixels closest to its own center. Lines on
    the same side of the background with centers less than a pixel apart share a
    peak. Their search covers the pixels within two widths of any of those centers.
    After subtracting fixed amplitudes, the remaining peak height is divided in
    proportion to the model amplitudes. If nothing remains, the amplitudes are unchanged.

    All free starting values are clipped to their bounds. The background estimate
    and peak search use the clipped slopes and widths. Fixed and tied parameters
    keep their model values.

    The search excludes masked and non-finite pixels. If no peak or dip is found,
    the line keeps its model center and amplitude within their bounds. A spectrum
    with no usable pixels gets a NaN background estimate.
    """
    if any(np.ndim(getattr(model, name).value) for name in model.param_names):
        msg = "Each parameter of the model must have one value, not an array, as in a model fitted to one spectrum."
        raise ValueError(msg)
    nodes = model.traverse_postorder(include_operator=True) if model.n_submodels > 1 else []
    if operators := sorted({node for node in nodes if isinstance(node, str)} - {"+"}):
        msg = f"model joins its components with {', '.join(map(repr, operators))}; pass a sum of backgrounds and lines."
        raise ValueError(msg)
    # The fitter works in these units, so the bounds and ties are in them too (astropy/astropy#18705).
    units = {"x": 1 * u.AA, "y": 1 * cube.unit}
    has_units = any(getattr(model, name).unit is not None for name in model.param_names)
    # Some models without units, such as those from astropy's custom_model, cannot be converted.
    seeded = model.without_units_for_data(**units) if has_units else model.copy()
    in_fit_units = seeded.with_units_from_data(**units) if has_units else model
    for name, limits in model.bounds.items():
        unit, fit_unit = getattr(model, name).unit, getattr(in_fit_units, name).unit
        # Gaussian widths have a lower bound just above zero by default, which holds in any unit.
        if unit not in (None, fit_unit) and limits not in ((None, None), models.Gaussian1D.stddev.bounds):
            msg = f"{name} is in {unit}, but its bounds {limits} are read in {fit_unit}; give both in {fit_unit}."
            raise ValueError(msg)
    components = _components(seeded)
    lines = [(leaf, names) for leaf, names in components if type(leaf) not in _BACKGROUNDS]
    line_names = [_height_and_center(leaf, names) for leaf, names in lines]
    wavelength = cube.spectral_axis.value
    values = dict(zip(seeded.param_names, seeded.parameters, strict=True))
    adjustable = [name for name in values if not (seeded.fixed[name] or seeded.tied[name])]
    # Keep the original centers and amplitudes for locating peaks and splitting blends.
    peaks = {name for line in line_names for name in line}
    for name in adjustable:
        if name not in peaks:
            setattr(seeded, name, np.clip(values[name], *seeded.bounds[name]))
    # Evaluate ties after bounding widths and slopes.
    for name in values:
        if seeded.tied[name]:
            setattr(seeded, name, seeded.tied[name](seeded))
    fitted = dict(zip(seeded.param_names, seeded.parameters, strict=True))

    centers = [fitted[line[1]] for line in line_names]
    if outside := [center for center in centers if not wavelength.min() <= center <= wavelength.max()]:
        msg = (
            f"The model has lines at {', '.join(f'{center:.2f}' for center in outside)} Å, but the cube covers "
            f"{wavelength.min():.2f}-{wavelength.max():.2f} Å. Remove these lines, correct their centers or use "
            "another cube."
        )
        raise ValueError(msg)
    spectra = _spectra(cube)
    # The background without its first adjustable constant term, which is estimated from each spectrum below.
    level, constant = np.zeros_like(wavelength), None
    for leaf, names in components:
        if term := _BACKGROUNDS.get(type(leaf)):
            name = names[leaf.param_names.index(term)]
            level += leaf(wavelength)
            if constant is None and name in adjustable:
                constant = name
                level -= fitted[name]
    amplitudes, gains, reaches, signs = [], [], [], []
    for (leaf, names), (name, center) in zip(lines, line_names, strict=True):
        amplitude = fitted[name]
        # The height of some profiles, such as a Voigt, is only proportional to the amplitude.
        parameters = fitted | {name: 1}
        # The search radius in half widths at half maximum. It is two standard deviations for a Gaussian, as a wider
        # search confuses the two peaks of Mg II k, and two full widths for the other profiles.
        radius = 2 / np.sqrt(2 * np.log(2)) if isinstance(leaf, models.Gaussian1D) else 4
        scaled = fitted[center] + (wavelength - fitted[center]) / radius
        with np.errstate(divide="ignore", invalid="ignore"):
            gain, *profile = leaf.evaluate(np.append(fitted[center], scaled), *(parameters[n] for n in names))
            profile = np.array(profile) / gain
        if not (gain > 0 and profile.min() < 1 and profile.max() < 1 + 1e-9):
            msg = f"{type(leaf).__name__} has no peak at its center; check its widths and, for a Moffat, alpha."
            raise ValueError(msg)
        lower, upper = seeded.bounds[name] if name in adjustable else (None, None)
        amplitudes.append(amplitude)
        gains.append(gain)
        reaches.append(profile >= 0.5)
        absorption = amplitude < 0 and (lower is None or lower < 0)
        signs.append(-1 if absorption or (upper is not None and upper <= 0) else 1)
    # Absorption lines lie below the background, so the low percentile would be inside them
    percentile = 90 if max(signs, default=1) < 0 else 10
    starts = {}
    if not any(type(leaf) in _BACKGROUNDS for leaf, _ in components):
        level = _background_level(spectra, percentile)[..., np.newaxis]
    elif constant is not None:
        starts[constant] = np.clip(_background_level(spectra - level, percentile), *seeded.bounds[constant])
        level = level + starts[constant][..., np.newaxis]
    # Lines on the same side of the background with centers less than a pixel apart share one peak, such as the
    # narrow and broad components of one line.
    spacing = np.min(np.abs(np.diff(wavelength)), initial=np.inf)
    groups = []
    for index in sorted(range(len(centers)), key=lambda index: (signs[index], centers[index])):
        # Compare with the lowest center of the group, so that the whole group spans less than a pixel.
        first = groups[-1][0] if groups else None
        if first is not None and signs[first] == signs[index] and centers[index] - centers[first] < spacing:
            groups[-1].append(index)
        else:
            groups.append([index])
    for group in groups:
        sign = signs[group[0]]
        # In a blend, each line searches only the pixels nearer its own center than any other line's.
        distance = np.min([np.abs(wavelength - centers[index]) for index in group], axis=0)
        near = np.any([reaches[index] for index in group], axis=0) & np.all(
            [distance <= np.abs(wavelength - other) for index, other in enumerate(centers) if index not in group],
            axis=0,
        )
        excess = np.where(near & ~np.isnan(spectra), sign * (spectra - level), -np.inf)
        peak = np.argmax(excess, axis=-1)
        height = np.take_along_axis(excess, peak[..., np.newaxis], axis=-1)[..., 0]
        found = height > 0  # Otherwise the spectrum has no peak or dip here.
        # Fixed amplitudes keep their value, and the other lines share the rest of the peak height.
        free = [index for index in group if not model.fixed[line_names[index][0]]]
        left = height - sum(gains[index] * abs(amplitudes[index]) for index in group if index not in free)
        total = sum(gains[index] * abs(amplitudes[index]) for index in free)
        for index in group:
            amplitude, center = line_names[index]
            starts[center] = np.where(found, wavelength[peak], centers[index])
            if index in free:
                share = abs(amplitudes[index]) / total if total else 1 / (len(free) * gains[index])
                starts[amplitude] = np.where(found & (left > 0), sign * left * share, amplitudes[index])
    for name in adjustable:
        values[name] = np.clip(starts.get(name, values[name]), *seeded.bounds[name])
    # parallel_fit_dask uses this private method too. It keeps the constraints.
    seeded._reset_parameters(**{name: np.broadcast_to(value, spectra.shape[:-1]) for name, value in values.items()})
    return seeded.with_units_from_data(**units) if has_units else seeded


class FitQualityFlag(_QualityFlag):
    """
    Quality flags for the fit of each spectrum in `make_fit_maps`.

    If several flags apply, a spectrum gets the most severe one, which has the lowest
    number. `OK` only means that no problem was detected. A fit to noise can also be
    `OK`, so check the signal-to-noise ratio and the reduced chi-square as in
    :ref:`irispy-tutorial-fitting`.
    """

    OK = (0, "ok")
    NO_FIT = (1, "no fit: the fit failed or the spectrum has no usable pixel")
    NOT_CONVERGED = (2, "the fitter reports no success")
    AT_BOUND = (3, "a parameter stopped at one of its bounds")
    MASKED_INPUT = (4, "the spectrum has masked pixels")


def _fit_property(fit_info, name, fill):
    """
    Return the property ``name`` of every fit as an array, or `None` if no fit has it.

    Fits without the property get ``fill``.
    `~astropy.modeling.fitting.FitInfoArrayContainer.get_property_as_array` fails if there is
    an all-NaN spectrum, and returns zeros for a fit that raised an error.
    """
    # Use the private array, as fit_info[index] raises a KeyError if fit_info was a list of keys.
    found = [info.get(name) if isinstance(info, dict) else None for info in fit_info._fit_info_array.flat]
    template = next((np.asarray(value) for value in found if value is not None), None)
    if template is None:
        return None
    values = [np.full(template.shape, fill) if value is None else value for value in found]
    return np.reshape(np.asarray(values, dtype=float), fit_info.shape + template.shape)


def _fit_rest_wavelengths(components, rest_wavelength):
    lines = {
        i: leaf.name
        for i, (leaf, _) in enumerate(components)
        if {"mean", "x_0"} & set(leaf.param_names) and not isinstance(leaf, _POWER_LAWS)
    }
    if rest_wavelength is None:
        rest_wavelength = {}
    elif not isinstance(rest_wavelength, dict):
        rest_wavelength = dict.fromkeys(lines.values(), rest_wavelength)
    if unknown := [name for name in rest_wavelength if name not in lines.values()]:
        msg = f"The model has no line named {', '.join(map(repr, unknown))}, only {list(lines.values())}."
        raise ValueError(msg)
    rests = {
        index: _to_unit(rest_wavelength[name], u.AA, "rest_wavelength")
        if name in rest_wavelength
        else _rest_wavelength(_NAMED_LINES.get(name, name)) * u.AA
        for index, name in lines.items()
    }
    for rest in rests.values():
        check_positive_scalar(rest, "rest_wavelength")
    return rests


def _fit_quality(cube, shape, bounds, fit_info, free, values, failed):
    quality = np.full(shape, FitQualityFlag.OK, dtype=np.uint8)
    quality[np.any(_boolean_mask(cube), axis=cube._wavelength_axis)] = FitQualityFlag.MASKED_INPUT
    for name in free:
        value = values[name].value
        # side is +1 for the lower bound and -1 for the upper. LMLSQFitter can return parameters beyond a bound.
        for bound, side in zip(bounds[name], (1, -1), strict=True):
            if bound is not None and np.isfinite(bound):
                # The tolerance is set per spectrum, so that one diverging fit does not widen it for the others.
                tolerance = 1e-8 * np.maximum(np.abs(value), abs(bound))
                quality[side * (value - bound) <= tolerance] = FitQualityFlag.AT_BOUND
    # TRFLSQFitter stops just inside a bound, so also use the active bounds that it reports.
    active = _fit_property(fit_info, "active_mask", 0)
    if active is not None:
        quality[np.any(active != 0, axis=-1)] = FitQualityFlag.AT_BOUND
    success = _fit_property(fit_info, "success", 0)
    if success is not None:
        quality[success == 0] = FitQualityFlag.NOT_CONVERGED
    quality[failed] = FitQualityFlag.NO_FIT
    return quality


def make_fit_maps(fitted_model, cube, *, fitter, rest_wavelength=None, residual=True):
    r"""
    Make maps from a model that was fitted to every spectrum of a cube.

    Parameters
    ----------
    fitted_model : `~astropy.modeling.Model`
        The model returned by `astropy.modeling.fitting.parallel_fit_dask`, with parameters shaped
        like the spatial axes of ``cube``. All parameters must have units, except
        dimensionless ones such as the Moffat exponent ``alpha``, so pass ``data_unit`` when fitting.
    cube : `~irispy.spectrograph.SGCube`
        The cube that was fitted.
    fitter : `~astropy.modeling.fitting.Fitter`
        The fitter passed to `~astropy.modeling.fitting.parallel_fit_dask`, with ``fit_info=True``
        or a list of the keys used here. These are ``"param_cov"`` for the uncertainties, ``"success"``
        for `FitQualityFlag.NOT_CONVERGED` and ``"active_mask"`` for `FitQualityFlag.AT_BOUND`.
        `~astropy.modeling.fitting.TRFLSQFitter` and the other fitters built on
        `scipy.optimize.least_squares` report the last two. Without ``"success"``, a fit that did
        not converge can be `FitQualityFlag.OK`. `~astropy.modeling.fitting.LevMarLSQFitter`
        raises a `TypeError`, because it keeps only the information of the last fit.
        Use a new fitter for each cube, because a second fit replaces the information of the first.
    rest_wavelength : `~astropy.units.Quantity` or `dict`, optional
        One wavelength for all lines, or a `dict` with one for each named component, such as
        ``{"broad": 1402.77 * u.AA}``. Components named after a published line, such as the
        ``"Si IV 1403"`` or ``"k2v"`` of `make_line_model`, use the wavelength of that line by default.
    residual : `bool`, optional
        Whether to return the ``"residual"`` cube. `False` saves memory and time. Defaults to `True`.

    Returns
    -------
    `~ndcube.NDCollection`
        Maps with the spatial WCS of ``cube``:

        * One map per model parameter, with the name of the parameter, such as ``"mean_1"``.
        * ``"velocity_i"`` for each line ``i``: the Doppler velocity of its center in km/s.
        * For each Gaussian, Lorentzian or Moffat line ``i``, also ``"fwhm_i"``, the full width at
          half maximum in Å, ``"fwhm_velocity_i"``, the same width in km/s, and
          ``"integrated_intensity_i"``, the integral of the line in the unit of ``cube`` times Å.
        * ``"quality"``: the `FitQualityFlag` of each spectrum.
        * ``"residual"``, unless ``residual`` is `False`: ``cube`` minus the fitted model, with the
          WCS, uncertainty, mask and coordinates of ``cube``.

        Each map of a line stores the rest wavelength of that line, in Å, in ``meta["rest wavelength"]``.

    Raises
    ------
    TypeError
        If ``fitter`` does not hold the fit information of each spectrum.
    ValueError
        If every fit of a spectrum with usable pixels failed, for example because a model with bounds
        was fitted with wavelengths that are not in Å (see :ref:`irispy-tutorial-fitting`).
        Also if a key of ``rest_wavelength`` is not the name of a line of the model, or if a line has no
        ``rest_wavelength`` and is not named after a published line.

    Notes
    -----
    When the fit provides covariance, parameter and derived maps include a
    `~astropy.nddata.StdDevUncertainty`. Parameter uncertainties are the square roots of the
    covariance diagonal. They are NaN where there is no fit, for fixed or tied parameters, and
    where the fitter reports a variance of 0, as it does for a line far outside the window.

    Derived uncertainties use first-order covariance propagation. They are NaN if
    the uncertainty of any required parameter is NaN. Doppler velocity uses the line center.
    Both width maps use the width parameter and, for a Moffat profile, ``alpha``.
    Integrated intensity also depends on the amplitude :math:`A`.

    For a Gaussian, the full width at half maximum (FWHM) is
    :math:`2\sqrt{2\ln 2}\,|\sigma|` and the integral is :math:`\sqrt{2\pi}\,A|\sigma|`.
    For a Lorentzian, the FWHM is the absolute value of ``fwhm`` and the integral
    is :math:`\pi A\,\mathrm{FWHM}/2`.

    For a Moffat profile, the FWHM is :math:`2|\gamma|\sqrt{2^{1/\alpha}-1}` for
    :math:`\alpha > 0`. The integral :math:`\sqrt{\pi}\,A|\gamma|\,\Gamma(\alpha-1/2)/\Gamma(\alpha)`
    is finite only for :math:`\alpha > 1/2`. Otherwise, the integrated intensity
    and its uncertainty are NaN.

    A spectrum is `FitQualityFlag.NO_FIT` if its fit failed or all its pixels are masked or
    non-finite. The parameter and derived maps are NaN there.
    A spectrum is `FitQualityFlag.AT_BOUND` if a free parameter is at or beyond one of its bounds,
    with a relative tolerance of 1e-8, or if the fitter reports an active bound (the
    ``active_mask`` of `scipy.optimize.least_squares`).
    """
    names = fitted_model.param_names
    components = _components(fitted_model)
    values = {name: getattr(fitted_model, name).quantity for name in names}
    # Astropy leaves dimensionless parameters, such as the Moffat exponent, without a unit.
    for _, parameters in components:
        if any(values[name] is not None for name in parameters):
            for name in parameters:
                values[name] = u.Quantity(getattr(fitted_model, name).value) if values[name] is None else values[name]
    if unitless := [name for name, value in values.items() if value is None]:
        msg = (
            f"These parameters have no unit: {', '.join(unitless)}. Pass data_unit=cube.unit and "
            "world=(cube.spectral_axis,) to parallel_fit_dask."
        )
        raise ValueError(msg)
    fit_info = getattr(fitter, "fit_info", None)
    # LevMarLSQFitter reuses one dictionary for all spectra, so all of them would get the covariance of the last fit
    if isinstance(fitter, LevMarLSQFitter) or not isinstance(fit_info, FitInfoArrayContainer):
        msg = "fitter has no per-spectrum fit information; pass fit_info=True and a fitter other than LevMarLSQFitter."
        raise TypeError(msg)
    # Parameter.value is a scalar for one spectrum; Parameter.shape keeps the spatial axes.
    shape = np.broadcast_shapes(*(getattr(fitted_model, name).shape for name in names))
    values = {name: np.broadcast_to(value, shape, subok=True) for name, value in values.items()}
    rests = _fit_rest_wavelengths(components, rest_wavelength)
    cube = _in_memory(cube)
    usable = np.any(np.isfinite(cube.data) & ~_boolean_mask(cube), axis=cube._wavelength_axis)
    # If all pixels of a spectrum have zero weight, the fitter reports success at the starting values.
    failed = ~usable | np.any([np.isnan(value.value) for value in values.values()], axis=0)
    # A cube without any usable pixels, such as a slice of missing steps, still gives maps.
    if usable.any() and failed.all():
        msg = (
            "Every fit failed. Give missing pixels a finite value and a weight of 0. Bounds have no unit, so use "
            "wavelengths in the unit of the bounds, which is Å for make_line_model. The fitting tutorial shows how to "
            "find the cause."
        )
        raise ValueError(msg)
    values = {name: np.where(failed, np.nan, value.value) * value.unit for name, value in values.items()}
    # The covariance has only the free parameters, in the order of the model.
    free = [name for name in names if not (fitted_model.fixed[name] or fitted_model.tied[name])]
    covariance = _fit_property(fit_info, "param_cov", np.nan)
    if covariance is not None:
        covariance[failed] = np.nan
        # Astropy reports a variance of 0 if a parameter changes the model at no pixel, but its uncertainty is unknown
        diagonal = np.einsum("...ii->...i", covariance)
        diagonal[diagonal == 0] = np.nan

    def variance(gradient):
        """
        Return the first-order variance of a function of the free parameters.

        ``gradient`` has the derivative of the function for each parameter name.
        """
        if covariance is None:
            return None
        if any(name not in free for name in gradient):
            return np.full(shape, np.nan)
        terms = np.zeros(shape)
        for first, first_gradient in gradient.items():
            for second, second_gradient in gradient.items():
                terms += first_gradient * second_gradient * covariance[..., free.index(first), free.index(second)]
        return terms

    template = make_spatial_template(cube, cube._wavelength_axis)
    cubes = []
    rest_of = {name: rest for index, rest in rests.items() for name in components[index][1]}

    def add_map(name, value, unit, gradient, scale=1, *, rest):
        """
        Add a map of ``scale * value`` in ``unit``.

        Its uncertainty comes from ``gradient``, the gradient of ``value``.
        """
        terms = variance(gradient)
        error = None if terms is None else StdDevUncertainty(scale * np.sqrt(terms))
        map_cube = make_map_cube(template, scale * value, unit, mask_invalid=True, uncertainty=error)
        if rest is not None:
            map_cube.meta["rest wavelength"] = rest.copy()
        cubes.append((name, map_cube))

    for name in names:
        add_map(name, values[name].value, values[name].unit, {name: 1}, rest=rest_of.get(name))
    for index, rest in rests.items():
        leaf, parameters = components[index]
        amplitude, center = _height_and_center(leaf, parameters)
        speed = (_SPEED_OF_LIGHT / rest).to_value(u.km / u.s / u.AA)
        shift = (values[center] - rest).to_value(u.AA)
        add_map(f"velocity_{index}", shift, u.km / u.s, {center: values[center].unit.to(u.AA)}, speed, rest=rest)
        if not isinstance(leaf, _LINE_PROFILES):
            continue
        width, *exponent = parameters[2:]
        height, scale = values[amplitude].value, np.abs(values[width].value)
        if isinstance(leaf, models.Gaussian1D):
            to_fwhm, to_area = 2 * np.sqrt(2 * np.log(2)), np.sqrt(2 * np.pi)
        elif isinstance(leaf, models.Lorentz1D):
            to_fwhm, to_area = 1, np.pi / 2
        else:
            # A fit can end with an alpha of 0 or less, which has no half maximum, or below about 1e-3, where the width
            # overflows. The integral is finite only for alpha above 1/2.
            alpha = np.where(values[exponent[0]].value > 1e-3, values[exponent[0]].value, np.nan)
            to_fwhm, to_area = _moffat_fwhm(alpha), beta(np.where(alpha > 0.5, alpha, np.nan) - 0.5, 0.5)
        fwhm, area = to_fwhm * scale, to_area * height * scale
        sign = np.copysign(1, values[width].value)
        fwhm_gradient = {width: to_fwhm * sign}
        area_gradient = {amplitude: to_area * scale, width: to_area * height * sign}
        if exponent:
            x = np.log(2) / alpha
            fwhm_gradient[exponent[0]] = fwhm * x / (2 * alpha * np.expm1(-x))
            area_gradient[exponent[0]] = area * (digamma(alpha - 0.5) - digamma(alpha))
        to_angstrom, area_unit = values[width].unit.to(u.AA), cube.unit * u.AA
        to_area_unit = (values[amplitude].unit * values[width].unit).to(area_unit)
        add_map(f"fwhm_{index}", fwhm, u.AA, fwhm_gradient, to_angstrom, rest=rest)
        add_map(f"fwhm_velocity_{index}", fwhm, u.km / u.s, fwhm_gradient, to_angstrom * speed, rest=rest)
        add_map(f"integrated_intensity_{index}", area, area_unit, area_gradient, to_area_unit, rest=rest)

    quality = _fit_quality(cube, shape, fitted_model.bounds, fit_info, free, values, failed)
    cubes.append(("quality", make_map_cube(template, quality, u.dimensionless_unscaled)))
    aligned_axes = [tuple(range(len(shape)))] * len(cubes)
    if residual:
        # A Voigt profile warns about the NaN parameters of a spectrum without a fit
        with np.errstate(invalid="ignore"):
            model_values = fitted_model(cube.spectral_axis.reshape((-1,) + (1,) * len(shape)))
        cubes.append(("residual", cube - np.moveaxis(model_values, 0, cube._wavelength_axis)))
        # A cube built by hand can have its wavelengths on another axis than the last
        aligned_axes.append(tuple(axis for axis in range(cube.data.ndim) if axis != cube._wavelength_axis))
    return NDCollection(cubes, aligned_axes=tuple(aligned_axes))


@u.quantity_input
def calculate_non_thermal_velocity(
    fwhm,
    rest_wavelength: u.AA,
    *,
    ion,
    temperature: u.K = None,
    instrumental_fwhm: u.AA = None,
):
    r"""
    Calculate the non-thermal velocity of a line from a map of its full width at half
    maximum.

    The observed width :math:`W` is assumed to be the instrumental, thermal and non-thermal widths
    added in quadrature, as in ``eis_width2velocity`` :cite:p:`warren_eis_width2velocity`.
    For non-thermal or thermal broadening alone, this definition makes :math:`v_\mathrm{nt}` and the thermal speed
    :math:`\sqrt{2k_\mathrm{B}T/m}` the speeds at which the profile falls to :math:`1/e`:

    .. math::

        v_\mathrm{nt} = \frac{c}{\lambda\sqrt{4\ln 2}}\sqrt{W^2 - W_\mathrm{inst}^2 - W_\mathrm{th}^2},
        \qquad
        W_\mathrm{th} = \frac{\sqrt{4\ln 2}\,\lambda}{c}\sqrt{\frac{2k_\mathrm{B}T}{m}}.

    Parameters
    ----------
    fwhm : `~irispy.spectrograph.SGCube`
        A map of the Gaussian full width at half maximum, such as ``"fwhm_1"`` from a Gaussian
        fit processed by `make_fit_maps`. The ``"stddev"`` map of
        `~irispy.moments.calculate_moments` is a standard deviation, not a full width at half
        maximum: multiply it by :math:`\sqrt{8 \ln 2} \approx 2.355` first.
    rest_wavelength : `~astropy.units.Quantity`
        The rest wavelength :math:`\lambda` of the line.
    ion : `str`
        The ion, such as ``"Si IV"``. It gives the mass :math:`m`, the standard atomic weight of its element
        :cite:p:`prohaska2022`, and the default temperature.
    temperature : `~astropy.units.Quantity`, optional
        The ion temperature :math:`T`. Defaults to the temperature of maximum abundance of the ion in the
        line catalog (`~irispy.lines.get_lines`). Neutral atoms have no default.
    instrumental_fwhm : `~astropy.units.Quantity`, optional
        The instrumental width. Defaults to the spectral resolution of the passband of ``rest_wavelength``
        in `irispy.constants.INSTRUMENTAL_FWHM`, 26 mÅ in the FUV and 53 mÅ in the NUV
        :cite:p:`depontieu2014`.

    Returns
    -------
    `~irispy.spectrograph.SGCube`
        The non-thermal velocity in km/s, with the WCS of ``fwhm`` and its uncertainty propagated to
        first order if ``fwhm`` has one. It is masked where the width is masked, missing, or not larger
        than the combined instrumental and thermal width. For a result ``v``,
        ``v.mask & ~fwhm.mask & np.isfinite(fwhm.data)`` selects the pixels where the width is too small.

    Notes
    -----
    Quadrature subtraction assumes Gaussian observed, instrumental and thermal profiles.
    A Lorentzian or Moffat full width at half maximum from `make_fit_maps` cannot be used here.

    A temperature of maximum abundance from an ionization equilibrium, such as CHIANTI's
    :cite:p:`dere2023`, assumes optically thin lines and does not suit chromospheric lines such as
    Mg II.
    """
    if instrumental_fwhm is None:
        band = next((band for band, (low, high) in PASSBAND_LIMITS.items() if low <= rest_wavelength <= high), None)
        if band is None:
            msg = f"{rest_wavelength} is outside the IRIS passbands; pass instrumental_fwhm."
            raise ValueError(msg)
        instrumental_fwhm = INSTRUMENTAL_FWHM[band]
    element = ion.split()[0]
    if element not in ATOMIC_MASS:
        msg = f"irispy has no atomic mass for {ion!r}, only for ions of {', '.join(ATOMIC_MASS)}."
        raise ValueError(msg)
    if temperature is None:
        lines = _load_lines()
        lines = lines[lines["ion"] == ion]
        # Neutral atoms peak at the lowest temperature of the ionization equilibrium grid, which is not a real maximum
        if not len(lines) or lines["ion_stage"][0] == 1 or not np.isfinite(lines["log_t_max"][0]):
            msg = f"The line catalog has no formation temperature for {ion!r}; pass temperature."
            raise ValueError(msg)
        temperature = 10 ** lines["log_t_max"][0] * u.K
    speed = np.sqrt(2 * constants.k_B * temperature / ATOMIC_MASS[element])
    thermal_fwhm = np.sqrt(4 * np.log(2)) * rest_wavelength * speed / constants.c
    width = u.Quantity(fwhm.data, fwhm.unit).to_value(u.AA)
    radicand = width**2 - instrumental_fwhm.to_value(u.AA) ** 2 - thermal_fwhm.to_value(u.AA) ** 2
    scale = (constants.c / (rest_wavelength * np.sqrt(4 * np.log(2)))).to_value(u.km / u.s / u.AA)
    with np.errstate(invalid="ignore"):
        velocity = np.where((width > 0) & (radicand > 0), scale * np.sqrt(radicand), np.nan)
    uncertainty = None
    if (sigma := standard_deviation(fwhm)) is not None:
        width_error = sigma * fwhm.unit.to(u.AA)
        # dv/dW = scale**2 W / v
        with np.errstate(invalid="ignore", divide="ignore"):
            uncertainty = StdDevUncertainty(scale**2 * width * width_error / velocity)
    result = make_map_cube(fwhm, velocity, u.km / u.s, mask_invalid=True, uncertainty=uncertainty)
    result.meta["rest wavelength"] = rest_wavelength.to(u.AA)
    return result
