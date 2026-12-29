"""
Starting models for fitting IRIS spectral lines with astropy.
"""

import warnings

import numpy as np
from scipy.special import beta, digamma

import astropy.units as u
from astropy import constants
from astropy.modeling import models
from astropy.modeling.fitting import FitInfoArrayContainer
from astropy.nddata import StdDevUncertainty

from irispy.spectrograph import RasterCollection
from irispy.utils._spectral import (
    _QualityFlag,
    _to_unit,
    check_positive_scalar,
    check_scaled,
    make_map_cube,
    make_spatial_template,
    standard_deviation,
)
from irispy.utils.constants import ATOMIC_MASS, INSTRUMENTAL_FWHM, PASSBAND_LIMITS
from irispy.utils.lines import _BLEND_WIDTH, _load_lines, get_lines
from irispy.utils.utils import _boolean_mask

__all__ = [
    "FitQualityFlag",
    "line_model",
    "maps_from_fit",
    "non_thermal_velocity",
    "starts_from_model",
]

_SPEED_OF_LIGHT = constants.c.to(u.km / u.s)
_LINE_PROFILES = (models.Gaussian1D, models.Lorentz1D, models.Moffat1D)
# The backgrounds and the name of the constant term of each.
_BACKGROUNDS = {models.Const1D: "amplitude", models.Linear1D: "intercept", models.Polynomial1D: "c0"}
# The lines fitted as their blue and red emission peaks, k2v and k2r or h2v and h2r.
_MG_II_PEAKS = {"Mg II k": "Mg II 2796", "Mg II h": "Mg II 2803"}
_NAMED_LINES = _MG_II_PEAKS | {f"{line[-1]}2{side}": name for line, name in _MG_II_PEAKS.items() for side in "vr"}


def _wavelength(cube):
    """
    The wavelengths of ``cube`` in Å.
    """
    return cube.axis_world_coords(cube.wavelength_axis)[0].to(u.AA)


def _rest_wavelength(line):
    """
    The catalog rest wavelength in Å of the documented line named by its ion and a
    wavelength in Å within 1 Å of it, such as ``"Si IV 1403"``.
    """
    ion, _, near = str(line).rpartition(" ")
    lines = get_lines(main_only=True)
    wavelength = lines["wavelength"][lines["ion"] == ion].to_value(u.AA)
    distance = np.abs(wavelength - float(near)) if near.replace(".", "", 1).isdigit() else np.inf
    close = wavelength[distance <= 1]
    if not close.size or np.ptp(close) > _BLEND_WIDTH.to_value(u.AA):
        msg = (
            f"No single documented line {line!r}; name one by its ion and wavelength in Å, such as "
            "'Si IV 1403' or 'C II 1335.71', or pass rest_wavelength to maps_from_fit."
        )
        raise ValueError(msg)
    return wavelength[np.argmin(distance)]


def _spectra(cube):
    """
    The data of ``cube`` with masked and non-finite pixels set to NaN, its spectra along
    the last axis.
    """
    data = np.asarray(cube.data, dtype=float)
    kept = np.isfinite(data) & ~_boolean_mask(cube)
    return np.moveaxis(np.where(kept, data, np.nan), cube.wavelength_axis, -1)


def _background_level(spectra):
    """
    A start for the background of each spectrum: its 10th percentile, as in the gallery
    examples.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)  # Fully masked spectra.
        return np.nanpercentile(spectra, 10, axis=-1)


def line_model(lines):
    """
    A starting model for documented IRIS lines: one Gaussian per line on a constant
    background.

    Give it a start in every spectrum of a cube with `starts_from_model`.

    Parameters
    ----------
    lines : `list` of `str`
        Documented lines of the line catalog (`~irispy.utils.lines.get_lines`), each named by its
        ion and its wavelength in Å to within 1 Å, such as ``"Si IV 1403"``, or ``"Mg II k"`` or
        ``"Mg II h"``. A name within 1 Å of separate lines of its ion, such as ``"C II 1335"``,
        needs more digits, such as ``"C II 1335.71"``.

    Returns
    -------
    `~astropy.modeling.CompoundModel`
        A `~astropy.modeling.functional_models.Const1D` background, ``amplitude_0``, plus the
        Gaussians in the order of ``lines``, numbered from 1, with means and standard deviations
        in Å. The components are named ``"background"``, after their lines, such as
        ``"Si IV 1403"``, and ``"k2v"``, ``"k2r"``, ``"h2v"`` and ``"h2r"`` for the Mg II peaks.

    Notes
    -----
    Each Gaussian starts at its line's rest wavelength in the catalog with a standard deviation
    of 0.05 Å. Mg II k and h get two Gaussians each, for the blue and red emission peaks (k2v
    and k2r, or h2v and h2r) as in the Gaussian decomposition of :cite:t:`itn39`. These start
    0.15 Å either side of the rest wavelength, and their means stay within 40 km/s of it, the
    search range of :cite:t:`leenaarts2013`, and their amplitudes stay positive. They are a proxy for the peaks, which
    :cite:t:`itn39` warns are hard to recover in complex profiles, such as those of flare ribbons.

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
    The names in the full model of the parameters for the height and center of a line.
    """
    height = [name for own, name in zip(leaf.param_names, names, strict=True) if own.startswith("amplitude")]
    center = [name for own, name in zip(leaf.param_names, names, strict=True) if own in ("mean", "x_0")]
    if len(height) != 1 or len(center) != 1:
        msg = (
            f"{type(leaf).__name__} is not a Const1D, Linear1D or Polynomial1D background, nor a line: a line has one "
            "parameter for its height, whose name starts with 'amplitude', and one for its center, 'mean' or 'x_0'."
        )
        raise TypeError(msg)
    return height[0], center[0]


def _moffat_fwhm(alpha):
    """
    Full width at half maximum in units of the absolute value of gamma.
    """
    return 2 * np.sqrt(np.expm1(np.log(2) / alpha))


def starts_from_model(model, cube):
    """
    Estimate starting values for fitting a model to each spectrum in a cube.

    Parameters
    ----------
    model : `~astropy.modeling.Model`
        A line, or a sum of lines and constant, linear or polynomial backgrounds, with one
        value per parameter. A line can be any profile with its peak at a parameter called
        ``mean`` or ``x_0`` and one height, called ``amplitude`` or, as in
        `~astropy.modeling.functional_models.Voigt1D`, ``amplitude_L``.
        Use `line_model` or a model fitted to one spectrum. Give parameters without
        units, and all bounds, in Å and the cube's unit.
    cube : `~irispy.spectrograph.SpectrogramCube`
        The cube to fit, read with ``memmap=False`` and cropped to the wavelengths to fit.

    Returns
    -------
    `~astropy.modeling.Model`
        A copy of ``model`` for `astropy.modeling.fitting.parallel_fit_dask`.
        Each parameter has the spatial shape of ``cube``, in Å and the unit of ``cube``
        if ``model`` has units. The copy retains the model's fixed parameters, ties and bounds.

    Notes
    -----
    A constant background starts at the 10th percentile of each spectrum. For a linear
    or polynomial background, the slope and higher-order terms are subtracted before
    estimating the constant term. Line heights are measured relative to the
    background after applying the model's constraints.

    Each line starts at the strongest peak within two widths of its model center. The
    width is the standard deviation for a Gaussian and the full width at half maximum for
    any other profile. The amplitude gives it the peak intensity minus the background at that
    wavelength, and the other parameters, such as the widths, keep their model values.
    For absorption, the search finds the deepest dip. If the bounds allow both emission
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
    with no usable pixels gets a NaN background estimate. A line centered outside
    the wavelength range of ``cube``, or a parameter with bounds and a unit other than
    the one its bounds are read in, raises a `ValueError`. So does a profile with no peak
    at its center, such as one with a width of zero. A component that is neither a line
    nor one of these backgrounds raises a `TypeError`.
    """
    check_scaled(cube)
    if any(np.ndim(getattr(model, name).value) for name in model.param_names):
        msg = "model has array parameters; pass one with a value per parameter, such as one fitted to one spectrum."
        raise ValueError(msg)
    nodes = model.traverse_postorder(include_operator=True) if model.n_submodels > 1 else []
    if operators := sorted({node for node in nodes if isinstance(node, str)} - {"+"}):
        msg = f"model joins its components with {', '.join(map(repr, operators))}; pass a sum of backgrounds and lines."
        raise ValueError(msg)
    # The fitter works in these units, so the bounds and ties are in them too.
    units = {"x": 1 * u.AA, "y": 1 * cube.unit}
    has_units = any(getattr(model, name).unit is not None for name in model.param_names)
    # A model without units may not know them, such as one made with astropy's custom_model.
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
    wavelength = _wavelength(cube).value
    spectra = _spectra(cube)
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
            f"model has lines at {', '.join(f'{center:.2f}' for center in outside)} Å, outside the cube's "
            f"{wavelength.min():.2f}-{wavelength.max():.2f} Å; leave them out of the model or crop the cube to them."
        )
        raise ValueError(msg)
    # The background without its first adjustable constant term, which starts at the level left in each spectrum.
    level, constant = np.zeros_like(wavelength), None
    for leaf, names in components:
        if term := _BACKGROUNDS.get(type(leaf)):
            name = names[leaf.param_names.index(term)]
            level += leaf(wavelength)
            if constant is None and name in adjustable:
                constant = name
                level -= fitted[name]
    starts = {}
    if not any(type(leaf) in _BACKGROUNDS for leaf, _ in components):
        level = _background_level(spectra)[..., np.newaxis]
    elif constant is not None:
        starts[constant] = np.clip(_background_level(spectra - level), *seeded.bounds[constant])
        level = level + starts[constant][..., np.newaxis]
    amplitudes, gains, reaches, signs = [], [], [], []
    for (leaf, names), (name, center) in zip(lines, line_names, strict=True):
        amplitude = fitted[name]
        # The height of a Voigt, for one, is not its amplitude but in proportion to it.
        parameters = fitted | {name: 1}
        # The search radius in half widths at half maximum: two standard deviations of a Gaussian, as a wider search
        # confuses the two peaks of Mg II k, and two full widths of the profiles with broader wings.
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
    # Lines on the same side of the background with centers within a pixel of each other, such as a narrow core
    # and a broad component of one line, share one peak rather than split the pixels at the midpoint of their centers.
    spacing = np.min(np.abs(np.diff(wavelength)), initial=np.inf)
    groups = []
    for index in sorted(range(len(centers)), key=lambda index: (signs[index], centers[index])):
        # Against the group's lowest center, so that a group spans less than a pixel.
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
        found = height > 0  # Otherwise no pixel lies beyond the background on the side of the line.
        # Fixed amplitudes stay, and the others share what they leave of the peak, so that the starts add up to it.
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
    # As parallel_fit_dask itself gives a model one spectrum's parameters, keeping its constraints.
    seeded._reset_parameters(**{name: np.broadcast_to(value, spectra.shape[:-1]) for name, value in values.items()})
    return seeded.with_units_from_data(**units) if has_units else seeded


class FitQualityFlag(_QualityFlag):
    """
    Quality flags for the per-spectrum fits in `maps_from_fit`, most severe first.

    `OK` only means that the fitter converged within the bounds. A fit to noise gets it
    too, so check the signal-to-noise ratio and the reduced chi-square as in
    :ref:`irispy-tutorial-fitting`.
    """

    OK = (0, "ok")
    NO_FIT = (1, "no fit: the fit failed or the spectrum has no usable pixel")
    NOT_CONVERGED = (2, "the fitter reports no success")
    AT_BOUND = (3, "a parameter stopped at one of its bounds")
    MASKED_INPUT = (4, "the spectrum has masked pixels")


def _fit_property(fit_info, name, fill):
    """
    The fit property ``name`` as an array, ``fill`` where a fit has none, or `None` if
    no fit has it.

    `~astropy.modeling.fitting.FitInfoArrayContainer.get_property_as_array` fails on the 0
    that `~astropy.modeling.fitting.parallel_fit_dask` leaves for an all-NaN spectrum, and gives
    zeros for the `None` of a fit that raised.
    """
    # fit_info[index] raises a KeyError for the entries of a fit_info naming its keys.
    found = list(fit_info._fit_info_array.flat)
    found = [info.get(name) if isinstance(info, dict) else None for info in found]
    template = next((np.asarray(value) for value in found if value is not None), None)
    if template is None:
        return None
    values = [np.full(template.shape, fill) if value is None else value for value in found]
    return np.reshape(np.asarray(values, dtype=float), fit_info.shape + template.shape)


def maps_from_fit(fitted_model, cube, *, fitter, rest_wavelength=None, residual=True):
    r"""
    Maps of the parameters of a model fitted to every spectrum of a cube.

    Parameters
    ----------
    fitted_model : `~astropy.modeling.Model`
        The model returned by `astropy.modeling.fitting.parallel_fit_dask`, with parameters shaped
        like the spatial axes of ``cube``. All parameters must have units except
        dimensionless ones such as the Moffat exponent ``alpha``. Pass ``data_unit`` when fitting.
    cube : `~irispy.spectrograph.SpectrogramCube`
        The cube that was fitted.
    fitter : `~astropy.modeling.fitting.Fitter`
        The fitter passed to `~astropy.modeling.fitting.parallel_fit_dask`, with ``fit_info=True``
        or ``fit_info`` naming the keys read here: ``"param_cov"`` for the uncertainties, and
        ``"success"`` and ``"active_mask"`` for `FitQualityFlag.NOT_CONVERGED` and
        `FitQualityFlag.AT_BOUND`, which `~astropy.modeling.fitting.TRFLSQFitter` and the other
        fitters built on `scipy.optimize.least_squares` report.
    rest_wavelength : `~astropy.units.Quantity` or `dict`, optional
        One positive, finite scalar wavelength for all lines or a `dict` giving one
        per named component, such as ``{"broad": 1402.77 * u.AA}``.
        It can be left out for a component named after a documented line by `line_model` or the
        user, such as ``"Si IV 1403"`` or ``"k2v"``, which uses that line's wavelength.
    residual : `bool`, optional
        Whether to return the ``"residual"`` cube. `False` leaves it out, which saves memory and
        time when only the maps are needed. Defaults to `True`.

    Returns
    -------
    `~irispy.spectrograph.RasterCollection`
        Maps with the spatial WCS of ``cube``:

        * one per model parameter, keyed by its name, such as ``"mean_1"``;
        * for each line ``i``, ``"velocity_i"``, the Doppler velocity of its center in km/s;
        * for each Gaussian, Lorentzian or Moffat line ``i``, also ``"fwhm_i"``, its full width at
          half maximum in Å, ``"fwhm_velocity_i"``, that width in km/s, and
          ``"integrated_intensity_i"``, its integral in the unit of ``cube`` times Å;
          ``"velocity_i"`` and ``"fwhm_velocity_i"`` hold the rest wavelength they are
          against in ``meta["fit_rest_wavelength"]``, in nm;
        * ``"quality"``, a `FitQualityFlag` for each spectrum, the most severe that applies;
        * ``"residual"``, unless ``residual`` is `False`, ``cube`` minus the fitted model,
          retaining its WCS, uncertainty, mask and coordinates.

    Raises
    ------
    ValueError
        If every fit of a spectrum with a usable pixel failed, as when a model with bounds is
        fitted against wavelengths that are not in Å; see :ref:`irispy-tutorial-fitting`. If a key
        of ``rest_wavelength`` is not the name of a line of the model, or
        if a component is not named after a documented line and has no ``rest_wavelength``.

    Notes
    -----
    When the fit provides covariance, parameter and derived maps include a
    `~astropy.nddata.StdDevUncertainty`. Parameter uncertainties are the square roots of the
    covariance diagonal, NaN where there is no fit and for fixed or tied parameters.

    Derived uncertainties use first-order covariance propagation. They are NaN if
    any required parameter is fixed or tied. Doppler velocity uses the line center.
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

    A spectrum is `FitQualityFlag.NO_FIT`, and NaN in the parameter and derived maps, where its
    fit failed or where it has no usable pixel, one that is finite and not masked.
    A spectrum is `FitQualityFlag.AT_BOUND` where a free parameter is at or beyond one of its
    bounds, to within 1e-8 times the larger of their magnitudes in that spectrum, or where the
    fitter reports the bound as active (the ``active_mask`` of `scipy.optimize.least_squares`).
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
        msg = f"{', '.join(unitless)} have no unit; fit the model with data_unit or start it with units."
        raise ValueError(msg)
    fit_info = getattr(fitter, "fit_info", None)
    if not isinstance(fit_info, FitInfoArrayContainer):
        msg = "fitter has no per-spectrum fit information; pass fit_info=True to parallel_fit_dask."
        raise TypeError(msg)
    # Parameter.value is a scalar for one spectrum; Parameter.shape keeps the spatial axes.
    shape = np.broadcast_shapes(*(getattr(fitted_model, name).shape for name in names))
    values = {name: np.broadcast_to(value, shape, subok=True) for name, value in values.items()}
    usable = np.any(np.isfinite(cube.data) & ~_boolean_mask(cube), axis=cube.wavelength_axis)
    # A spectrum without usable pixels, given zero weights, "converges" at its start with a zero covariance.
    failed = ~usable | np.any([np.isnan(value.value) for value in values.values()], axis=0)
    # A cube with no usable pixels at all, such as a slab of missing steps, still gives its maps.
    if usable.any() and failed.all():
        msg = (
            "Every fit of a spectrum with data failed, giving NaN parameters; see Things to know in the fitting "
            "tutorial, and pass diagnostics='error' and a diagnostics_path to parallel_fit_dask to see the errors."
        )
        raise ValueError(msg)
    values = {name: np.where(failed, np.nan, value.value) * value.unit for name, value in values.items()}
    # The covariance covers the free parameters only, in the order of the model's.
    free = [name for name in names if not (fitted_model.fixed[name] or fitted_model.tied[name])]
    covariance = _fit_property(fit_info, "param_cov", np.nan)
    if covariance is not None:
        covariance[failed] = np.nan
    lines = {i: leaf.name for i, (leaf, _) in enumerate(components) if {"mean", "x_0"} & set(leaf.param_names)}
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

    def variance(gradient):
        """
        First-order variance of a function of the free parameters, given its gradient by
        parameter name.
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

    def scaled(variance_value, scale):
        """
        The standard deviation of ``scale`` times a quantity of variance
        ``variance_value``.
        """
        return None if variance_value is None else np.abs(scale) * np.sqrt(variance_value)

    one = np.ones(shape)
    maps = [(name, values[name], scaled(variance({name: one}), 1)) for name in names]
    velocity_rests = {}  # The rest wavelength of each velocity map.
    for index, rest in rests.items():
        check_positive_scalar(rest, "rest_wavelength")
        leaf, parameters = components[index]
        amplitude, center = _height_and_center(leaf, parameters)
        speed = (_SPEED_OF_LIGHT / rest).to_value(u.km / u.s / values[center].unit)
        velocity = speed * (values[center].value - rest.to_value(values[center].unit))
        maps.append((f"velocity_{index}", velocity * u.km / u.s, scaled(variance({center: one}), speed)))
        velocity_rests[f"velocity_{index}"] = rest
        if not isinstance(leaf, _LINE_PROFILES):
            continue
        width = parameters[2]
        height = values[amplitude].value
        scale = values[width].value
        # Apply the common FWHM scale after propagating the covariance.
        fwhm_gradient = {width: one}
        area_gradient = {}
        if isinstance(leaf, models.Gaussian1D):
            to_fwhm, to_area = 2 * np.sqrt(2 * np.log(2)), np.sqrt(2 * np.pi)
        elif isinstance(leaf, models.Lorentz1D):
            to_fwhm, to_area = 1, np.pi / 2
        else:
            alpha_name = parameters[3]
            alpha = values[alpha_name].value
            # Fits can end at an alpha of 0 or less, which has no half maximum, or too small for a finite one.
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                to_fwhm = _moffat_fwhm(alpha)
                to_fwhm = np.where(np.isfinite(to_fwhm), to_fwhm, np.nan)
                x = np.log(2) / alpha
                fwhm_gradient[alpha_name] = scale * x / (2 * alpha * np.expm1(-x))
            area_alpha = np.where(alpha > 0.5, alpha, np.nan)
            to_area = beta(area_alpha - 0.5, 0.5)
            area_gradient[alpha_name] = (
                to_area * height * np.abs(scale) * (digamma(area_alpha - 0.5) - digamma(area_alpha))
            )

        area_gradient[amplitude] = to_area * np.abs(scale)
        area_gradient[width] = to_area * np.sign(scale) * height
        per_angstrom = (_SPEED_OF_LIGHT / rest).to_value(u.km / u.s / u.AA)
        width_scale = to_fwhm * values[width].unit.to(u.AA)
        fwhm = width_scale * np.abs(scale)
        area = to_area * values[amplitude] * np.abs(values[width])
        area_error = scaled(variance(area_gradient), area.unit.to(cube.unit * u.AA))
        fwhm_variance = variance(fwhm_gradient)
        maps += [
            (f"fwhm_{index}", fwhm * u.AA, scaled(fwhm_variance, width_scale)),
            (
                f"fwhm_velocity_{index}",
                fwhm * per_angstrom * u.km / u.s,
                scaled(fwhm_variance, width_scale * per_angstrom),
            ),
            (f"integrated_intensity_{index}", area.to(cube.unit * u.AA), area_error),
        ]
        velocity_rests[f"fwhm_velocity_{index}"] = rest

    quality = np.full(shape, FitQualityFlag.OK, dtype=np.uint8)
    quality[np.any(_boolean_mask(cube), axis=cube.wavelength_axis)] = FitQualityFlag.MASKED_INPUT
    for name in free:
        value = values[name].value
        # +1 for the lower bound and -1 for the upper; beyond counts, as LMLSQFitter returns clipped parameters there.
        for bound, side in zip(fitted_model.bounds[name], (1, -1), strict=True):
            if bound is not None and np.isfinite(bound):
                # Per spectrum, so that a runaway fit cannot widen the tolerance for the others.
                tolerance = 1e-8 * np.maximum(np.abs(value), abs(bound))
                quality[side * (value - bound) <= tolerance] = FitQualityFlag.AT_BOUND
    # TRFLSQFitter stops strictly inside a bound, within its own tolerance of it.
    active = _fit_property(fit_info, "active_mask", 0)
    if active is not None:
        quality[np.any(active != 0, axis=-1)] = FitQualityFlag.AT_BOUND
    success = _fit_property(fit_info, "success", 0)
    if success is not None:
        quality[success == 0] = FitQualityFlag.NOT_CONVERGED
    quality[failed] = FitQualityFlag.NO_FIT

    template = make_spatial_template(cube, cube.wavelength_axis)
    cubes = [
        (
            name,
            make_map_cube(
                template,
                value.value,
                value.unit,
                mask_invalid=True,
                uncertainty=None if error is None else StdDevUncertainty(error),
            ),
        )
        for name, value, error in maps
    ]
    for name, map_cube in cubes:
        if name in velocity_rests:
            map_cube.meta["fit_rest_wavelength"] = velocity_rests[name].to(u.nm)
    cubes.append(("quality", make_map_cube(template, quality, u.dimensionless_unscaled)))
    if residual:
        model_values = fitted_model(_wavelength(cube).reshape((-1,) + (1,) * len(shape)))
        cubes.append(("residual", cube - np.moveaxis(model_values, 0, -1)))
    return RasterCollection(cubes, aligned_axes=(tuple(range(len(shape))),) * len(cubes))


@u.quantity_input
def non_thermal_velocity(
    fwhm,
    rest_wavelength: u.AA,
    *,
    instrumental_fwhm: u.AA = None,
    thermal_fwhm: u.AA = None,
    temperature: u.K = None,
    ion=None,
):
    r"""
    The non-thermal velocity of a line from a map of its full width at half maximum.

    The observed width :math:`W` is taken as the instrumental and thermal widths and a
    non-thermal broadening added in quadrature, as in ``eis_width2velocity``
    :cite:p:`warren_eis_width2velocity`, with :math:`v_\mathrm{nt}` and the thermal speed
    :math:`\sqrt{2k_\mathrm{B}T/m}` the speeds at which the profile falls to :math:`1/e`:

    .. math::

        v_\mathrm{nt} = \frac{c}{\lambda\sqrt{4\ln 2}}\sqrt{W^2 - W_\mathrm{inst}^2 - W_\mathrm{th}^2},
        \qquad
        W_\mathrm{th} = \frac{\sqrt{4\ln 2}\,\lambda}{c}\sqrt{\frac{2k_\mathrm{B}T}{m}}.

    Parameters
    ----------
    fwhm : `~irispy.spectrograph.SpectrogramCube`
        A map of the Gaussian full width at half maximum, such as ``"fwhm_1"`` from a Gaussian
        fit processed by `maps_from_fit`. The ``"width"`` map of
        `~irispy.utils.moments.calculate_moments` is a standard deviation, not a full width at half
        maximum: multiply it by :math:`\sqrt{8 \ln 2} \approx 2.355` first.
    rest_wavelength : `~astropy.units.Quantity`
        The rest wavelength :math:`\lambda` of the line.
    instrumental_fwhm : `~astropy.units.Quantity`, optional
        The instrumental width. Defaults to the spectral resolution of the passband of ``rest_wavelength``
        in `irispy.utils.constants.INSTRUMENTAL_FWHM`, 26 mÅ in the FUV and 53 mÅ in the NUV
        :cite:p:`depontieu2014`.
    thermal_fwhm : `~astropy.units.Quantity`, optional
        The thermal width. Defaults to the width above for the mass of ``ion`` and ``temperature``.
    temperature : `~astropy.units.Quantity`, optional
        The ion temperature :math:`T`. Defaults to the ion's temperature of maximum abundance in the
        line catalog (`~irispy.utils.lines.get_lines`), which neutral ions do not have.
    ion : `str`, optional
        The ion, such as ``"Si IV"``, for its mass :math:`m`, the standard atomic weight of its element
        :cite:p:`prohaska2022`, and its temperature. Needed unless ``thermal_fwhm`` is given.

    Returns
    -------
    `~irispy.spectrograph.SpectrogramCube`
        The non-thermal velocity in km/s, with the WCS of ``fwhm`` and its uncertainty propagated to
        first order if ``fwhm`` has one. It is masked where the width is masked or missing, or not
        above the instrumental and thermal widths. For a result ``v``,
        ``v.mask & ~fwhm.mask & np.isfinite(fwhm.data)`` picks out the pixels where the width is too
        narrow.

    Notes
    -----
    Quadrature subtraction assumes Gaussian observed, instrumental and thermal profiles.
    A Lorentzian or Moffat full width at half maximum from `maps_from_fit` cannot be used here.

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
    if thermal_fwhm is None:
        if ion is None:
            msg = "Pass ion, for its mass and temperature, or thermal_fwhm."
            raise ValueError(msg)
        element = ion.split()[0]
        if element not in ATOMIC_MASS:
            msg = f"No atomic mass for {ion!r}; pass thermal_fwhm."
            raise ValueError(msg)
        if temperature is None:
            lines = _load_lines()
            lines = lines[lines["ion"] == ion]
            # Neutral ions sit at the lower edge of the ionization equilibrium's temperature grid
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
    return make_map_cube(fwhm, velocity, u.km / u.s, mask_invalid=True, uncertainty=uncertainty)
