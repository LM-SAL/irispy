"""
Helpers for IRIS density diagnostics.
"""

import numpy as np

import astropy.units as u
from astropy.nddata import NDDataRef, StdDevUncertainty

from irispy.utils._spectral import standard_deviation

__all__ = ["density_diagnostic"]


def _with_standard_deviation(intensity):
    # An UnknownUncertainty, which astropy cannot propagate, is taken to be a standard deviation
    intensity = NDDataRef(intensity)
    if (sigma := standard_deviation(intensity)) is None:
        return intensity
    return NDDataRef(intensity.data, uncertainty=StdDevUncertainty(sigma), mask=intensity.mask, unit=intensity.unit)


def density_diagnostic(intensity_numerator, intensity_denominator, density_grid, theoretical_ratio):
    """
    Map an observed IRIS line ratio onto a theoretical density curve.

    Parameters
    ----------
    intensity_numerator, intensity_denominator : array-like, `~astropy.units.Quantity` or `~astropy.nddata.NDData`
        Measured integrated intensities of the numerator and denominator lines on the same pixels, such as two
        `~ndcube.NDCube` maps of one raster. The uncertainties of `~astropy.nddata.NDData` intensities give the
        density bounds, and their masked pixels give NaN. An intensity without uncertainty counts as exact.
    density_grid : `~astropy.units.Quantity`
        Densities at which ``theoretical_ratio`` is sampled. It can be any quantity the ratio depends
        on, such as the temperature, as in SolarSoft's
        `iris_te.pro <https://sohoftp.nascom.nasa.gov/solarsoft/iris/idl/sao/util/tian/iris_te.pro>`__;
        the ``"density"`` results are then values of that quantity.
        Interpolation is linear in the values of ``density_grid``, even on a logarithmically spaced grid.
        To check for interpolation errors, repeat the calculation with a finer grid.
    theoretical_ratio : array-like or `~astropy.units.Quantity`
        Theoretical ratio of the numerator line to the denominator line at each ``density_grid``, such as one
        computed with `fiasco.Ion.contribution_function`, as in the
        :ref:`O IV density example <sphx_glr_generated_gallery_analysis_06_oiv_density_diagnostics.py>`, or the
        increasing part of the O IV 1399.78 / 1401.16 Å table in SolarSoft's ``iris_ne_oiv.pro``
        (omit the first point, where the ratio decreases).
        Supply one strictly increasing or decreasing interval. If a ratio corresponds to several
        densities, choose the interval before calling this function.

    Returns
    -------
    `dict`
        * ``"ratio"`` — the observed ratio, NaN where the denominator is 0 or a pixel is masked
        * ``"ratio_uncertainty"`` — its uncertainty, NaN where the ratio is NaN, `None` for intensities without
          uncertainties
        * ``"density"`` — the density at the ratio, NaN off the curve
        * ``"density_lower"``, ``"density_upper"`` — the densities at the ratio minus and plus its uncertainty,
          `None` for intensities without uncertainties. A bound at an end of the curve means the error bar runs
          off the curve.
        * ``"density_grid"``, ``"theoretical_ratio"`` — the finite points of the input curve

    Raises
    ------
    ValueError
        If the arrays differ in size, have fewer than two finite pairs or fail to increase or decrease strictly.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        quotient = _with_standard_deviation(intensity_numerator).divide(_with_standard_deviation(intensity_denominator))
    ratio = np.where(np.isfinite(quotient.data), quotient.data, np.nan)
    if quotient.mask is not None:
        ratio = np.where(quotient.mask, np.nan, ratio)
    ratio = u.Quantity(ratio, quotient.unit).to(u.one)
    ratio_uncertainty = None
    density = np.ravel(u.Quantity(density_grid))
    theoretical_ratio = np.ravel(u.Quantity(theoretical_ratio, u.one).value)
    if density.shape != theoretical_ratio.shape:
        msg = "density_grid and theoretical_ratio must have the same size."
        raise ValueError(msg)
    finite = np.isfinite(density.value) & np.isfinite(theoretical_ratio)
    density, theoretical_ratio = density[finite], theoretical_ratio[finite]
    if theoretical_ratio.size < 2:
        msg = "The curve must have at least two finite points."
        raise ValueError(msg)
    for name, values in (("density_grid", density.value), ("theoretical_ratio", theoretical_ratio)):
        step = np.diff(values)
        if not (np.all(step > 0) or np.all(step < 0)):
            msg = f"{name} must increase or decrease strictly over the selected interval."
            raise ValueError(msg)

    # np.interp needs increasing ratios. Return the curve in the caller's order.
    x, y = theoretical_ratio, density
    if x[0] > x[-1]:
        x, y = x[::-1], y[::-1]
    density_lower = density_upper = None
    if quotient.uncertainty is not None:
        sigma = u.Quantity(quotient.uncertainty.represent_as(StdDevUncertainty).array, quotient.unit)
        ratio_uncertainty = np.where(np.isnan(ratio), np.nan, sigma.to(u.one))
        # Clamp only the error bars to the curve endpoints, as in iris_ne_oiv.pro.
        minus = np.interp((ratio - ratio_uncertainty).value, x, y)
        plus = np.interp((ratio + ratio_uncertainty).value, x, y)
        density_lower = np.fmin(minus, plus)
        density_upper = np.fmax(minus, plus)

    return {
        "ratio": ratio,
        "ratio_uncertainty": ratio_uncertainty,
        "density": np.interp(ratio.value, x, y, left=np.nan, right=np.nan),
        "density_lower": density_lower,
        "density_upper": density_upper,
        "density_grid": density,
        "theoretical_ratio": u.Quantity(theoretical_ratio, u.one),
    }
