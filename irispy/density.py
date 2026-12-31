"""
Helpers for IRIS density diagnostics.
"""

import numpy as np

import astropy.units as u
from astropy.nddata import NDDataRef, StdDevUncertainty

__all__ = ["density_diagnostic"]


def density_diagnostic(intensity_numerator, intensity_denominator, density_grid, theoretical_ratio):
    """
    Calculate the density from an observed line ratio and a theoretical curve.

    Parameters
    ----------
    intensity_numerator, intensity_denominator : array-like, `~astropy.units.Quantity` or `~astropy.nddata.NDData`
        Measured integrated intensities of the numerator and denominator lines on the same pixels, such as two
        `~ndcube.NDCube` maps of one raster. The uncertainties of `~astropy.nddata.NDData` intensities give the
        limits of the density, and their masked pixels give NaN. An intensity without uncertainty is taken as exact.
    density_grid : `~astropy.units.Quantity`
        Densities in strictly increasing or decreasing order. If the grid represents another quantity,
        such as temperature in SolarSoft's
        `iris_te.pro <https://sohoftp.nascom.nasa.gov/solarsoft/iris/idl/sao/util/tian/iris_te.pro>`__,
        the ``"density"`` results give that quantity.
        Interpolation is linear in the grid values, even on a logarithmically spaced grid.
        To check for interpolation errors, repeat the calculation with a finer grid.
    theoretical_ratio : array-like or `~astropy.units.Quantity`
        Predicted line ratio at each point in ``density_grid``. Choose an interval where the ratio
        strictly increases or decreases so that each ratio corresponds to one density.
        The :ref:`O IV density example <sphx_glr_generated_gallery_analysis_06_oiv_density_diagnostics.py>`
        computes the ratio with `fiasco.Ion.contribution_function`. To use the increasing part of
        the O IV 1399.78 / 1401.16 Å table in SolarSoft's ``iris_ne_oiv.pro``, omit the first
        point from both arrays.

    Returns
    -------
    `dict`
        * ``"ratio"``: the observed ratio. It is NaN where the denominator is not positive or a pixel is masked.
        * ``"ratio_uncertainty"``: the uncertainty of the ratio, or `None` if neither intensity has one.
        * ``"density"``: the density for the observed ratio. It is NaN where the ratio is outside the curve.
        * ``"density_lower"``, ``"density_upper"``: the lowest and highest density within the uncertainty of
          the ratio, limited to the range of the curve. Both are `None` if neither intensity has an uncertainty.
        * ``"density_grid"``, ``"theoretical_ratio"``: the finite points of the input curve.

    Raises
    ------
    ValueError
        If the grid and ratio arrays differ in size, have fewer than two finite pairs or are
        not strictly monotonic.

    Notes
    -----
    SolarSoft's ``iris_ne_oiv.pro`` gives every pixel the density of the nearest ratio in its table, even
    where the ratio is outside the curve or both intensities are negative. These pixels do not measure a
    density, so they are NaN here.
    """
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

    numerator, denominator = NDDataRef(intensity_numerator), NDDataRef(intensity_denominator)
    # Astropy divides only two uncertainties of the same type
    for intensity in (numerator, denominator):
        if intensity.uncertainty is not None:
            intensity.uncertainty = intensity.uncertainty.represent_as(StdDevUncertainty)
    with np.errstate(divide="ignore", invalid="ignore"):
        quotient = numerator.divide(denominator)
    # Two negative intensities, where no line was measured, would give a positive ratio
    ratio = np.where(denominator.data > 0, quotient.data, np.nan)
    if quotient.mask is not None:
        ratio = np.where(quotient.mask, np.nan, ratio)
    ratio = u.Quantity(ratio, quotient.unit).to(u.one)

    # np.interp needs increasing ratios. Return the curve in the caller's order.
    x, y = theoretical_ratio, density
    if x[0] > x[-1]:
        x, y = x[::-1], y[::-1]
    ratio_uncertainty = density_lower = density_upper = None
    if quotient.uncertainty is not None:
        sigma = u.Quantity(quotient.uncertainty.array, quotient.unit)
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
