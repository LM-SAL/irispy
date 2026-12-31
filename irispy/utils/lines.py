"""
Query the packaged IRIS spectral line database.
"""

from functools import cache

import numpy as np

import astropy.units as u
from astropy.table import QTable

from irispy.data import ROOTDIR

__all__ = ["get_lines"]

_REGIONS = ("quiet_sun", "active_region", "flare", "flare_1e16")
_ABUNDANCES = ("coronal", "photospheric")
_PASSBANDS = ("FUV1", "FUV2", "NUV")
# A ranked query leaves out lines weaker than this fraction of the strongest predicted line in the passband
_MINIMUM_STRENGTH = 0.02
# Documented lines closer than this count as one blended line. The blends in the catalog (C II 1335.66 and 1335.71,
# O IV and S IV 1404.81, and the Mg II triplet lines at 2798.75 and 2798.82) are at most 0.07 Å wide. Other documented
# lines are at least 0.2 Å apart.
_BLEND_WIDTH = 0.1 * u.AA


@cache
def _load_lines():
    # Keep empty strings as strings rather than masked values.
    return QTable.read(ROOTDIR / "iris_lines.ecsv.gz", format="ascii.ecsv", fill_values=[])


def get_lines(
    wavelength_range=None,
    *,
    region=None,
    abundance=None,
    minimum_strength=None,
    main_only=False,
):
    """
    Query the packaged IRIS spectral line catalog.

    Parameters
    ----------
    wavelength_range : `~astropy.units.Quantity`, optional
        Two endpoints in any spectral unit, in either order; both are included.
        Wavelengths are in vacuum.
    region : `str`, optional
        Rank by predicted strength in the ``'quiet_sun'``, ``'active_region'``,
        ``'flare'`` or ``'flare_1e16'`` reference model, strongest first within each
        passband. ``'flare_1e16'`` is the flare model at an electron pressure of
        1e16 K cm-3 instead of 3e15. Requires ``abundance``. By default, lines are
        in wavelength order.
    abundance : `str`, optional
        ``'coronal'`` or ``'photospheric'``. Requires ``region``.
    minimum_strength : `float`, optional
        Requires ``region``. Keep the documented lines, and the lines of ionization stage III
        and higher with at least this fraction of the strength of the strongest one in the
        passband. Defaults to 0.02. With 0, every line is kept, and lines without a predicted
        strength come last.
    main_only : `bool`, optional
        Return only the documented IRIS lines. Their citation keys are in the ``reference`` column.

    Returns
    -------
    `~astropy.table.QTable`
        A copy of the selected lines. Strengths (``intensity_<region>_<abundance>``)
        are relative to the strongest stage III or higher line in each passband.
        ``category`` is ``'flare'``, ``'coronal'``, ``'transition_region'``,
        ``'chromospheric'``, ``'cool_metal'`` or ``''``. To select one category, use
        ``lines[lines["category"] == "cool_metal"]``.

    Notes
    -----
    Strengths are optically thin estimates from fixed reference atmospheres; see
    :doc:`/line_database` for what they assume.
    """
    ranked = region is not None or abundance is not None
    if ranked and (region not in _REGIONS or abundance not in _ABUNDANCES):
        msg = f"To rank lines, pass both region, one of {_REGIONS}, and abundance, one of {_ABUNDANCES}."
        raise ValueError(msg)
    if minimum_strength is None:
        minimum_strength = _MINIMUM_STRENGTH
    elif not ranked:
        msg = "minimum_strength needs region and abundance."
        raise ValueError(msg)
    table = _load_lines()
    selected = np.ones(len(table), dtype=bool)
    if wavelength_range is not None:
        endpoints = u.Quantity(wavelength_range).to_value(u.angstrom, equivalencies=u.spectral())
        if endpoints.shape != (2,) or np.isnan(endpoints).any():
            msg = f"wavelength_range must be two wavelengths, such as [1400, 1405] * u.AA, not {wavelength_range}."
            raise ValueError(msg)
        # Allow for the rounding of endpoints converted from another spectral unit.
        low, high = np.sort(endpoints) * (1 + 4 * np.finfo(float).eps * np.array([-1, 1]))
        wavelength = table["wavelength"].to_value(u.angstrom)
        selected &= (wavelength >= low) & (wavelength <= high)
    if main_only:
        selected &= table["main"]

    if not ranked:
        return table[selected].copy()
    strength = table[f"intensity_{region}_{abundance}"]
    if minimum_strength > 0:
        # The models do not apply to cool ions (they make Mg II k 1e5 times stronger than the strongest NUV coronal
        # line), so keep only the documented lines of these ions
        hot = (table["ion_stage"] >= 3) & np.isfinite(strength) & (strength >= minimum_strength)
        selected &= table["main"] | hot

    passband = np.array([_PASSBANDS.index(band) for band in table["passband"]])
    order = np.lexsort((table["wavelength"].value, -strength, passband))  # NaN sorts last
    return table[order[selected[order]]].copy()
