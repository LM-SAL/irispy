"""
Analysis and calibration helpers.
"""

from importlib import import_module

# Import the submodules on first use, so that ``import irispy`` stays fast
_SUBMODULES = (
    "bursts",
    "calibration",
    "constants",
    "cosmic_rays",
    "density",
    "dust",
    "fitting",
    "lines",
    "mg_features",
    "moments",
    "red_blue",
    "region",
    "response",
    "rgb",
    "wavelength_drift",
    "wobble",
)
__all__ = list(_SUBMODULES)


# See PEP 562 (https://peps.python.org/pep-0562/) for module-level __getattr__() and __dir__()
def __getattr__(name):
    if name in _SUBMODULES:
        return import_module(f"{__name__}.{name}")
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__():
    return sorted(__all__)
