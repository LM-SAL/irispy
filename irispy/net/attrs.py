"""
Search attributes for `irispy.net.IRISClient`, available as ``a.iris`` once `irispy.net`
is imported.

They narrow a search with ``a.Instrument("IRIS")`` or ``a.Provider("LMSAL")``.
"""

import astropy.units as u

from sunpy.net.attr import Range, SimpleAttr

__all__ = ["Description", "NearRealTime", "ObsID", "Product", "Target", "XCen", "YCen"]


class ObsID(SimpleAttr):
    """
    The OBS ID of the observations, such as ``3683602040``.

    Parameters
    ----------
    value : `int` or `str`
    """

    def __init__(self, value):
        super().__init__(int(value))


class Description(SimpleAttr):
    """
    Text in the title, goal or science objectives of the observations, ignoring case.

    For example ``"Hinode"`` finds the observations made with Hinode and ``"sit-and-stare"`` the
    sit-and-stare observations.

    Parameters
    ----------
    value : `str`
    """


class Target(SimpleAttr):
    """
    The target of the observations as the archive labels it.

    For example ``"AR"`` (active region), ``"QS"`` (quiet Sun), ``"CH"`` (coronal hole) or
    ``"FI"`` (filament). The ``Target`` column of a search shows the labels.

    Parameters
    ----------
    value : `str`
    """

    def __init__(self, value):
        # The target is case-sensitive in the HCR, where "ar" finds nothing.
        super().__init__(value.upper())


class NearRealTime(SimpleAttr):
    """
    Whether to also find the near-real-time files of observations that have no final
    files yet.

    For the first few days, the archive lists only the near-real-time files of an observation.
    After that, it lists the final files. The ``NRT`` column of a search marks the near-real-time
    files. They are downloaded to a separate folder, named after the observation with ``_nrt`` added.

    Parameters
    ----------
    value : `bool`
    """


class XCen(Range):
    """
    The solar x of the observations' pointing, from ``xmin`` to ``xmax``.

    Parameters
    ----------
    xmin, xmax : `~astropy.units.Quantity`
        Angles from disk center, positive to the west.
    """

    @u.quantity_input
    def __init__(self, xmin: u.arcsec, xmax: u.arcsec):
        super().__init__(xmin, xmax)

    def collides(self, other):
        return isinstance(other, self.__class__)


class YCen(Range):
    """
    The solar y of the observations' pointing, from ``ymin`` to ``ymax``.

    Parameters
    ----------
    ymin, ymax : `~astropy.units.Quantity`
        Angles from disk center, positive to the north.
    """

    @u.quantity_input
    def __init__(self, ymin: u.arcsec, ymax: u.arcsec):
        super().__init__(ymin, ymax)

    def collides(self, other):
        return isinstance(other, self.__class__)


_PRODUCTS = {
    "raster": "The raster tarball of the observation.",
    "sji": "The slit-jaw files of the observation.",
    "deconvolved": "The deconvolved slit-jaw files of the observation.",
    "sdo": "The tarball of AIA cubes co-aligned with the observation.",
    "sot": "The Hinode/SOT tarballs of the observation, SOTFG images and SOTSP maps.",
}


class Product(SimpleAttr):
    """
    The files to find instead of the raster tarball and slit-jaw files.

    One of ``"raster"``, ``"sji"``, ``"deconvolved"`` (deconvolved slit-jaw files), ``"sdo"``
    (co-aligned AIA cubes) or ``"sot"`` (Hinode/SOT tarballs).
    In ``Fido.search``, combine products with ``|``, as in ``Product("raster") | Product("sdo")``.
    If a folder has both the slit-jaw and the deconvolved files, `irispy.io.read_observation` returns
    two cubes for each passband.

    Parameters
    ----------
    value : `str`
    """

    def __init__(self, value):
        value = value.lower()
        if value not in _PRODUCTS:
            msg = f"Unknown IRIS product {value!r}. Choose one of {list(_PRODUCTS)}."
            raise ValueError(msg)
        super().__init__(value)
