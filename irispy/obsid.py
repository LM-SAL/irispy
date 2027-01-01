import textwrap
from pathlib import Path

import numpy as np

from astropy import units as u
from astropy.io import ascii as ascii_io

__all__ = ["ObservingMode"]

# The key of each option. The options are found by the description of their first choice, which has OBS ID 0 in the
# OBS tables.
_OPTIONS = {
    "Large linelist": "line_list",
    "Default compression": "compression",
    "Lossy compression": "compression",
    "Non-simultaneous readout": "readout",
    "SJI cadence default": "sji_cadence",
    "SJI cadence 10s": "sji_cadence",
    "FUV binned same as NUV": "fuv_binning",
    "Spatial x 1, Spectral x 1": "binning",
    "Exposure 1s": "exposure_time",
    "C II   Si IV   Mg II h/k   Mg II w": "sji_passbands",
}


class ObservingMode(dict):
    """
    A class to convert the IRIS OBS ID to a human-readable format.

    Parameters
    ----------
    obsid : `int` or `str`
        The 10-digit IRIS OBS ID, for example from ``cube.meta.observing_mode_id`` or the ``OBSID``
        header keyword.

    Notes
    -----
    The keys and the types of their values:

    * ``"obsid"`` (`int`): the OBS ID.
    * ``"description"`` and ``"full_description"`` (`str`): the description, such as
      ``"Large dense 96-step raster"``, and the same with the field of view and cadence.
    * ``"raster_fov"`` and ``"sji_fov"`` (`str`): the fields of view in arcsec, such as ``"31.35x120"``.
    * ``"raster_step"`` (`~astropy.units.Quantity`): the raster step, one per sub-raster for
      sparse/dense/sparse rasters.
    * ``"exposure_time"`` (`~astropy.units.Quantity`): the exposure time.
    * ``"raster_cadence"`` (`~astropy.units.Quantity`): the nominal cadence in the OBS table, which assumes
      1 s per raster step. The real cadence is longer and can be found from the times of the cube.
    * ``"line_list"``, ``"compression"``, ``"sji_cadence"``, ``"fuv_binning"``, ``"binning"`` and
      ``"sji_passbands"`` (`str`): the options of the OBS table, such as ``"Flare linelist 1"``.
    * ``"readout"`` (`str`): ``"Non-simultaneous readout"`` or ``"Simultaneous readout"``, only in OBS
      table versions 34 and 36.

    OBS IDs from the OBS table versions 34, 36, 38 and 40 are supported.
    OBS IDs of 4200000000 and above are calibration and special sequences
    with no OBS table; the ``OBS_DESC`` and ``OBSTITLE`` header keywords
    describe them.

    Examples
    --------
    Quickly show OBS ID parameters:

    >>> from irispy import obsid
    >>> obsid.ObservingMode(3675508564)
    IRIS OBS ID 3675508564
    ----------------------
    Description:            Large dense 96-step raster 31.35x120 96s
    SJI passbands:                                  C II   Mg II w s
    SJI field of view:                                       120x120
    Exposure time:                                             8.0 s
    Binning:                               Spatial x 1, Spectral x 1
    FUV binning:                         FUV spectrally rebinned x 4
    SJI cadence:                                 SJI cadence default
    Compression:                                Lossless compression
    Line list:                                      Flare linelist 1

    The data can be accessed as in a dictionary:

    >>> data = obsid.ObservingMode(3675508564)
    >>> data["exposure_time"]
    <Quantity 8. s>
    >>> data["line_list"]
    'Flare linelist 1'
    >>> data["raster_fov"]
    '31.35x120'
    >>> data["raster_step"]
    <Quantity 0.33 arcsec>
    >>> data["raster_cadence"]
    <Quantity 96. s>

    Sparse/dense/sparse rasters have one raster step per sub-raster:

    >>> obsid.ObservingMode(4191006128)["raster_step"]
    <Quantity [1.  , 0.33, 1.  ] arcsec>
    """

    def __init__(self, obsid) -> None:
        super().__init__(self._read_obsid(int(obsid)))

    def __repr__(self) -> str:
        description = ("\n" + " " * 19).join(f"{line:>45}" for line in textwrap.wrap(self["full_description"], 45))
        return (
            "IRIS OBS ID {obsid}\n"
            "----------------------\n"
            "Description:       {description}\n"
            "SJI passbands:     {sji_passbands:>45}\n"
            "SJI field of view: {sji_fov:>45}\n"
            "Exposure time:     {exposure_time!s:>45}\n"
            "Binning:           {binning:>45}\n"
            "FUV binning:       {fuv_binning:>45}\n"
            "SJI cadence:       {sji_cadence:>45}\n"
            "Compression:       {compression:>45}\n"
            "Line list:         {line_list:>45}"
        ).format(**self | {"description": description})

    @staticmethod
    def _read_obsid(obsid):
        # iris_obsid2struct.pro: the table version is obsid // 2e8 * 2, so v40 Full readout OBS IDs start with 41
        version = obsid // 200_000_000 * 2
        if version not in (34, 36, 38, 40):
            msg = (
                f"OBS ID {obsid} has no OBS table. For calibration and special sequences, "
                "see the OBS_DESC and OBSTITLE keywords in the file header."
            )
            raise ValueError(msg)
        rasters, choices = (
            ascii_io.read(Path(__file__).parent / f"data/v{version}-{name}.csv", format="csv")
            for name in ("table10", "table2000")
        )
        data = {"obsid": obsid}
        rest = obsid - version * 100_000_000
        # The OBS ID is the sum of one choice per option and the raster, so subtract from the largest option down
        for option in np.split(choices, np.flatnonzero(choices["OBS ID"] == 0)[1:])[::-1]:
            choice = option[option["OBS ID"] <= rest][-1]
            rest -= choice["OBS ID"]
            data[_OPTIONS[option["Size + description"][0]]] = str(choice["Size + description"])
        if rest not in rasters["OBS-ID"]:
            msg = f"OBS ID {obsid} does not exist in version {version} of the OBS tables."
            raise ValueError(msg)
        # "Exposure 1s", or a multiple of it such as "Deep x 8"
        data["exposure_time"] = (
            float(data["exposure_time"].split(" x ")[-1].removeprefix("Exposure ").removesuffix("s")) * u.s
        )
        raster = rasters[rasters["OBS-ID"] == rest][0]
        # The v40 sparse/dense/sparse rasters give one step per sub-raster, "1  0.33  1".
        data["raster_step"] = np.squeeze(np.array(str(raster["Raster step"]).split(), dtype=float)) * u.arcsec
        # The v40 table writes "126 x120" where the others write "126x120".
        data["raster_fov"] = str(raster["Raster FOV"]).replace(" x", "x")
        data["raster_cadence"] = u.Quantity(raster["Spectral cadence"])
        data["sji_fov"] = str(raster["SJI FOV"]).replace(" x", "x")
        data["description"] = str(raster["Description"])
        data["full_description"] = f"{data['description']} {data['raster_fov']} {raster['Spectral cadence']}"
        return data
