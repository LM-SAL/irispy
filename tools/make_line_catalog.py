"""
Regenerate irispy/data/iris_lines.ecsv.gz from current NIST and CHIANTI data.

Requires fiasco 0.8.2 or later and a full CHIANTI database in fiasco's configured
location (https://fiasco.readthedocs.io/en/latest/quick_start.html).
Model assumptions are documented in docs/line_catalog.rst.

python tools/make_line_catalog.py

A run uses every core for an hour or two and overwrites the catalog. NIST responses are not saved, so a later run can
give different lines. The meta of the table records the versions and the NIST queries.
"""

import io
import re
import csv
import sys
import gzip
import hashlib
from html import unescape
from pathlib import Path
from datetime import UTC, datetime
from fractions import Fraction
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from plasmapy.utils import roman

import astropy
import astropy.units as u
from astropy.table import QTable

from irispy.constants import PASSBAND_LIMITS

OUTPUT = Path(__file__).resolve().parents[1] / "irispy" / "data" / "iris_lines.ecsv.gz"
NIST_URL = "https://physics.nist.gov/cgi-bin/ASD/lines1.pl"
NIST_VERSION_URL = "https://physics.nist.gov/PhysRefData/ASD/Html/verhist.shtml"
USER_AGENT = {"User-Agent": "Mozilla/5.0 (irispy line catalog generator)"}
# Vacuum limits in Å from De Pontieu et al. (2014), Table 2. They do not include the FUV2 readout below 1389 Å.
PASSBANDS = {band: limits.to_value(u.angstrom).tolist() for band, limits in PASSBAND_LIMITS.items()}
# Uncertainty in Å to assume for an observed wavelength that NIST gives without one. About 98% of the uncertainties that
# NIST does give are smaller, so a Ritz wavelength is used unless it is clearly less certain.
UNKNOWN_OBSERVED_UNCERTAINTY = 0.1
# Reference models: the CHIANTI DEM file and the electron pressure n_e T in K cm^-3. The flare DEM is run at the
# 3e15 of the other models and at 1e16.
MODELS = {
    "quiet_sun": ("quiet_sun", 3e15),
    "active_region": ("active_region", 3e15),
    "flare": ("flare", 3e15),
    "flare_1e16": ("flare", 1e16),
}
ABUNDANCES = {"coronal": "sun_coronal_2021_chianti", "photospheric": "sun_photospheric_2021_asplund"}
# Lines of neutral atoms and singly charged ions are ranked like the others, but get this caveat.
COOL_ION_CAVEAT = "optically thin estimate for a neutral or singly ionized ion"
# Ion, vacuum wavelength (Å), and docs/references.bib key.
PUBLISHED = [
    ("C II", 1334.5323, "depontieu2014"),
    ("C II", 1335.6628, "rathore2015"),
    ("C II", 1335.7079, "depontieu2014"),
    ("Fe XII", 1349.40, "depontieu2014"),
    ("Cl I", 1351.657, "itn38"),
    ("Fe XXI", 1354.08, "depontieu2014"),
    ("C I", 1354.284, "young2015"),
    ("Mn XVIII", 1355.014, "depontieu2021"),
    ("O I", 1355.5977, "depontieu2014"),
    ("C I", 1355.843, "lin2017"),
    ("Fe II", 1392.817, "wulser2018"),
    ("Ni II", 1393.330, "itn38"),
    ("Si IV", 1393.76, "depontieu2014"),
    ("O IV", 1399.776, "depontieu2014"),
    ("O IV", 1401.157, "depontieu2014"),
    ("Si IV", 1402.77, "depontieu2014"),
    ("O IV", 1404.806, "polito2016"),
    ("S IV", 1404.808, "polito2016"),
    ("S IV", 1406.009, "polito2016"),
    ("Mg II", 2791.599, "pereira2015"),
    ("Mg II", 2796.352, "depontieu2014"),
    ("Mg II", 2798.754, "pereira2015"),
    ("Mg II", 2798.823, "pereira2015"),
    ("Ni I", 2799.47, "wulser2018"),
    ("Mg II", 2803.530, "depontieu2014"),
]
# Equilibrium ion-fraction peak boundaries, log10 K: Tian (2017); De Pontieu et al. (2021).
CATEGORY_BOUNDARIES = [("flare", 7.0), ("coronal", 5.9), ("transition_region", 4.3)]
STRENGTH_COLUMNS = [f"strength_{model}_{abundance}" for model in MODELS for abundance in ABUNDANCES]
LEVELS = ("lower", "upper", "lower_energy", "upper_energy", "lower_j", "upper_j")
# Matching tolerance in cm^-1. The two catalogs differ by 2 cm^-1 for Fe XII.
ENERGY_TOLERANCE = 5.0
# Mg II: Leenaarts et al. (2013); C II: Rathore & Carlsson (2015);
# O I: Lin & Carlsson (2015); C I: Lin et al. (2017); Cl I: IRIS Technical Note 38.
CHROMOSPHERIC_IONS = {"Mg II", "C II", "O I", "C I", "Cl I"}
COOL_METALS = {"Li", "Be", "Na", "Mg", "Al", "Si", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"}
# Vacuum wavelengths in Å for all spectra, with levels, A-values, and references.
NIST_PARAMETERS = {
    "spectra": "",
    "unit": 0,
    "format": 2,
    "line_out": 0,
    "output": 0,
    "page_size": 50000,
    "show_obs_wl": 1,
    "show_calc_wl": 1,
    "unc_out": 1,
    "order_out": 0,
    "show_av": 3,
    "allowed_out": 1,
    "forbid_out": 1,
    "conf_out": "on",
    "term_out": "on",
    "J_out": "on",
    "enrg_out": "on",
    "intens_out": "on",
    "bibrefs": 1,
    "remove_js": "on",
}
# Every catalog column with its empty value, in output order. Each source replaces the values it has.
DEFAULTS = {
    "ion": "",
    "element": "",
    "ion_stage": 0,
    "wavelength": np.nan,
    "wavelength_source": "chianti",
    "wavelength_is_theoretical": False,
    "wavelength_uncertainty": np.nan,
    "observed_wavelength": np.nan,
    "observed_wavelength_uncertainty": np.nan,
    "ritz_wavelength": np.nan,
    "ritz_wavelength_uncertainty": np.nan,
    "transition_type": "",
    "lower": "",
    "upper": "",
    "lower_energy": np.nan,
    "upper_energy": np.nan,
    "lower_j": np.nan,
    "upper_j": np.nan,
    "nist_intensity": "",
    "nist_transition_probability": np.nan,
    "nist_line_reference": "",
    "log_t_max": np.nan,
    "passband": "",
    "category": "",
    "reference": "",
    "strength_caveat": "",
    **dict.fromkeys(STRENGTH_COLUMNS, np.nan),
}


def _text(value):
    # Strip NIST's Excel string wrappers without evaluating them.
    value = value.strip()
    return value[2:-1] if value.startswith('="') and value.endswith('"') else value


def _number(value):
    value = _text(value).strip("[]?*+ ")
    return float(value) if value else np.nan


def _level_number(value):
    # Reject ambiguous or qualified level values: "1/2,3/2", "[123]", "123+x".
    try:
        return float(Fraction(_text(value)))
    except (ValueError, ZeroDivisionError):
        return np.nan


def _passband(wavelength):
    for band, (low, high) in PASSBANDS.items():
        if low <= wavelength <= high:
            return band
    return None


def _nist_version():
    request = Request(NIST_VERSION_URL, headers=USER_AGENT)
    with urlopen(request, timeout=120) as response:  # noqa: S310
        content = unescape(response.read().decode("utf-8"))
    match = re.search(r"\(version\s+([0-9]+(?:\.[0-9]+)*)\)", content, flags=re.IGNORECASE)
    if match is None:
        msg = "Could not read the current NIST ASD version from its citation."
        raise ValueError(msg)
    return match.group(1)


def download_nist():
    """
    Return the NIST lines of all passbands and a record of the query for each passband.
    """
    rows, queries = [], {}
    for band, (low, high) in PASSBANDS.items():
        parameters = dict(NIST_PARAMETERS, low_w=low, upp_w=high)
        url = f"{NIST_URL}?{urlencode(parameters)}"
        request = Request(url, headers=USER_AGENT)  # noqa: S310
        with urlopen(request, timeout=120) as response:  # noqa: S310
            content = response.read().decode("utf-8-sig")
        queries[band] = {"url": url, "parameters": parameters, "query_date": datetime.now(UTC).isoformat()}
        for record in csv.DictReader(io.StringIO(content)):
            observed = _number(record["obs_wl_vac(A)"])
            ritz = _number(record["ritz_wl_vac(A)"])
            observed_uncertainty = _number(record["unc_obs_wl"])
            ritz_uncertainty = _number(record["unc_ritz_wl"])
            # Prefer the smaller uncertainty, and the observed wavelength if NIST gives no Ritz uncertainty.
            prefer_ritz = np.isfinite(ritz) and (
                not np.isfinite(observed)
                or ritz_uncertainty < np.nan_to_num(observed_uncertainty, nan=UNKNOWN_OBSERVED_UNCERTAINTY)
            )
            source = "ritz" if prefer_ritz else "observed"
            wavelength = observed if source == "observed" else ritz
            if not low <= wavelength <= high:
                continue
            element = _text(record["element"])
            stage = int(record["sp_num"])
            rows.append(
                DEFAULTS
                | {
                    "ion": f"{element} {roman.to_roman(stage)}",
                    "element": element,
                    "ion_stage": stage,
                    "wavelength": wavelength,
                    "wavelength_source": source,
                    "wavelength_uncertainty": observed_uncertainty if source == "observed" else ritz_uncertainty,
                    "observed_wavelength": observed,
                    "observed_wavelength_uncertainty": observed_uncertainty,
                    "ritz_wavelength": ritz,
                    "ritz_wavelength_uncertainty": ritz_uncertainty,
                    "transition_type": _text(record["Type"]),
                    "lower": " ".join(_text(record[key]) for key in ("conf_i", "term_i", "J_i")).strip(),
                    "upper": " ".join(_text(record[key]) for key in ("conf_k", "term_k", "J_k")).strip(),
                    "lower_energy": _level_number(record["Ei(cm-1)"]),
                    "upper_energy": _level_number(record["Ek(cm-1)"]),
                    "lower_j": _level_number(record["J_i"]),
                    "upper_j": _level_number(record["J_k"]),
                    "nist_intensity": _text(record["intens"]),
                    "nist_transition_probability": _number(record["Aki(s^-1)"]),
                    "nist_line_reference": _text(record["line_ref"]),
                    "passband": band,
                }
            )
    return rows, queries


def _predict_ion(name):
    """
    Predict reference optically thin intensities for one ion's IRIS-band transitions.

    Returns the predicted rows, the ``(ion, log formation temperature)`` pair or `None`,
    and the reason the ion is unranked or `None`. Transitions missing excitation data
    are retained without predictions.
    """
    import fiasco  # noqa: PLC0415
    from fiasco.util.exceptions import MissingDatasetException  # noqa: PLC0415

    formation_grid = 10 ** np.arange(3.0, 8.55, 0.01) * u.K
    ion = fiasco.Ion(name, formation_grid, ionization_fraction="chianti")
    try:
        formation = (ion.ion_name_roman, float(np.log10(ion.formation_temperature.to_value(u.K))))
        transitions = ion.transitions
        levels = ion.levels
    except MissingDatasetException as exc:
        return [], None, str(exc)
    bound = transitions.is_bound_bound
    wavelengths = transitions.wavelength[bound].to_value(u.angstrom)
    indices = np.flatnonzero([_passband(wavelength) is not None for wavelength in wavelengths])
    if not len(indices):
        return [], formation, None
    intensity = {column: np.full(len(indices), np.nan) for column in STRENGTH_COLUMNS}
    unranked = None
    print(f"Computing {name}: {len(indices)} transitions, {ion.n_levels} levels", flush=True)
    try:
        for region in dict.fromkeys(region for region, _ in MODELS.values()):
            model = fiasco.io.Parser(f"{region}.dem").parse()
            temperature = model["temperature_bin_center"]
            fraction = fiasco.Ion(name, temperature, ionization_fraction="chianti").ionization_fraction
            if not np.all(np.isfinite(fraction)):
                msg = f"Non-finite ionization fractions for {name}, {region}."
                raise ValueError(msg)
            keep = fraction > 0
            for abundance, dataset in ABUNDANCES.items():
                # Abundances also determine fiasco's proton/electron ratio.
                region_ion = fiasco.Ion(name, temperature[keep], abundance=dataset, ionization_fraction="chianti")
                for label, (dem_region, pressure) in MODELS.items():
                    if dem_region != region:
                        continue
                    column = f"strength_{label}_{abundance}"
                    if not keep.any():
                        intensity[column] = np.zeros(len(indices))
                        continue
                    density = pressure * u.K / u.cm**3 / temperature[keep]
                    contribution = region_ion.contribution_function(density, couple_density_to_temperature=True)
                    # I = sum(G * DEM * dT) / 4 pi; CHIANTI DEMs and fiasco's G both use n_e*n_H.
                    integrated = np.sum(contribution[:, 0, indices] * model["em"][keep, None], axis=0) / (
                        4 * np.pi * u.sr
                    )
                    values = integrated.to_value(u.erg / u.cm**2 / u.s / u.sr)
                    if not np.all(np.isfinite(values)) or np.any(values < 0):
                        msg = f"Invalid predicted intensities for {name}, {label}, {abundance}."
                        raise ValueError(msg)
                    intensity[column] = values
    except MissingDatasetException as exc:
        unranked = str(exc)
        intensity = {column: np.full(len(indices), np.nan) for column in STRENGTH_COLUMNS}
    caveat = COOL_ION_CAVEAT if ion.ionization_stage <= 2 and unranked is None else ""
    # CHIANTI level identifiers can be non-contiguous (for example S II).
    level_index = {int(level): index for index, level in enumerate(levels.level)}
    energy = levels.energy.to_value(u.cm**-1, equivalencies=u.spectral())
    j = levels.total_angular_momentum.value
    predictions = []
    for position, index in enumerate(indices):
        lower = level_index[int(transitions.lower_level[bound][index])]
        upper = level_index[int(transitions.upper_level[bound][index])]
        predictions.append(
            DEFAULTS
            | {
                "ion": ion.ion_name_roman,
                "element": ion.atomic_symbol,
                "ion_stage": ion.ionization_stage,
                "wavelength": float(wavelengths[index]),
                "wavelength_is_theoretical": not bool(transitions.is_observed[bound][index]),
                "passband": _passband(wavelengths[index]),
                "lower": str(levels.label[lower]),
                "upper": str(levels.label[upper]),
                "lower_energy": float(energy[lower]),
                "upper_energy": float(energy[upper]),
                "lower_j": float(j[lower]),
                "upper_j": float(j[upper]),
                "strength_caveat": caveat,
                **{column: float(values[position]) for column, values in intensity.items()},
            }
        )
    return predictions, formation, unranked


def predict_lines():
    """
    Predict reference optically thin intensities for the IRIS-band transitions of every
    CHIANTI ion, in parallel on every core.
    """
    import fiasco  # noqa: PLC0415

    names = fiasco.list_ions(sort=True)
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(_predict_ion, names))
    predictions, formation, unranked = [], {}, {}
    for name, (rows, formed, missing) in zip(names, results, strict=True):
        predictions.extend(rows)
        if formed is not None:
            formation[formed[0]] = formed[1]
        if missing is not None:
            unranked[name] = missing
    return predictions, formation, unranked


def _identity(row):
    # Wavelength identifies NIST lines lacking complete level data (such as Ca II 1341.89).
    if np.isfinite(row["lower_energy"]) and np.isfinite(row["upper_energy"]):
        return tuple(row[key] for key in LEVELS)
    return row["wavelength"]


def _same_transition(nist, model):
    if nist["ion"] != model["ion"] or nist["passband"] != model["passband"]:
        return False
    if np.isnan(nist["lower_energy"]) and np.isnan(nist["upper_energy"]):
        # Twice NIST's 0.01 Å precision for lines lacking levels, or 3 sigma.
        return abs(nist["wavelength"] - model["wavelength"]) <= np.fmax(0.02, 3 * nist["wavelength_uncertainty"])
    window = np.fmax(ENERGY_TOLERANCE, 3e8 * nist["wavelength_uncertainty"] / nist["wavelength"] ** 2)
    # NIST can leave one level energy unparsed (for example Si X 1344.09); compare the known one.
    return abs(1e8 / nist["wavelength"] - 1e8 / model["wavelength"]) <= window and all(
        nist[f"{level}_j"] == model[f"{level}_j"]
        and (
            np.isnan(nist[f"{level}_energy"])
            or abs(nist[f"{level}_energy"] - model[f"{level}_energy"]) <= ENERGY_TOLERANCE
        )
        for level in ("lower", "upper")
    )


def merge_lines(rows, predictions, formation):
    """
    Match NIST and CHIANTI transitions and keep all unmatched lines.

    Then normalize the strengths per passband and model, add published identifications
    and assign categories.
    """
    nist_rows = list(rows)
    matches, model_pairs = [], {}
    for predicted in predictions:
        candidates = [row for row in nist_rows if _same_transition(row, predicted)]
        # Accept one level pair; prefer the largest A-value among its radiative channels.
        matched = None
        if len({_identity(row) for row in candidates}) == 1:
            matched = max(
                candidates,
                key=lambda row: (
                    np.nan_to_num(row["nist_transition_probability"]),
                    row["wavelength_source"] == "observed",
                    -abs(row["wavelength"] - predicted["wavelength"]),
                ),
            )
            model_pairs.setdefault(id(matched), set()).add(_identity(predicted))
        matches.append(matched)
    for predicted, matched in zip(predictions, matches, strict=True):
        # Reject a NIST line matched to multiple CHIANTI level pairs.
        if matched is not None and len(model_pairs[id(matched)]) == 1:
            for column in STRENGTH_COLUMNS:
                matched[column] = np.nan_to_num(matched[column]) + predicted[column]
            matched["strength_caveat"] = predicted["strength_caveat"]
        else:
            rows.append(predicted)
    for band in PASSBANDS:
        band_rows = [row for row in rows if row["passband"] == band]
        for column in STRENGTH_COLUMNS:
            # Normalize to the strongest line of an ion that has lost two or more electrons. The optically thin
            # strengths of cooler ions are rough and can be larger by orders of magnitude.
            hot = [row[column] for row in band_rows if row["ion_stage"] >= 3 and np.isfinite(row[column])]
            maximum = max(hot, default=0) or max(
                (row[column] for row in band_rows if np.isfinite(row[column])), default=0
            )
            if maximum > 0:
                for row in band_rows:
                    row[column] /= maximum
    for ion, wavelength, reference in PUBLISHED:
        candidates = [row for row in rows if row["ion"] == ion and abs(row["wavelength"] - wavelength) <= 0.01]
        if not candidates:
            print(f"{ion} {wavelength} ({reference}) is in neither NIST nor CHIANTI; added from the reference.")
            element, stage = ion.split()
            candidates = [
                DEFAULTS
                | {
                    "ion": ion,
                    "element": element,
                    "ion_stage": roman.from_roman(stage),
                    "wavelength": wavelength,
                    "wavelength_source": "literature",
                    "passband": _passband(wavelength),
                }
            ]
            rows.append(candidates[0])
        # Prefer the nearest wavelength, then the largest A-value among channels.
        line = min(
            candidates,
            key=lambda row: (
                round(abs(row["wavelength"] - wavelength), 3),
                -np.nan_to_num(row["nist_transition_probability"]),
            ),
        )
        line["reference"] = reference
    for row in rows:
        # Remove floating-point drift at the 0.01-dex category boundaries.
        row["log_t_max"] = round(formation.get(row["ion"], np.nan), 2)
        if row["ion"] in CHROMOSPHERIC_IONS:
            row["category"] = "chromospheric"
            continue
        row["category"] = next((name for name, boundary in CATEGORY_BOUNDARIES if row["log_t_max"] >= boundary), "")
        if row["category"]:
            continue
        if row["ion_stage"] <= 2 and row["element"].lstrip("0123456789") in COOL_METALS:
            row["category"] = "cool_metal"
    return rows


def _source_file(subdirectory, filename):
    import fiasco  # noqa: PLC0415

    path = Path(fiasco.defaults["ascii_dbase_root"]) / subdirectory / filename
    return {
        "filename": filename,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "reference": fiasco.io.Parser(filename).parse().meta["footer"],
    }


def main():
    import fiasco  # noqa: PLC0415
    import h5py  # noqa: PLC0415

    with h5py.File(fiasco.defaults["hdf5_dbase_root"], "r") as database:
        hdf5_version = database["fe/fe_12/wgfa"].attrs["chianti_version"]
        builder_version = database.attrs.get("fiasco_version", "unknown")
    versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "astropy": astropy.__version__,
        "fiasco": fiasco.__version__,
        "chianti": (Path(fiasco.defaults["ascii_dbase_root"]) / "VERSION").read_text().strip(),
        "chianti_hdf5": str(hdf5_version),
        "chianti_hdf5_built_with_fiasco": str(builder_version),
        "nist_asd": _nist_version(),
    }
    for name, version in versions.items():
        print(f"{name}: {version}", flush=True)

    rows, queries = download_nist()
    predictions, formation, unranked = predict_lines()
    rows = merge_lines(rows, predictions, formation)
    rows.sort(key=lambda row: (row["wavelength"], row["ion"], row["lower"], row["upper"]))
    table = QTable(rows=rows)
    for name in table.colnames:
        if "wavelength" in name and name not in ("wavelength_source", "wavelength_is_theoretical"):
            table[name] = table[name] * u.angstrom
    table["nist_transition_probability"] = table["nist_transition_probability"] / u.s
    for name in ("lower_energy", "upper_energy"):
        table[name] = table[name] / u.cm
    table.meta = {
        "generation_date": datetime.now(UTC).isoformat(),
        "versions": versions,
        "nist_queries": queries,
        "abundance_files": {label: _source_file("abundance", f"{name}.abund") for label, name in ABUNDANCES.items()},
        "dem_files": {
            region: _source_file("dem", f"{region}.dem") for region in dict.fromkeys(r for r, _ in MODELS.values())
        },
        "models": {
            label: {"dem": region, "electron_pressure_K_cm-3": pressure} for label, (region, pressure) in MODELS.items()
        },
        "passband_limits_angstrom": PASSBANDS,
        "passband_reference": "De Pontieu et al. (2014) Table 2",
        "category_boundaries_log_t": dict(CATEGORY_BOUNDARIES),
        "cool_ion_caveat": COOL_ION_CAVEAT,
        "ionization_fraction_dataset": "chianti",
        "unranked_ions": unranked,
    }
    buffer = io.StringIO()
    table.write(buffer, format="ascii.ecsv")
    # Astropy emits trailing spaces on empty YAML comment lines.
    lines = buffer.getvalue().splitlines()
    text = "\n".join(line.rstrip() if line.startswith("#") else line for line in lines) + "\n"
    with gzip.GzipFile(OUTPUT, "wb", mtime=0) as compressed:
        compressed.write(text.encode())
    print(f"Wrote {len(table)} lines to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
