"""
Config-driven multi-instrument SED data loader.
Replaces the hardcoded per-instrument Table.read() block in data.py.
"""
import os
import numpy as np
from astropy.table import Table
import astropy.units as u


def load_data(config: dict) -> dict:
    """
    Returns {instrument_name: astropy.Table} for every instrument listed
    in config['data']['files'], with energy/flux columns tagged in
    erg / (erg cm^-2 s^-1).
    """
    data_dir = config["data"]["directory"]
    files = config["data"]["files"]
    data_dict = {}

    for obs, filename in files.items():
        path = os.path.join(data_dir, filename)
        table = Table.read(path, format="csv")

        # energy: convert to erg regardless of what's in the CSV, rather
        # than relabeling — the converter script that wrote these CSVs
        # tags energy as TeV, not erg.
        if table["energy"].unit is not None:
            table["energy"] = table["energy"].quantity.to(u.erg)
        else:
            # unit metadata didn't round-trip through plain CSV -- assume TeV
            # (matches the known converter script) and convert explicitly.
            table["energy"] = (np.asarray(table["energy"]) * u.TeV).to(u.erg)

        # flux and errors are already erg/(cm^2 s) per the converter --
        # tagging, not converting, is correct here.
        table["flux"].unit = 1 * (u.erg) / (u.cm ** 2 * u.s)
        table["flux_error_lo"].unit = 1 * (u.erg) / (u.cm ** 2 * u.s)
        table["flux_error_hi"].unit = 1 * (u.erg) / (u.cm ** 2 * u.s)

        if "is_ul" not in table.colnames:
            table["is_ul"] = False
        data_dict[obs] = table

    return data_dict

def zone_arrays(config: dict, data_dict: dict):
    """
    Build (x, y, yerr_lo, yerr_hi) arrays per zone, concatenating the
    instruments assigned to that zone in the config, excluding upper limits.
    Returns a list aligned with config['zones'].
    """
    zones_out = []
    for zone in config["zones"]:
        instruments = zone["observations"]
        e_list, f_list, elo_list, ehi_list = [], [], [], []
        for inst in instruments:
            t = data_dict[inst]
            det = t[t["is_ul"] == False]
            e_list.append(np.asarray(det["energy"]))
            f_list.append(np.asarray(det["flux"]))
            elo_list.append(np.asarray(det["flux_error_lo"]))
            ehi_list.append(np.asarray(det["flux_error_hi"]))
        x = np.concatenate(e_list)
        y = np.concatenate(f_list)
        yerr_lo = np.concatenate(elo_list)
        yerr_hi = np.concatenate(ehi_list)
        zones_out.append({
            "name": zone["name"],
            "x": x, "y": y, "yerr_lo": yerr_lo, "yerr_hi": yerr_hi,
        })
    return zones_out
