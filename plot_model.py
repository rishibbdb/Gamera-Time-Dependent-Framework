"""
Quick manual parameter-point plotting.

Edit the PARAMS dict below with whatever values you want to try (same
names as your config's fit_parameters), then run:

    python plot_model.py --config configs/j1813_pwn_leptonic.yaml

This builds the model, evaluates it at exactly those parameter values
(no MCMC), and plots it against the instrument data. Low/high bounds
and everything else (zones, known_properties, data files) still come
from the config — only the "value" used for evaluation is overridden
here, which is what get_sed()/fit_model() actually use.

Useful for eyeballing whether a parameter point is in the right
ballpark before committing to a full MCMC run.
"""
import argparse
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
 
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config_loader import load_config
from data_loader import load_data

# ---- Edit these to explore the model manually ----
# Any parameter not listed here falls back to the config's own default
# value (a note is printed at runtime showing which ones that applies to).
PARAMS = {
    "b_now": 4.6e-6,
    "P0": 23.7e-3,
    "theta": 0.2,
    "ecut": 2.5,
    "alpha": 1.82,
    "density": 1.0,
    "time_frac_xray": 0.01,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to source config YAML")
    p.add_argument("--gamera-lib", default=None, help="Override GAMERA lib path from config")
    p.add_argument("--out", default="plots/manual_param_sed.png", help="Output plot path")
    p.add_argument("--bins", type=int, default=200, help="SED resolution (passed to get_sed)")
    return p.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    gamera_lib = args.gamera_lib or config.get("gamera_lib_path")
    if gamera_lib:
        sys.path.append(gamera_lib)
    sys.path.append(os.getcwd())

    from models.factory import build_model
    model = build_model(config)

    unknown = [name for name in PARAMS if name not in model.fit_parameters]
    if unknown:
        raise ValueError(
            f"PARAMS has keys not in this config's fit_parameters: {unknown}. "
            f"Available: {model.param_names}"
        )

    # Override each parameter's "value" entry, keeping the config's own
    # low/high bounds (and therefore its scale) intact.
    for name, value in PARAMS.items():
        low, high, scale = model.fit_parameters[name][1:4]
        model.fit_parameters[name] = [value, low, high, scale]

    defaulted = [name for name in model.param_names if name not in PARAMS]
    if defaulted:
        print(f"Note: not in PARAMS, using config defaults for: {defaulted}")

    scaled_pars = model.initial_scaled_vector()
    print("Parameter values used:")
    for name in model.param_names:
        print(f"  {name} = {model.fit_parameters[name][0]}")

    data_dict = load_data(config)
    sed_results = model.get_sed(scaled_pars, bins=args.bins)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    for inst, table in data_dict.items():
        det = table[table["is_ul"] == False] if "is_ul" in table.colnames else table
        ax.errorbar(
            det["energy"], det["flux"],
            yerr=[det["flux_error_lo"], det["flux_error_hi"]],
            fmt="o", label=inst,
        )
    for zone_result in sed_results:
        sed = zone_result["sed"]
        ax.plot(sed[:, 0], sed[:, 1], linestyle="-", label=f"model: {zone_result['zone']}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Energy (erg)")
    ax.set_ylabel(r"E$^2$ dN/dE (erg cm$^{-2}$ s$^{-1}$)")
    ax.set_title(config["source_name"])
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()