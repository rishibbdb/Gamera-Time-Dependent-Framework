"""
Universal time-dependent SED modeling pipeline.

Usage:
    python main.py --config configs/j1813_pwn_leptonic.yaml [--gamera-lib PATH] [--skip-mcmc]

Steps:
    1. Load config (source properties, model type, zones, fit parameters, data mapping)
    2. Build the model via the factory (pwn_leptonic today; snr_hadronic stubbed)
    3. Load multi-instrument data and split it into per-zone x/y/yerr arrays
    4. Sanity-check the model at the initial parameter values
    5. Run MCMC
    6. Save the corner plot, best-fit SED, and multiwavelength overlay plot
"""
import argparse
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
 
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config_loader import load_config
from data_loader import load_data, zone_arrays
from fitting import run_mcmc, mcmc_results


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to source config YAML")
    p.add_argument("--gamera-lib", default=None, help="Override GAMERA lib path from config")
    p.add_argument("--noFit", action="store_true", help="Only run the sanity-check plot, skip MCMC")
    return p.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    gamera_lib = args.gamera_lib or config.get("gamera_lib_path")
    if gamera_lib:
        sys.path.append(gamera_lib)
    sys.path.append(os.getcwd())

    # import here, after GAMERA lib path is on sys.path
    from models.factory import build_model
    model = build_model(config)

    os.makedirs("plots", exist_ok=True)
    os.makedirs("mcmc_results", exist_ok=True)

    data_dict = load_data(config)
    zones = zone_arrays(config, data_dict)
    x_per_zone = [z["x"] for z in zones]
    y_per_zone = [z["y"] for z in zones]
    yerr_per_zone = [z["yerr_lo"] for z in zones]  # asymmetric errors not yet used in likelihood

    # ---- sanity check at initial values ----
    init_scaled = model.initial_scaled_vector()
    print(f"Initial scaled parameter vector: {init_scaled}")
    model_seds = model.fit_model(x_per_zone, init_scaled)
    for zone, model_sed, y in zip(zones, model_seds, y_per_zone):
        print(f"[{zone['name']}] model flux range: {model_sed.min():.3e} to {model_sed.max():.3e}")
        print(f"[{zone['name']}] data flux range:  {y.min():.3e} to {y.max():.3e}")

    fig, axes = plt.subplots(1, len(zones), figsize=(6 * len(zones), 5), squeeze=False)
    for ax, zone, model_sed in zip(axes[0], zones, model_seds):
        ax.plot(zone["x"], model_sed, "b.", label="model")
        ax.errorbar(zone["x"], zone["y"], yerr=[zone["yerr_lo"], zone["yerr_hi"]], fmt="ro", label="data")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(zone["name"])
        ax.set_xlabel("Energy (erg)")
        ax.set_ylabel("flux (erg/cm2/s)")
        ax.legend()
    fig.tight_layout()
    fig.savefig("plots/model_vs_data_check.png", bbox_inches="tight")
    print("Saved plots/model_vs_data_check.png")

    if args.noFit:
        return

    # ---- MCMC ----
    mcmc_cfg = config.get("mcmc", {})
    result = run_mcmc(
        len(model.param_names), init_scaled, model.log_prob,
        args=(x_per_zone, y_per_zone, yerr_per_zone),
        num_threads=mcmc_cfg.get("num_threads", 16),
        num_walkers=mcmc_cfg.get("num_walkers", 32),
        num_burn_in=mcmc_cfg.get("num_burn_in", 100),
        chain_steps=mcmc_cfg.get("chain_steps", 300),
        checkpoint_file=f"mcmc_results/{config['source_name']}_checkpoint.h5",
    )
    out_path = f"mcmc_results/{config['source_name']}_mcmc_result.npy"
    np.save(out_path, result)
    print(f"Saved {out_path}")

    labels = model.param_names  # swap in prettier labels via config if desired
    best_fit, err_hi, err_lo = mcmc_results(labels, model.param_names, model.fit_parameters, result)
    plt.savefig("plots/cornerplot.png", bbox_inches="tight")

    # ---- final SED plot ----
    best_fit_scaled = [v for v in best_fit]  # mcmc_results already returns scaled units
    sed_results = model.get_sed(best_fit_scaled)

    fig, ax = plt.subplots(figsize=(10, 7))
    for inst, table in data_dict.items():
        det = table[table["is_ul"] == False]
        ax.errorbar(det["energy"], det["flux"],
                    yerr=[det["flux_error_lo"], det["flux_error_hi"]],
                    fmt="o", label=inst)
    for zone_result in sed_results:
        sed = zone_result["sed"]
        ax.plot(sed[:, 0], sed[:, 1], linestyle="-", label=f"model: {zone_result['zone']}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Energy (erg)")
    ax.set_ylabel(r"E$^2$ dN/dE (erg cm$^{-2}$ s$^{-1}$)")
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"plots/{config['source_name']}_sed.png", bbox_inches="tight")
    print(f"Saved plots/{config['source_name']}_sed.png")


if __name__ == "__main__":
    main()
