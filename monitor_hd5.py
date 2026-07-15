"""
Live-monitor a running MCMC job by polling its HDFBackend checkpoint file.

Safe to run alongside the actual fitting job: opens the .h5 file
read_only=True and never writes to it. emcee's HDFBackend only holds the
file open briefly during each save_step() call (not continuously), so a
concurrent read from this script will occasionally collide with a write in
progress -- handled below with a short retry rather than crashing.

Usage:
    # one-shot status check
    python monitor_mcmc.py --checkpoint mcmc_results/HESS_J1813-178_checkpoint.h5

    # keep polling every 60s and refresh a trace plot on disk
    python monitor_mcmc.py --checkpoint mcmc_results/HESS_J1813-178_checkpoint.h5 \
        --config configs/j1813_pwn_leptonic.yaml \
        --watch --interval 60 --outdir plots/live/
"""
import argparse
import os
import time
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import emcee
from config_loader import load_config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Path to the .h5 checkpoint file")
    p.add_argument("--config", default=None, help="Source config YAML (for parameter names)")
    p.add_argument("--watch", action="store_true", help="Keep polling instead of a single check")
    p.add_argument("--interval", type=float, default=60.0, help="Seconds between polls in --watch mode")
    p.add_argument("--outdir", default="plots/live", help="Where to save the live trace plot")
    return p.parse_args()


def load_labels(config_path, ndim):
    if config_path is None:
        return [f"param_{i}" for i in range(ndim)]


    config = load_config(config_path)
    gamera_lib = config.get("gamera_lib_path")
    from models.factory import build_model
    if gamera_lib:
        import sys
        sys.path.append(gamera_lib)
    model = build_model(config)
    if len(model.param_names) != ndim:
        print(f"WARNING: config has {len(model.param_names)} params but checkpoint "
              f"has ndim={ndim} -- falling back to generic labels (wrong config for this file?)")
        return [f"param_{i}" for i in range(ndim)]
    return model.param_names


def open_backend_with_retry(path, retries=5, delay=0.5):
    """
    HDFBackend briefly opens the file in append mode during each save_step().
    A read attempt that lands in that window can raise (locked/unreadable);
    retry a few times with a short delay rather than treating it as fatal.
    """
    last_err = None
    for _ in range(retries):
        try:
            backend = emcee.backends.HDFBackend(path, read_only=True)
            _ = backend.iteration  # force an actual read to surface lock errors now
            return backend
        except (OSError, KeyError) as e:
            last_err = e
            time.sleep(delay)
    raise RuntimeError(f"Could not read '{path}' after {retries} attempts "
                        f"(likely mid-write, or the file is still being created): {last_err}")


def report_once(checkpoint, labels_cache, outdir):
    try:
        backend = open_backend_with_retry(checkpoint)
    except RuntimeError as e:
        print(f"[{time.strftime('%H:%M:%S')}] {e}")
        return labels_cache

    n_iter = backend.iteration
    if n_iter == 0:
        print(f"[{time.strftime('%H:%M:%S')}] Checkpoint exists but no steps stored yet.")
        return labels_cache

    nwalkers, ndim = backend.shape
    chain = backend.get_chain()          # (n_iter, nwalkers, ndim)
    log_prob = backend.get_log_prob()     # (n_iter, nwalkers)

    if labels_cache is None:
        labels_cache = load_labels(None, ndim)  # filled in properly by caller on first call

    accept_frac = np.mean(backend.accepted) / n_iter if hasattr(backend, "accepted") else None

    print(f"[{time.strftime('%H:%M:%S')}] iteration={n_iter}, walkers={nwalkers}, ndim={ndim}, "
          f"mean log_prob (last step)={np.mean(log_prob[-1]):.3e}")

    try:
        tau = backend.get_autocorr_time(quiet=True)
        print(f"  autocorr time estimate (steps): {np.round(tau, 1)} "
              f"-> chain is {n_iter / np.max(tau):.1f}x the slowest tau")
    except emcee.autocorr.AutocorrError:
        print("  autocorr time: not yet reliably estimable (chain still short)")

    # quick live trace snapshot -- overwritten each poll, not accumulated
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(ndim, figsize=(9, 2.0 * ndim), sharex=True)
    if ndim == 1:
        axes = [axes]
    for i in range(ndim):
        axes[i].plot(chain[:, :, i], alpha=0.3, lw=0.5, color="C0")
        axes[i].set_ylabel(labels_cache[i] if i < len(labels_cache) else f"param_{i}", fontsize=8)
        axes[i].tick_params(labelsize=7)
    axes[-1].set_xlabel("step")
    fig.suptitle(f"Live trace -- iteration {n_iter}", fontsize=10)
    fig.tight_layout()
    live_path = os.path.join(outdir, "live_trace.png")
    fig.savefig(live_path, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"  updated {live_path}")

    return labels_cache


def main():
    args = parse_args()
    config = load_config(args.config)
    gamera_lib = config.get("gamera_lib_path")
    if gamera_lib:
        sys.path.append(gamera_lib)
    sys.path.append(os.getcwd())
    
    # resolve labels once (needs the checkpoint to exist to know ndim, so
    # do a first read attempt before setting them up properly)
    labels_cache = None
    if args.config is not None:
        try:
            backend = open_backend_with_retry(args.checkpoint)
            _, ndim = backend.shape
            labels_cache = load_labels(args.config, ndim)
        except RuntimeError:
            pass  # file not ready yet -- report_once will retry and we'll pick up labels later

    if not args.watch:
        report_once(args.checkpoint, labels_cache, args.outdir)
        return

    print(f"Watching '{args.checkpoint}' every {args.interval}s (Ctrl+C to stop)...")
    try:
        while True:
            labels_cache = report_once(args.checkpoint, labels_cache, args.outdir)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()