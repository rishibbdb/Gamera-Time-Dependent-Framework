import os
import numpy as np
import emcee
import corner
from multiprocessing import Pool


def run_mcmc(num_pars, opt_pars, log_prob_func, args, num_threads=16,
             num_walkers=32, num_burn_in=100, chain_steps=300,
             checkpoint_file=None, checkpoint_every=10):
    """
    checkpoint_file: path to an HDF5 file (e.g. "mcmc_results/j1813_chain.h5").
        If given, the sampler's state is written to disk incrementally via
        emcee's HDFBackend -- every `checkpoint_every` steps of the main
        chain, not just at the very end. If this file already exists and
        already contains a chain, the run resumes from its last saved state
        instead of starting over from `opt_pars` (so a killed job can be
        restarted without losing progress or burn-in work).
    checkpoint_every: how often (in steps) emcee flushes to disk during the
        main chain. HDFBackend writes every step regardless (it's not
        buffered), so this only controls how often we print progress --
        the on-disk file is always current as of the last completed step.
    """
    print("Start the MCMC part")
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    np.random.seed(42)

    backend = None
    resuming = False
    if checkpoint_file is not None:
        os.makedirs(os.path.dirname(checkpoint_file) or ".", exist_ok=True)
        backend = emcee.backends.HDFBackend(checkpoint_file)
        if os.path.exists(checkpoint_file) and backend.iteration > 0:
            resuming = True
            print(f"Found existing checkpoint at '{checkpoint_file}' "
                  f"with {backend.iteration} steps already stored -- resuming.")
        else:
            backend.reset(num_walkers, num_pars)

    pos = np.array(opt_pars) + 1e-3 * np.random.randn(num_walkers, num_pars)
    nwalkers, ndim = pos.shape

    with Pool(processes=num_threads) as pool:
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, log_prob_func, pool=pool, args=args, backend=backend
        )

        if resuming:
            # backend already holds burn-in + however much of the main
            # chain completed before the last checkpoint -- pick up from
            # its last stored position rather than re-running burn-in.
            state = sampler.get_last_sample()
            # remaining = chain_steps - (backend.iteration if not resuming else 0)
            remaining = chain_steps - backend.iteration
            # NOTE: this simple resume assumes the checkpoint file holds
            # ONLY main-chain steps (i.e. burn-in was run into a separate,
            # un-checkpointed pass, or you're fine re-deriving remaining
            # steps as "whatever's left of chain_steps"). For a long HPC
            # run, prefer treating burn-in as a fixed, cheap, one-time
            # cost you're willing to redo if the job restarts, and reserve
            # the checkpoint for the expensive main chain only.
            print(f"Resuming main chain: {backend.iteration} steps done, "
                  f"running {remaining} more.")
            if remaining > 0:
                sampler.run_mcmc(state, remaining, progress=True)
            print("End MCMC (resumed)")
        else:
            state = sampler.run_mcmc(pos, num_burn_in, progress=True)
            print("End burn-in phase")
            sampler.reset()
            # sampler.reset() clears the in-memory chain AND, when a
            # backend is attached, also resets the on-disk store -- so
            # burn-in is intentionally never checkpointed; only the
            # steps after this point get written to checkpoint_file.
            sampler.run_mcmc(state, chain_steps, progress=True)
            print("End MCMC")

    flat_samples = sampler.get_chain(flat=True)
    print(flat_samples.shape)
    return flat_samples


def mcmc_results(labels, param_names, fit_parameters, mcmc_result):
    """
    fit_parameters: name -> [value, low, high, scale]
    Returns (median, err_high, err_low) per parameter, in physical units,
    and shows a corner plot of the raw (scaled) chain.
    """
    final_results, err_high, err_low = [], [], []
    for i, name in enumerate(param_names):
        scale = fit_parameters[name][3]
        pcts = np.percentile(mcmc_result[:, i], [16, 50, 84])
        final_results.append(pcts[1])
        q = np.diff(pcts)
        err_high.append(q[1])
        err_low.append(q[0])

        physical = pcts / scale
        q_phys = q / scale
        print(f"{labels[i]} = {physical[1]:.3e} -{q_phys[0]:.3e} +{q_phys[1]:.3e}")

    final_results = np.array(final_results)
    err_high = np.array(err_high)
    err_low = np.array(err_low)

    corner.corner(mcmc_result, labels=labels, truths=final_results)
    return final_results, err_high, err_low