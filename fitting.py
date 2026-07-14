import os
import numpy as np
import emcee
import corner
from multiprocessing import Pool


def run_mcmc(num_pars, opt_pars, log_prob_func, args, num_threads=16,
             num_walkers=32, num_burn_in=100, chain_steps=300):
    print("Start the MCMC part")
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    np.random.seed(42)
    pos = np.array(opt_pars) + 1e-3 * np.random.randn(num_walkers, num_pars)
    nwalkers, ndim = pos.shape

    with Pool(processes=num_threads) as pool:
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob_func, pool=pool, args=args)
        state = sampler.run_mcmc(pos, num_burn_in, progress=True)
        print("End burn-in phase")
        sampler.reset()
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
