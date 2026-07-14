# Universal Time-Dependent SED Modeling Pipeline

Config-driven wrapper around GAMERA for time-dependent, multi-instrument
SED modeling. Currently implements the leptonic PWN case (generalizing
your singlezone/twozone/threezone scripts into one N-zone model); the
hadronic SNR case is stubbed for later.

## Layout

```
configs/                  one YAML per source
  j1813_pwn_leptonic.yaml
data/                      per-instrument CSVs (energy, flux, flux_error_lo/hi, [is_ul])
models/
  pwn_base.py              pulsar spin-down physics (luminosity(t), bfield(t), ISRF loading)
  pwn_leptonic.py           generalized N-zone leptonic model (fit_model/get_sed/log_prob)
  snr_hadronic.py           placeholder — raises NotImplementedError
  factory.py                build_model(config) dispatches on config['model_type']
config_loader.py            loads + validates YAML, computes parameter scales
data_loader.py               loads instrument CSVs, splits into per-zone x/y/yerr arrays
fitting.py                   run_mcmc / mcmc_results (emcee + corner), unchanged in substance
main.py                      CLI: config -> model -> data -> sanity plot -> MCMC -> SED plot
```

## Running

```
python main.py --config configs/j1813_pwn_leptonic.yaml
python main.py --config configs/j1813_pwn_leptonic.yaml --skip-mcmc   # just the sanity-check plot
```

Requires GAMERA's `gappa` on the path — set `gamera_lib_path` in the
config or pass `--gamera-lib /path/to/GAMERA/lib`. Also requires your
`rad_field_richard_tuffs` module to be importable (same directory as
`main.py`, or add it to `PYTHONPATH`).

## Adding a new source

1. Copy `configs/j1813_pwn_leptonic.yaml`, edit `known_properties` and
   `data.files` to point at that source's CSVs.
2. Define `zones`: each is a time window of the spin-down history mapped
   to a set of instruments. All zones but the last are "recent history"
   (`reverse: true`) with a `time_frac_param` naming a free parameter in
   `fit_parameters` for how much of the true age that window spans. The
   last zone is always the full-history/relic emission
   (`reverse: false`, `time_frac: 1.0`).
   - 1 zone (old singlezone) → just the relic zone
   - 2 zones (old twozone) → one recent-history zone + relic
   - 3 zones (old threezone) → two recent-history zones + relic
   - N zones → N-1 recent-history zones + relic, no code changes needed
3. Adjust `fit_parameters` bounds/initial values. **Keep the initial value
   strictly inside (low, high), not equal to either bound** — emcee's
   `log_prior` is a strict inequality, so a value sitting exactly on a
   bound gives `-inf` at the starting point (this bit the original
   `density: [1, 1, 100]` config — the initial value 1.0 equals the low
   bound).

## Adding the hadronic SNR model

Implement `SNRHadronicModel` in `models/snr_hadronic.py` matching the
interface documented in its docstring (`fit_model`, `get_sed`,
`log_prior`/`log_likelihood`/`log_prob`, `param_names`,
`initial_scaled_vector()`, `bounds_scaled()`). Once implemented, set
`model_type: snr_hadronic` in a config and everything else (data loading,
MCMC driver, plotting) works unchanged.

## Known gaps / TODO
- Likelihood currently uses `flux_error_lo` only (asymmetric errors not
  yet combined) — carried over from the original scripts.
- `ecut`/`alpha` are currently shared across all zones; if a source needs
  a distinct spectral index per zone, promote them to per-zone fit
  parameters the same way `time_frac` is handled.
- SNR hadronic physics not implemented.
