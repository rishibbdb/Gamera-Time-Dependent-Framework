# Time-Dependent SED Modeling Pipeline based on GAMERA

Config-driven wrapper around GAMERA for time-dependent, multi-instrument
SED modeling. Currently implements the leptonic PWN case (generalizing
your singlezone/twozone/threezone scripts into one N-zone model, kept
physics-identical to the original `pwn_emission_twozone` implementation);
the hadronic SNR case is stubbed for later.

## Layout

```
configs/                  one YAML per source
  j1813_pwn_leptonic.yaml
data/                      per-instrument CSVs (energy, flux, flux_error_lo/hi, [is_ul])
models/
  pwn_base.py              pulsar spin-down physics (luminosity(t), bfield(t), ISRF loading,
                            normalized injection_spectrum_pwn)
  pwn_leptonic.py           generalized N-zone leptonic model (fit_model/get_sed/log_prob)
  snr_hadronic.py           placeholder — raises NotImplementedError
  factory.py                build_model(config) dispatches on config['model_type']
config_loader.py            loads + validates YAML, computes parameter scales
data_loader.py               loads instrument CSVs, converts energy to erg, splits into
                             per-zone x/y/yerr arrays
fitting.py                   run_mcmc / mcmc_results (emcee + corner), unchanged in substance
main.py                      CLI: config -> model -> data -> sanity plot -> MCMC -> SED plot
```

## Running

```
python main.py --config configs/j1813_pwn_leptonic.yaml
python main.py --config configs/j1813_pwn_leptonic.yaml --noFit   # just the sanity-check plot
```

Requires GAMERA's `gappa` on the path — set `gamera_lib_path` in the
config or pass `--gamera-lib /path/to/GAMERA/lib`. Also requires your
`rad_field_richard_tuffs` module to be importable (same directory as
`main.py`, or add it to `PYTHONPATH`).

## Config reference (beyond `known_properties`/`zones`/`fit_parameters`/`data`)

- `particle_bins` — electron/photon energy grid resolution (default 200).
- `verbose_gamera` — `true` prints per-zone diagnostic logs (window
  sizes, point counts, GAMERA solver progress); `false` calls
  `ToggleQuietMode()` to suppress GAMERA's own console output. Off by
  default; turn on when debugging runtime or resolution issues.
- `time_grid_bins_fit` / `time_grid_bins_plot` — number of points in the
  global spin-down time grid used during fitting vs. final-SED plotting.
  Matches approach 1's `t = np.logspace(...)` convention: same grid
  shape, just config-driven instead of hardcoded.
- `time_grid_log10_max_yr` — upper exponent of that grid
  (`np.logspace(0, time_grid_log10_max_yr, n_bins)`), default `5`
  (100,000 yr). Lower this toward your source's actual `true_age` scale
  to increase point density per decade without adding more bins — but
  make sure it stays comfortably above the largest `true_age` your prior
  can produce (check across the full `P0`/`P_dot` prior range, not just
  the initial guess), or the relic zone's full-history window gets
  silently truncated.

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
- Give each recent-history zone a **distinct** `time_frac_param` name.
  Reusing the same name across two zones isn't an error — it silently
  merges them into one shared fit parameter — so double-check this if
  copy-pasting a zone block.
3. Adjust `fit_parameters` bounds/initial values. **Keep the initial value
   strictly inside (low, high), not equal to either bound** — emcee's
`log_prior` is a strict inequality, so a value sitting exactly on a
   bound gives `-inf` at the starting point (this bit the original
`density: [1, 1, 100]` config — the initial value 1.0 equals the low
   bound; double-check this hasn't crept back in on new configs).
4. Confirm each instrument CSV's actual on-disk units before trusting
   `data_loader.py`. It currently **tags** flux/flux_error columns with
   `erg/(cm^2 s)` (correct if your converter script already wrote them
   that way) and **converts** the energy column to erg — but different
   instruments' converter scripts may write energy in different native
   units (e.g. the HAWC converter tags `energy` as TeV, while an X-ray
   instrument's converter may already write erg or keV). Verify per
   instrument rather than assuming one blanket unit for all files.

## Adding the hadronic SNR model

**Not Implemented**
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
- **Reverse-window resolution**: the recent-history zone's time grid is
  sliced out of the single global `np.logspace(...)` grid (matching the
  original scripts exactly), not built as a dedicated fine grid for that
  window. When a zone's `time_frac_param` fits toward small values
  (short window relative to `true_age`), the sliced grid can end up
  sparse or, in the reverse case, offset from `t=0` — which can surface
  as a `Particles::SetMembers: Time ... outside boundaries` warning from
  GAMERA (harmless in that it falls back to the previous timestep's
  value, but a sign of under-resolution, not a bug to ignore reflexively).
  This is a known tradeoff of keeping approach-1's physics unchanged; a
  dedicated local time grid per zone would fix it at the cost of no
  longer matching the original scripts exactly.
- SNR hadronic physics not implemented.

## Support

For issues, questions, or suggestions:
- Open an [GitHub Issue](https://github.com/rishibbdb/Gamera-Time-Dependent-Framework/issues)
- Contact: Rishi Babu (rbabu@mtu.edu, rbabu@icecube.wisc.edu)

## Version Tracking
- **alpha build(Current)**: Preliminary code repo re-written with Claude and tested with [HAWC J1809-193](https://iopscience.iop.org/article/10.3847/1538-4357/ad59a6)

- **beta build(TBD)**: Pre-release with plots

- **gamma build(TBD)**: Full Release