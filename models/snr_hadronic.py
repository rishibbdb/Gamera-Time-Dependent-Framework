"""
Placeholder hadronic SNR model.

Not yet implemented — stubbed so model_factory can dispatch to it and
the CLI/config machinery is already in place once the physics is added.
Should expose the same interface as PWNLeptonicModel:
  fit_model(e_photon_per_zone, scaled_pars) -> list of SED flux arrays
  get_sed(scaled_pars) -> list of per-zone dicts with 'sed'
  log_prior / log_likelihood / log_prob
  param_names, initial_scaled_vector(), bounds_scaled()
"""


class SNRHadronicModel:
    def __init__(self, config: dict):
        self.config = config
        raise NotImplementedError(
            "snr_hadronic model is a placeholder — physics not yet implemented."
        )
