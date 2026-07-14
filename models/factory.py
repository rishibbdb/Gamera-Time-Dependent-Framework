from models.pwn_leptonic import PWNLeptonicModel
from models.snr_hadronic import SNRHadronicModel

MODEL_REGISTRY = {
    "pwn_leptonic": PWNLeptonicModel,
    "snr_hadronic": SNRHadronicModel,
}


def build_model(config: dict):
    model_type = config["model_type"]
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_type '{model_type}'. Available: {list(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[model_type](config)
