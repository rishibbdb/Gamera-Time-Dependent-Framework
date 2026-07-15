"""
Load and validate a source config (YAML) for the pwn_leptonic pipeline,
built on approach 1's physics.
"""
import yaml


# def define_parameter_scales(fit_parameters: dict) -> dict:
#     """
#     Append a numerical scale to each [value, low, high] entry so all
#     parameters live on an O(100) numeric range for emcee's step size.
#     Mutates and returns the same dict; each entry becomes
#     [value, low, high, scale].
#     """
#     for key, bounds in fit_parameters.items():
#         value, low, high = bounds[0], bounds[1], bounds[2]
#         span = high - low
#         scale = 100.0 / span if span != 0 else 1.0
#         fit_parameters[key] = [value, low, high, scale]
#     return fit_parameters
def define_parameter_scales(fit_parameters: dict) -> dict:
    """
    Append a numerical scale to each [value, low, high] entry so all
    parameters live on an O(100) numeric range for emcee's step size.
    Mutates and returns the same dict; each entry becomes
    [value, low, high, scale].
    """
    for key, bounds in fit_parameters.items():
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 3:
            raise ValueError(
                f"fit_parameters['{key}'] must be a 3-element [value, low, high] "
                f"list, got: {bounds!r} (type {type(bounds).__name__}, "
                f"len={len(bounds) if hasattr(bounds, '__len__') else 'n/a'}). "
                f"Check for a missing/extra bracket in the YAML for this entry."
            )
        value, low, high = bounds
        for label, v in (("value", value), ("low", low), ("high", high)):
            if not isinstance(v, (int, float)):
                raise ValueError(
                    f"fit_parameters['{key}'].{label} must be a number, got "
                    f"{v!r} (type {type(v).__name__}). Check the YAML for "
                    f"this entry -- a stray bracket, quote, or comma can make "
                    f"YAML parse this as a nested list or string instead of "
                    f"a plain number."
                )
        span = high - low
        scale = 100.0 / span if span != 0 else 1.0
        fit_parameters[key] = [value, low, high, scale]
    return fit_parameters

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    required_top = ["source_name", "model_type", "known_properties",
                     "fit_parameters", "data"]
    for key in required_top:
        if key not in cfg:
            raise ValueError(f"Config missing required key: '{key}'")

    if cfg["model_type"] == "pwn_leptonic":
        if "zones" not in cfg or len(cfg["zones"]) < 1:
            raise ValueError("pwn_leptonic config requires at least one zone")
        if cfg["zones"][-1].get("reverse", False):
            raise ValueError("Last zone must have reverse: false (relic/full-history zone)")
        if "time_frac" not in cfg["zones"][-1]:
            cfg["zones"][-1]["time_frac"] = 1.0

        # fail fast if a zone references a time_frac_param that isn't
        # actually a fit parameter -- not present in the original loader,
        # added here since the generalized N-zone model would otherwise
        # only surface this as a KeyError deep in _model_zone_sed
        for zone in cfg["zones"][:-1]:
            tf_param = zone.get("time_frac_param")
            if tf_param and tf_param not in cfg["fit_parameters"]:
                raise ValueError(
                    f"zone '{zone.get('name')}' references time_frac_param "
                    f"'{tf_param}' not found in fit_parameters"
                )

    define_parameter_scales(cfg["fit_parameters"])
    return cfg