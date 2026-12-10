from copy import deepcopy
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Parameter:
    key: str
    label: str
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None

    def bounds(self, default):
        return min(self.minimum, default), max(self.maximum, default)

    def parse(self, value, default):
        if self.minimum is None:
            if not isinstance(value, bool):
                raise ValueError(f"{self.label} must be on or off.")
            return value
        minimum, maximum = self.bounds(default)
        if not isinstance(value, (int, float)) or not isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f"{self.label} must be between {minimum:g} and {maximum:g}.")
        if self.step == 1:
            if int(value) != value:
                raise ValueError(f"{self.label} must be a whole number.")
            return int(value)
        return float(value)


PARAMETERS = {
    "chordedit": (
        Parameter("t_start", "Start time", 0.01, 1, 0.01),
        Parameter("t_end", "End time", 0, 0.99, 0.01),
        Parameter("t_delta", "Chord window", 0, 1, 0.01),
        Parameter("step_scale", "Edit scale", 0.1, 5, 0.1),
        Parameter("noise_samples", "Noise samples", 1, 16, 1),
        Parameter("n_steps", "Edit steps", 1, 16, 1),
        Parameter("cleanup", "Proximal refinement"),
    ),
    "flowedit": (
        Parameter("T_steps", "Schedule steps", 1, 100, 1),
        Parameter("n_max", "Active steps", 0, 100, 1),
        Parameter("n_min", "Final sampling steps", 0, 100, 1),
        Parameter("src_guidance_scale", "Source guidance", 1.01, 30, 0.01),
        Parameter("tar_guidance_scale", "Target guidance", 1.01, 30, 0.01),
        Parameter("n_avg", "Noise samples / step", 1, 16, 1),
    ),
    "infedit": (
        Parameter("num_inference_steps", "Inference steps", 1, 50, 1),
        Parameter("guidance_s", "Source guidance", 0, 15, 0.1),
        Parameter("guidance_t", "Target guidance", 1.1, 15, 0.1),
        Parameter("cross_replace_steps", "Cross-attention replace", 0, 1, 0.01),
        Parameter("self_replace_steps", "Self-attention replace", 0, 1, 0.01),
        Parameter("eta", "Noise scale", 0, 1, 0.01),
    ),
}


def parameter_values(config):
    params = config["params"]
    if config["method"] == "chordedit":
        return params["edit"]
    return params


def apply_parameters(config, overrides):
    if not overrides:
        return config
    config = deepcopy(config)
    method = config["method"]
    values = parameter_values(config)
    for parameter in PARAMETERS.get(method, ()):
        if parameter.key in overrides:
            values[parameter.key] = parameter.parse(
                overrides[parameter.key], values[parameter.key]
            )
    if method == "chordedit":
        if values["t_start"] <= values["t_end"]:
            raise ValueError("Start time must be greater than end time.")
        if values["t_delta"] >= values["t_start"]:
            raise ValueError("Chord window must be smaller than start time.")
    if method == "flowedit" and not 0 <= values["n_min"] <= values["n_max"] <= values["T_steps"]:
        raise ValueError("Use final sampling steps ≤ active steps ≤ schedule steps.")
    return config
