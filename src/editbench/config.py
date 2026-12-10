import os
import re
from pathlib import Path

import yaml

_ENV = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)(?::-([^}]*))?\}")
_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\Z")


def expand(value):
    if not isinstance(value, str):
        return value

    def resolve(match):
        name, default = match.groups()
        if os.environ.get(name):
            return os.environ[name]
        if default is None:
            raise ValueError(f"Set {name} before using this configuration")
        return default

    return _ENV.sub(resolve, value)


def path_from(value, base):
    return str((Path(base) / Path(expand(value)).expanduser()).resolve())


def yaml_file(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a YAML mapping")
    return value, path.parent


def method_config(path):
    raw, base = yaml_file(path)
    method = raw["method"]
    name = raw.get("name", method)
    if not _NAME.fullmatch(name):
        raise ValueError(f"Invalid run name: {name}")
    config = dict(raw, name=name)
    config["seed"] = int(raw.get("seed", 0))
    config["params"] = raw.get("params", {})
    config["conditions"] = raw.get("conditions", [])
    allowed = {"blend_words", "mask", "instruction", "aspects"}
    if not set(config["conditions"]) <= allowed:
        raise ValueError(f"Unknown conditions in {path}")
    for key in ("upstream", "python"):
        if key in raw:
            value = expand(raw[key])
            if value:
                if key == "python":
                    config[key] = os.path.abspath(Path(base) / Path(value).expanduser())
                else:
                    config[key] = path_from(value, base)
            else:
                config.pop(key)
    if "backbone" in config:
        backbone = dict(config["backbone"])
        checkpoint = expand(backbone["checkpoint"])
        if checkpoint.startswith((".", "/", "~")):
            checkpoint = path_from(checkpoint, base)
        backbone["checkpoint"] = checkpoint
        config["backbone"] = backbone
    return config


def experiment_config(path):
    raw, base = yaml_file(path)
    dataset = dict(raw["dataset"])
    dataset["root"] = path_from(dataset["root"], base)
    methods = [method_config(path_from(item, base)) for item in raw["methods"]]
    names = [item["name"] for item in methods]
    if not names or len(names) != len(set(names)):
        raise ValueError("The experiment must name one or more distinct method runs")
    evaluation = raw.get("evaluation")
    if evaluation:
        evaluation = dict(evaluation)
        for key in ("upstream", "clip_checkpoint"):
            if evaluation.get(key):
                evaluation[key] = path_from(evaluation[key], base)
    return dataset, methods, path_from(raw["output"], base), evaluation
