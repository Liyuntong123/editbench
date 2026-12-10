from dataclasses import dataclass, field
from importlib import import_module
from typing import Protocol

from PIL import Image


@dataclass
class EditInput:
    image: Image.Image
    source_prompt: str
    target_prompt: str
    seed: int = 0
    conditions: dict = field(default_factory=dict)


@dataclass
class EditResult:
    image: Image.Image
    steps: int | None = None
    nfe: int | None = None
    details: dict = field(default_factory=dict)


class SkipEdit(Exception):
    """The method cannot process this sample under its configured input policy."""


class Method(Protocol):
    def __init__(self, config: dict): ...

    def edit(self, request: EditInput) -> EditResult: ...


_REGISTRY: dict[str, type[Method]] = {}


def register_method(name):
    def register(cls):
        if name in _REGISTRY:
            raise ValueError(f"Method already registered: {name}")
        _REGISTRY[name] = cls
        return cls

    return register


def create_method(config: dict) -> Method:
    name = config["method"]
    if config.get("plugin"):
        import_module(config["plugin"])
    elif name != "identity":
        if name not in {"flowedit", "infedit", "chordedit"}:
            raise ValueError(
                f"Unknown method: {name}. Set plugin to its Python module."
            )
        import_module("editbench.adapters")
    return _REGISTRY[name](config)


@register_method("identity")
class Identity:
    def __init__(self, config):
        pass

    def edit(self, request):
        return EditResult(request.image.copy(), steps=0, nfe=0)
