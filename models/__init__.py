"""Shared model registry for the DENTEX tooth diagnosis project.

Each team member creates their own file under ``models/`` (for example
``models/lenet.py``, ``models/resnet.py``, ``models/mobilenet.py``,
``models/densenet.py``) and registers model builders via ``@register_model``:

    from models import register_model

    @register_model("my_model")
    def build_my_model(num_classes: int = 5, in_channels: int = 1, **kwargs) -> nn.Module:
        return MyModel(num_classes=num_classes, in_channels=in_channels, **kwargs)

All models must accept ``(B, in_channels, H, W)`` tensors and return raw
unnormalized logits of shape ``(B, num_classes)``.
"""

from __future__ import annotations

import importlib
from typing import Callable

import torch
import torch.nn as nn

ModelBuilder = Callable[..., nn.Module]
MODEL_REGISTRY: dict[str, ModelBuilder] = {}

# Sibling modules that teammates will add on their branches.
_OPTIONAL_MODULES: tuple[str, ...] = (
    "lenet",
    "resnet",
    "mobilenet",
    "densenet",
    "vgg",
    "alexnet",
)


def register_model(*names: str) -> Callable[[ModelBuilder], ModelBuilder]:
    """Decorator to register one or more CLI names for a model builder."""
    if not names:
        raise ValueError("register_model requires at least one model name.")

    def decorator(fn: ModelBuilder) -> ModelBuilder:
        for raw_name in names:
            key = raw_name.strip().lower()
            if not key:
                raise ValueError("Model name cannot be empty.")
            MODEL_REGISTRY[key] = fn
        return fn

    return decorator


class SmokeCNN(nn.Module):
    """Minimal 3-layer CNN used solely to verify train/eval pipelines before member models land."""

    def __init__(self, num_classes: int = 5, in_channels: int = 1, **_: object) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


@register_model("smoke_cnn")
def build_smoke_cnn(num_classes: int = 5, in_channels: int = 1, **kwargs: object) -> nn.Module:
    return SmokeCNN(num_classes=num_classes, in_channels=in_channels, **kwargs)


def _autoload_modules() -> None:
    """Import optional member modules if present without hiding internal import errors."""
    for mod_name in _OPTIONAL_MODULES:
        full_name = f"{__name__}.{mod_name}"
        try:
            importlib.import_module(full_name)
        except ModuleNotFoundError as exc:
            if exc.name in (mod_name, full_name):
                continue
            raise


def list_models() -> list[str]:
    """Return sorted list of all registered model names."""
    _autoload_modules()
    return sorted(MODEL_REGISTRY.keys())


def build_model(
    name: str,
    num_classes: int = 5,
    in_channels: int = 1,
    **kwargs: object,
) -> nn.Module:
    """Instantiate a registered model by name."""
    _autoload_modules()
    key = name.strip().lower()
    if key not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY.keys())) or "(none)"
        raise KeyError(
            f"Unknown model '{name}'. Available registered models: {available}. "
            f"Make sure your model file in models/ uses @register_model('{key}')."
        )
    return MODEL_REGISTRY[key](num_classes=num_classes, in_channels=in_channels, **kwargs)


__all__ = [
    "MODEL_REGISTRY",
    "SmokeCNN",
    "build_model",
    "list_models",
    "register_model",
]
