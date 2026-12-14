"""Checks for models/mobilenet.py (Checklist TV3.2).

Run from the repo root:  python tests/test_mobilenet.py
torchvision is used ONLY here, as a reference, never inside the model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import build_model  # noqa: E402
from models.mobilenet import InvertedResidual, MobileNetV2  # noqa: E402


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def reference(width_mult: float) -> nn.Module:
    """torchvision MobileNetV2 with the first conv changed to 1 input channel."""
    import torchvision

    ref = torchvision.models.mobilenet_v2(num_classes=5, width_mult=width_mult)
    first = ref.features[0][0]
    ref.features[0][0] = nn.Conv2d(1, first.out_channels, 3, 2, 1, bias=False)
    return ref


def test_output_shape() -> None:
    for name in ("mobilenetv2", "mobilenet_v2", "mobilenetv2_050"):
        model = build_model(name, num_classes=5, in_channels=1).eval()
        with torch.no_grad():
            out = model(torch.randn(8, 1, 224, 224))
        assert out.shape == (8, 5), (name, out.shape)


def test_param_count() -> None:
    assert n_params(MobileNetV2(width_mult=1.0)) == 2_229_701
    assert n_params(MobileNetV2(width_mult=0.5)) == 693_797


def test_same_layers_as_torchvision() -> None:
    for w in (1.0, 0.5):
        ours = [tuple(p.shape) for p in MobileNetV2(width_mult=w).parameters()]
        ref = [tuple(p.shape) for p in reference(w).parameters()]
        assert ours == ref, f"layer shapes differ from torchvision at width_mult={w}"


def test_skip_connection_rule() -> None:
    blocks = [m for m in MobileNetV2().modules() if isinstance(m, InvertedResidual)]
    assert len(blocks) == 17
    assert sum(b.use_skip for b in blocks) == 10  # stride 1 and in == out
    assert InvertedResidual(24, 24, stride=1, expand=6).use_skip
    assert not InvertedResidual(24, 32, stride=1, expand=6).use_skip
    assert not InvertedResidual(24, 24, stride=2, expand=6).use_skip


def test_project_layer_is_linear() -> None:
    block = InvertedResidual(24, 24, stride=1, expand=6)
    assert not isinstance(block.block[-1], (nn.ReLU, nn.ReLU6))


def test_rejects_pretrained() -> None:
    try:
        build_model("mobilenetv2", pretrained=True)
    except ValueError:
        return
    raise AssertionError("pretrained=True should be rejected (model is trained from scratch)")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASSED {fn.__name__}")
    print(f"All {len(tests)} tests passed.")
