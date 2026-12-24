"""Kiểm tra LeNet-5, bản Mixed Pooling và Square Root Class Weight (TV1).

    python -m pytest tests/test_lenet.py -q
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "lenet_pool_weight"))

import train as T  # noqa: E402
from models import build_model  # noqa: E402
from models.lenet import LeNet5, MixedPool2d  # noqa: E402
from run_exp import sqrt_class_weights  # noqa: E402

COUNTS = [1819, 454, 134, 514, 1011]  # train cls5: Caries, Deep, Periapical, Impacted, Normal


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_default_lenet_unchanged():
    m = build_model("lenet", num_classes=5, in_channels=1)
    assert m.pool_type == "avg"
    assert isinstance(m.features[-1], torch.nn.AdaptiveAvgPool2d)
    assert n_params(m) == 61_281


def test_mixed_shape_params_forward_backward():
    m = build_model("lenet_mixed", num_classes=5, in_channels=1)
    assert isinstance(m.features[-1], MixedPool2d)
    assert n_params(m) == 61_281
    x = torch.randn(8, 1, 224, 224)
    y = m(x)
    assert y.shape == (8, 5)
    y.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_mixed_pool_formula():
    x = torch.randn(2, 16, 53, 53)
    expected = 0.5 * torch.nn.functional.adaptive_avg_pool2d(x, 5) + \
        0.5 * torch.nn.functional.adaptive_max_pool2d(x, 5)
    assert torch.allclose(MixedPool2d(5)(x), expected)


def test_same_seed_same_init():
    torch.manual_seed(42)
    a = LeNet5(pool_type="avg")
    torch.manual_seed(42)
    b = LeNet5(pool_type="mixed")
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())


def test_sqrt_weights():
    targets = sum(([c] * n for c, n in enumerate(COUNTS)), [])
    w = sqrt_class_weights(targets, 5)
    assert torch.allclose(w.mean(), torch.tensor(1.0))
    assert torch.allclose(w, torch.tensor([0.505, 1.010, 1.859, 0.949, 0.677]), atol=1e-3)
    inv = T.compute_class_weights(targets, 5)
    assert torch.allclose(inv, torch.tensor([0.209, 0.838, 2.838, 0.740, 0.376]), atol=1e-3)
