"""Kiểm tra pooling theo tỉ lệ Max (beta) và class weight theo alpha cho E4–E8.

    python -m pytest tests/test_lenet_e4_e8.py -q
"""
import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train as T  # noqa: E402
from models import build_model  # noqa: E402
from models.lenet import LeNet5, MixedPool2d  # noqa: E402

spec = importlib.util.spec_from_file_location("run_exp_e48", ROOT / "experiments/lenet_E4_E8/run_exp.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
OLD = importlib.util.spec_from_file_location("run_exp_old", ROOT / "experiments/lenet_pool_weight/run_exp.py")
O = importlib.util.module_from_spec(OLD)
OLD.loader.exec_module(O)

COUNTS = [1819, 454, 134, 514, 1011]
TARGETS = sum(([c] * n for c, n in enumerate(COUNTS)), [])


def test_alpha_restores_old_weights():
    assert torch.allclose(R.power_class_weights(TARGETS, 5, 1.0), T.compute_class_weights(TARGETS, 5), atol=1e-6)
    assert torch.allclose(R.power_class_weights(TARGETS, 5, 0.5), O.sqrt_class_weights(TARGETS, 5), atol=1e-6)
    for a in (0.5, 0.65, 0.75, 1.0):
        assert torch.allclose(R.power_class_weights(TARGETS, 5, a).mean(), torch.tensor(1.0))


def test_beta_restores_old_pooling():
    x = torch.randn(4, 16, 53, 53)
    assert torch.equal(MixedPool2d(5, 0.0)(x), F.adaptive_avg_pool2d(x, 5))
    old = 0.5 * F.adaptive_avg_pool2d(x, 5) + 0.5 * F.adaptive_max_pool2d(x, 5)
    assert torch.equal(MixedPool2d(5, 0.5)(x), old)
    quarter = 0.75 * F.adaptive_avg_pool2d(x, 5) + 0.25 * F.adaptive_max_pool2d(x, 5)
    assert torch.allclose(MixedPool2d(5, 0.25)(x), quarter)


def test_models_shape_params_backward_and_init():
    for name, beta in (("lenet", 0.0), ("lenet_mixed", 0.5), ("lenet_mixed25", 0.25)):
        torch.manual_seed(42)
        m = build_model(name, num_classes=5, in_channels=1)
        assert m.max_ratio == beta
        assert sum(p.numel() for p in m.parameters()) == 61_281
        y = m(torch.randn(8, 1, 224, 224))
        assert y.shape == (8, 5)
        y.sum().backward()
        torch.manual_seed(42)
        ref = LeNet5()
        assert all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(), m.state_dict().values()))
