"""Kiểm tra E9–E11: alpha 0,35, loss phụ cặp Caries/Deep Caries, công thức EMA.

    python -m pytest tests/test_lenet_e9_e11.py -q
"""
import importlib.util
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models import build_model  # noqa: E402

spec = importlib.util.spec_from_file_location("run_exp_e911", ROOT / "experiments/lenet_E9_E11/run_exp.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
COUNTS = [1819, 454, 134, 514, 1011]
TARGETS = sum(([c] * n for c, n in enumerate(COUNTS)), [])


def test_e7_architecture():
    m = build_model("lenet_mixed25", num_classes=5, in_channels=1)
    assert m.max_ratio == 0.25 and sum(p.numel() for p in m.parameters()) == 61_281
    y = m(torch.randn(8, 1, 224, 224))
    assert y.shape == (8, 5)
    y.sum().backward()


def test_alpha_035():
    w = R.power_class_weights(TARGETS, 5, 0.35)
    assert torch.allclose(w.mean(), torch.tensor(1.0))
    assert abs(float(w[2] / w[0]) - (1819 / 134) ** 0.35) < 1e-4
    assert abs((1819 / 134) ** 0.35 - 2.49) < 0.01 and abs((1819 / 134) ** 0.5 - 3.68) < 0.01


def test_pair_loss():
    w = R.power_class_weights(TARGETS, 5, 0.5)
    crit = R.PairAuxCE(w, 0, 1, 0.25)
    z = torch.randn(6, 5, requires_grad=True)
    y = torch.tensor([0, 1, 2, 3, 4, 1])
    base = F.cross_entropy(z, y, weight=w)
    keep = (y == 0) | (y == 1)
    pair = F.cross_entropy(z[keep][:, [0, 1]], (y[keep] == 1).long(), weight=w[[0, 1]])
    assert torch.allclose(crit(z, y), base + 0.25 * pair)
    with torch.no_grad():  # val: chỉ CE 5 lớp
        assert torch.allclose(crit(z, y), base)
    y2 = torch.tensor([2, 3, 4, 4, 2, 3])  # batch không có Caries/Deep
    assert torch.allclose(crit(z, y2), F.cross_entropy(z, y2, weight=w))
    assert crit.stats["batches_without_pair"] == 1


def test_ema_half_life():
    assert abs(math.log(0.5) / math.log(0.995) - 138.3) < 0.1
    assert abs(math.log(0.5) / math.log(0.99) - 69.0) < 0.1
