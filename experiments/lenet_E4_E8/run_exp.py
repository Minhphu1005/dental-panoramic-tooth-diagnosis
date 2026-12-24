"""Chạy train.py (không sửa file) với class weight w_c = n_c^(-alpha), chuẩn hóa mean = 1.

    python experiments/lenet_E4_E8/run_exp.py --class-weight-alpha 0.75 --experiment E4 -- \
        --model lenet --task cls5 --data-dir data/cls5 --output-dir out/E4/seed42 --seed 42 ...

alpha = 1   -> đúng weight inverse của train.py (E0, E1)
alpha = 0.5 -> đúng weight sqrt của vòng trước (E2, E3)
Chỉ dùng nhãn TRAIN (train.py truyền train_targets vào compute_class_weights).
Ghi experiment_config.json vào --output-dir.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import train as T  # noqa: E402
from models import build_model  # noqa: E402


def power_class_weights(targets: list[int], num_classes: int, alpha: float) -> torch.Tensor:
    counts = torch.bincount(torch.as_tensor(targets).long(), minlength=num_classes)
    assert (counts > 0).all(), f"Có lớp không có mẫu train: {counts.tolist()}"
    w = counts.float().pow(-alpha)
    return w / w.mean()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--class-weight-alpha", type=float, required=True)
    p.add_argument("--experiment", default="")
    ours, rest = p.parse_known_args()
    rest = [a for a in rest if a != "--"]
    args = T.parse_args(rest)
    if args.no_class_weight:
        raise SystemExit("Thí nghiệm này luôn dùng class weight.")
    record: dict = {"experiment": ours.experiment, "class_weight_alpha": ours.class_weight_alpha}

    def chosen(targets: list[int], num_classes: int) -> torch.Tensor:
        counts = torch.bincount(torch.as_tensor(targets).long(), minlength=num_classes).tolist()
        w = power_class_weights(targets, num_classes, ours.class_weight_alpha)
        record["train_counts"], record["class_weights"] = counts, [round(float(x), 6) for x in w]
        print(f"[exp] alpha={ours.class_weight_alpha} | train counts={counts} | "
              f"weights={[round(float(x), 3) for x in w]}", flush=True)
        return w

    T.compute_class_weights = chosen
    m = build_model(args.model, num_classes=5, in_channels=1)
    record["pool_type"], record["max_ratio"] = getattr(m, "pool_type", "?"), getattr(m, "max_ratio", None)
    print(f"[exp] {ours.experiment} model={args.model} pool={record['pool_type']} max_ratio={record['max_ratio']} "
          f"lr={args.lr} seed={args.seed}", flush=True)
    del m
    t0 = time.perf_counter()
    rc = T.main(rest)
    record["train_seconds"] = round(time.perf_counter() - t0, 1)

    out = Path(args.output_dir)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    record["class_names"] = summary["class_names"]
    record.update({
        "model": args.model, "seed": args.seed, "lr": args.lr, "epochs_max": args.epochs, "patience": args.patience,
        "weight_decay": args.weight_decay, "batch_size": args.batch_size, "amp": args.amp, "img_size": args.img_size,
        "params": summary["total_params"], "best_epoch": summary["best_epoch"],
        "stopped_epoch": summary["epochs_completed"], "best_val_macro_f1_log": summary["best_val_macro_f1"],
        "best_val_accuracy_log": summary["best_val_accuracy"],
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "python": platform.python_version(), "argv": rest,
    })
    try:
        import torchvision
        record["torchvision"] = torchvision.__version__
    except ImportError:
        pass
    (out / "experiment_config.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
