"""Chạy train.py (không sửa file) với lựa chọn cách tính class weight.

    python experiments/lenet_pool_weight/run_exp.py --class-weight-mode sqrt -- \
        --model lenet --task cls5 --data-dir data/cls5 --output-dir out/x --seed 42 ...

--class-weight-mode inverse (mặc định): đúng hàm compute_class_weights của train.py.
--class-weight-mode sqrt: w_c = 1/sqrt(n_c), chuẩn hóa để mean = 1.
Cả hai chỉ dùng nhãn của tập TRAIN (train.py truyền train_targets vào hàm này).
Ghi experiment_config.json vào --output-dir: số mẫu và weight thực tế từng lớp, GPU, thời gian.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import train as T  # noqa: E402


def sqrt_class_weights(targets: list[int], num_classes: int) -> torch.Tensor:
    counts = torch.bincount(torch.as_tensor(targets).long(), minlength=num_classes).float()
    assert (counts > 0).all(), f"Có lớp không có mẫu train: {counts.tolist()}"
    weights = counts.rsqrt()
    return weights / weights.mean()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--class-weight-mode", choices=["inverse", "sqrt"], default="inverse")
    p.add_argument("--experiment", default="")
    ours, rest = p.parse_known_args()
    rest = [a for a in rest if a != "--"]
    train_args = T.parse_args(rest)
    if train_args.no_class_weight:
        raise SystemExit("Thí nghiệm này luôn dùng class weight; bỏ --no-class-weight.")

    record: dict = {"experiment": ours.experiment, "class_weight_mode": ours.class_weight_mode}
    inverse = T.compute_class_weights

    def chosen_weights(targets: list[int], num_classes: int) -> torch.Tensor:
        counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=num_classes)
        w = sqrt_class_weights(targets, num_classes) if ours.class_weight_mode == "sqrt" \
            else inverse(targets, num_classes)
        record["train_counts"] = counts.tolist()
        record["class_weights"] = [round(float(x), 6) for x in w]
        print(f"[exp] class_weight_mode={ours.class_weight_mode} | train counts={counts.tolist()} "
              f"| weights={[round(float(x), 3) for x in w]}", flush=True)
        return w

    T.compute_class_weights = chosen_weights
    t0 = time.perf_counter()
    rc = T.main(rest)
    record["train_seconds"] = round(time.perf_counter() - t0, 1)

    out = Path(train_args.output_dir)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    record["class_names"] = summary["class_names"]
    record["per_class"] = {name: {"train_count": c, "weight": w} for name, c, w in
                           zip(summary["class_names"], record["train_counts"], record["class_weights"])}
    record.update({
        "model": train_args.model, "seed": train_args.seed, "epochs_max": train_args.epochs,
        "patience": train_args.patience, "lr": train_args.lr, "weight_decay": train_args.weight_decay,
        "batch_size": train_args.batch_size, "amp": train_args.amp, "img_size": train_args.img_size,
        "params": summary["total_params"], "best_epoch": summary["best_epoch"],
        "stopped_epoch": summary["epochs_completed"], "best_val_macro_f1": summary["best_val_macro_f1"],
        "best_val_accuracy": summary["best_val_accuracy"],
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "python": platform.python_version(), "argv": rest,
    })
    (out / "experiment_config.json").write_text(json.dumps(record, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
