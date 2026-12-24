"""E9–E11: chạy train.py (không sửa file) với đúng MỘT thay đổi so với E7.

    python experiments/lenet_E9_E11/run_exp.py --experiment E9 --class-weight-alpha 0.35 -- <tham số train.py>
    python experiments/lenet_E9_E11/run_exp.py --experiment E10 --class-weight-alpha 0.5 --pair-lambda 0.25 -- ...
    python experiments/lenet_E9_E11/run_exp.py --experiment E11 --class-weight-alpha 0.5 --ema-decay 0.995 -- ...

- Class weight: w = n^(-alpha) / mean, đếm từ nhãn TRAIN.
- --pair-lambda: loss = CE5(weight) + lambda * CE2 trên cặp logit (Caries, Deep Caries), chỉ khi train
  (val/eval dùng CE5, nhận biết bằng torch.is_grad_enabled()). Log base, pair, lambda*pair -> pair_loss_log.csv.
- --ema-decay: bản sao EMA FP32 từ trọng số khởi tạo, cập nhật sau mỗi optimizer.step() thật sự chạy
  (hook sau step: không chạy khi GradScaler bỏ qua step). Mỗi epoch chấm EMA trên val sau bản thường,
  có lưu/khôi phục trạng thái RNG của torch để trình tự train giống E7. Dừng sớm theo bản thường.
  Ghi ema_history.csv, best_ema.pt (định dạng như best.pt), last_ema.pt (gồm số step để resume).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import platform
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import train as T  # noqa: E402

CLASSES = ["Caries", "Deep Caries", "Periapical Lesion", "Impacted", "Normal"]


def power_class_weights(targets: list[int], num_classes: int, alpha: float) -> torch.Tensor:
    counts = torch.bincount(torch.as_tensor(targets).long(), minlength=num_classes)
    assert (counts > 0).all(), f"Có lớp không có mẫu train: {counts.tolist()}"
    w = counts.float().pow(-alpha)
    return w / w.mean()


class PairAuxCE(nn.Module):
    """CE 5 lớp có weight + lambda * CE 2 lớp trên logit (c, d) của mẫu có nhãn thật c hoặc d (chỉ khi train)."""

    def __init__(self, weight: torch.Tensor, c: int, d: int, lam: float) -> None:
        super().__init__()
        self.register_buffer("w", weight.float())
        self.c, self.d, self.lam = c, d, lam
        self.reset()

    def reset(self) -> None:
        self.stats = {"batches": 0, "batches_without_pair": 0, "pair_samples": 0,
                      "base_sum": 0.0, "pair_sum": 0.0, "aux_sum": 0.0, "total_sum": 0.0}

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        w = self.w.to(logits.device)
        base = F.cross_entropy(logits.float(), y, weight=w)
        if not torch.is_grad_enabled():  # val / eval: chỉ CE 5 lớp
            return base
        s = self.stats
        s["batches"] += 1
        keep = (y == self.c) | (y == self.d)
        if keep.any():
            z = logits[keep][:, [self.c, self.d]].float()
            target = (y[keep] == self.d).long()
            pair = F.cross_entropy(z, target, weight=w[[self.c, self.d]])
            loss = base + self.lam * pair
            s["pair_samples"] += int(keep.sum())
            s["pair_sum"] += float(pair.detach())
            s["aux_sum"] += float(self.lam * pair.detach())
        else:
            loss = base
            s["batches_without_pair"] += 1
        s["base_sum"] += float(base.detach())
        s["total_sum"] += float(loss.detach())
        return loss


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--class-weight-alpha", type=float, required=True)
    p.add_argument("--pair-lambda", type=float, default=0.0)
    p.add_argument("--ema-decay", type=float, default=0.0)
    ours, rest = p.parse_known_args()
    rest = [a for a in rest if a != "--"]
    args = T.parse_args(rest)
    out = Path(args.output_dir)
    rec: dict = {"experiment": ours.experiment, "class_weight_alpha": ours.class_weight_alpha,
                 "pair_lambda": ours.pair_lambda, "ema_decay": ours.ema_decay}
    c, d = CLASSES.index("Caries"), CLASSES.index("Deep Caries")

    def chosen_weights(targets, num_classes):
        counts = torch.bincount(torch.as_tensor(targets).long(), minlength=num_classes).tolist()
        w = power_class_weights(targets, num_classes, ours.class_weight_alpha)
        rec["train_counts"], rec["class_weights"] = counts, [round(float(x), 6) for x in w]
        ratio = (counts[CLASSES.index("Caries")] / counts[CLASSES.index("Periapical Lesion")]) ** ours.class_weight_alpha
        rec["w_periapical_over_w_caries"] = round(ratio, 4)
        print(f"[exp] alpha={ours.class_weight_alpha} | train counts={counts} | weights={[round(float(x), 3) for x in w]}"
              f" | w_P/w_C={ratio:.3f}", flush=True)
        return w

    T.compute_class_weights = chosen_weights

    pair_rows: list[dict] = []
    if ours.pair_lambda > 0:
        made: dict = {}

        def ce_factory(weight=None, **kw):
            made["crit"] = PairAuxCE(weight, c, d, ours.pair_lambda)
            return made["crit"]

        proxy = types.SimpleNamespace(**{k: getattr(nn, k) for k in dir(nn) if not k.startswith("__")})
        proxy.CrossEntropyLoss = ce_factory
        T.nn = proxy  # chỉ đổi tên `nn` bên trong train.py
        print(f"[exp] pair loss: lambda={ours.pair_lambda} trên logit (Caries={c}, Deep Caries={d})", flush=True)

    ema = {"model": None, "steps": 0, "batches": 0, "best_f1": -1.0, "best_state": None, "best_epoch": 0,
           "rows": [], "epoch": 0, "half_life_steps": None}
    orig_epoch = T.run_one_epoch

    def wrapped(**kw):
        train_phase = kw.get("optimizer") is not None
        if train_phase:
            ema["epoch"] += 1
            if ours.pair_lambda > 0:
                kw["criterion"].reset()
            if ours.ema_decay > 0 and ema["model"] is None:
                m = copy.deepcopy(kw["model"]).float().eval()
                for q in m.parameters():
                    q.requires_grad_(False)
                ema["model"] = m
                src = kw["model"]

                @torch.no_grad()
                def update(_opt, _a, _k):
                    for pe, ps in zip(ema["model"].parameters(), src.parameters()):
                        pe.mul_(ours.ema_decay).add_(ps.detach().float(), alpha=1.0 - ours.ema_decay)
                    for be, bs in zip(ema["model"].buffers(), src.buffers()):
                        be.copy_(bs)
                    ema["steps"] += 1

                kw["optimizer"].register_step_post_hook(update)
                ema["half_life_steps"] = math.log(0.5) / math.log(ours.ema_decay)
            ema["batches"] += len(kw["loader"])
        res = orig_epoch(**kw)
        if train_phase and ours.pair_lambda > 0:
            s = kw["criterion"].stats
            nb, npair = s["batches"], s["batches"] - s["batches_without_pair"]
            pair_rows.append({"epoch": ema["epoch"], "batches": nb, "batches_without_pair": s["batches_without_pair"],
                              "pair_samples": s["pair_samples"], "base_mean": s["base_sum"] / max(nb, 1),
                              "pair_mean": s["pair_sum"] / max(npair, 1), "lambda_pair_mean": s["aux_sum"] / max(nb, 1),
                              "total_mean": s["total_sum"] / max(nb, 1)})
            _write(out / "pair_loss_log.csv", pair_rows)
        if not train_phase and ours.ema_decay > 0 and ema["model"] is not None:
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            e_loss, e_met, _ = orig_epoch(**{**kw, "model": ema["model"]})
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            f1 = float(e_met["macro_f1"])
            if f1 > ema["best_f1"] + 1e-8:
                ema["best_f1"], ema["best_epoch"] = f1, ema["epoch"]
                ema["best_state"] = {k: v.detach().cpu().clone() for k, v in ema["model"].state_dict().items()}
            ema["rows"].append({"epoch": ema["epoch"], "regular_val_macro_f1": float(res[1]["macro_f1"]),
                                "regular_val_acc": float(res[1]["accuracy"]), "regular_val_loss": float(res[0]),
                                "ema_val_macro_f1": f1, "ema_val_acc": float(e_met["accuracy"]),
                                "ema_val_loss": float(e_loss), "optimizer_steps_total": ema["steps"],
                                "batches_total": ema["batches"], "skipped_steps_total": ema["batches"] - ema["steps"]})
            _write(out / "ema_history.csv", ema["rows"])
            torch.save({"ema_state_dict": ema["model"].state_dict(), "ema_steps": ema["steps"], "epoch": ema["epoch"],
                        "decay": ours.ema_decay}, out / "last_ema.pt")
            print(f"[ema] epoch {ema['epoch']:03d} | EMA val f1={f1:.4f} (thường {float(res[1]['macro_f1']):.4f}) | "
                  f"steps={ema['steps']} skipped={ema['batches'] - ema['steps']}", flush=True)
        return res

    T.run_one_epoch = wrapped
    t0 = time.perf_counter()
    rc = T.main(rest)
    rec["train_seconds"] = round(time.perf_counter() - t0, 1)

    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    if ours.ema_decay > 0:
        tmpl = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        tmpl.update({"model_state_dict": ema["best_state"], "epoch": ema["best_epoch"], "weights": "ema",
                     "ema_decay": ours.ema_decay, "val_macro_f1": ema["best_f1"], "best_val_f1": ema["best_f1"],
                     "best_epoch": ema["best_epoch"]})
        for k in ("optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict"):
            tmpl.pop(k, None)
        torch.save(tmpl, out / "best_ema.pt")
        rec.update({"ema_best_epoch": ema["best_epoch"], "ema_best_val_macro_f1_log": ema["best_f1"],
                    "ema_steps": ema["steps"], "batches": ema["batches"], "skipped_steps": ema["batches"] - ema["steps"],
                    "ema_half_life_steps": round(ema["half_life_steps"], 1),
                    "steps_per_epoch": round(ema["batches"] / max(ema["epoch"], 1), 1),
                    "ema_half_life_epochs": round(ema["half_life_steps"] / (ema["batches"] / max(ema["epoch"], 1)), 3)})
    rec.update({
        "model": args.model, "seed": args.seed, "lr": args.lr, "epochs_max": args.epochs, "patience": args.patience,
        "weight_decay": args.weight_decay, "batch_size": args.batch_size, "amp": args.amp, "img_size": args.img_size,
        "params": summ["total_params"], "best_epoch": summ["best_epoch"], "stopped_epoch": summ["epochs_completed"],
        "best_val_macro_f1_log": summ["best_val_macro_f1"], "class_names": summ["class_names"],
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "python": platform.python_version(), "argv": rest,
    })
    (out / "experiment_config.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return rc


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
