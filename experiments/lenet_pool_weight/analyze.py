"""Chấm lại best.pt của 12 lượt trên 718 ảnh VAL (không đụng test) và tổng hợp so sánh.

    python experiments/lenet_pool_weight/analyze.py --data-dir data/cls5_extracted

Ghi vào outputs/lenet_pool_weight_ablation/:
- <exp>/seed<N>/val_eval/: metrics.json, per_class.csv, predictions.csv (+ source_image, 5 xác suất),
  confusion_matrix.png (bằng evaluate.py của TV3, --split val)
- comparison/: all_runs.csv, summary.csv, per_class_metrics.csv, confusion_pairs.csv,
  4 hình so sánh, comparison_report.md
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__import__("os").environ.get("PLW_OUT", ROOT / "outputs/lenet_pool_weight_ablation"))
EXPS = ["baseline", "mixed", "sqrt", "mixed_sqrt"]
LABEL = {"baseline": "E0 baseline", "mixed": "E1 mixed", "sqrt": "E2 sqrt", "mixed_sqrt": "E3 mixed+sqrt"}
SEEDS = [42, 43, 44]
CLASSES = ["Caries", "Deep Caries", "Periapical Lesion", "Impacted", "Normal"]
EVALUATE = ROOT / "data/_tv3/evaluate.py"  # evaluate.py của TV3 (nhánh tv3)


def evaluate(run: Path, data_dir: Path) -> None:
    out = run / "val_eval"
    if (out / "metrics.json").is_file():
        return
    # Chỉ --split val. evaluate.py từ chối test nếu thiếu --final-test.
    cmd = [sys.executable, str(EVALUATE), "--ckpt", str(run / "best.pt"), "--data-dir", str(data_dir),
           "--split", "val", "--output-dir", str(out), "--summary-csv", str(out / "row.csv"),
           "--num-workers", "4"]
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1"}
    # Chạy bản copy để `import train, models` lấy code của repo này (có lenet_mixed).
    copy = ROOT / "experiments/lenet_pool_weight/_evaluate_copy.py"
    copy.write_text(EVALUATE.read_text(encoding="utf-8"), encoding="utf-8")
    cmd[1] = str(copy)
    subprocess.run(cmd, check=True, env=env, cwd=ROOT)


def load_run(exp: str, seed: int, split: pd.DataFrame) -> dict:
    run = OUT / exp / f"seed{seed}"
    cfg = json.loads((run / "experiment_config.json").read_text(encoding="utf-8"))
    summ = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    hist = pd.read_csv(run / "history.csv")
    met = json.loads((run / "val_eval/metrics.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(run / "val_eval/predictions.csv")
    # Thêm source_image và tên ảnh crop cho từng dự đoán.
    pred["crop"] = pred["id"].map(lambda s: Path(s).name)
    if "source_image" not in pred:
        pred = pred.merge(split[["crop", "source_image"]], on="crop", how="left")
        pred.to_csv(run / "val_eval/predictions.csv", index=False)
    probs = pred[[f"p_{c}" for c in CLASSES]].to_numpy()
    y = pred["true"].map(CLASSES.index).to_numpy()
    unweighted_ce = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())
    cm = np.array(met["confusion_matrix"]) if "confusion_matrix" in met else None
    best = hist.loc[hist.val_macro_f1.idxmax()]
    assert met["split"] == "val" and met["num_samples"] == 718, "chỉ chấm trên 718 ảnh val"
    per_class = {c: {"precision": met["per_class_precision"][i], "recall": met["per_class_recall"][i],
                     "f1": met["per_class_f1"][i]} for i, c in enumerate(met["class_names"])}
    row = {
        "experiment": exp, "seed": seed, "model": cfg["model"], "class_weight": cfg["class_weight_mode"],
        "gpu": cfg["gpu"], "params": cfg["params"], "best_epoch": summ["best_epoch"],
        "stopped_epoch": summ["epochs_completed"], "val_macro_f1_log": summ["best_val_macro_f1"],
        "val_macro_f1": met["macro_f1"], "val_accuracy": met["accuracy"],
        "train_macro_f1_at_best": float(best.train_macro_f1),
        "train_val_gap": float(best.train_macro_f1) - summ["best_val_macro_f1"],
        "val_ce_unweighted": unweighted_ce, "train_seconds": cfg["train_seconds"],
        "sec_per_epoch": float(hist.elapsed_sec.astype(float).mean()),
    }
    for c in CLASSES:
        pc = per_class.get(c, {})
        for k in ("precision", "recall", "f1"):
            row[f"{c}|{k}"] = pc.get(k, np.nan)
    if cm is not None:
        i = CLASSES.index
        row["caries_as_normal"] = int(cm[i("Caries")][i("Normal")])
        row["normal_as_caries"] = int(cm[i("Normal")][i("Caries")])
        row["periapical_fp"] = int(cm[:, i("Periapical Lesion")].sum() - cm[i("Periapical Lesion")][i("Periapical Lesion")])
        row["periapical_tp"] = int(cm[i("Periapical Lesion")][i("Periapical Lesion")])
        row["cm"] = json.dumps(cm.tolist())
    row["_hist"] = hist
    return row


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True, help="cls5 đã giải nén (split.csv + crops/)")
    args = p.parse_args()
    split = pd.read_csv(args.data_dir / "split.csv")
    split["crop"] = split["path"].map(lambda s: Path(s).name)
    for exp in EXPS:
        for seed in SEEDS:
            evaluate(OUT / exp / f"seed{seed}", args.data_dir)
    rows = [load_run(e, s, split) for s in SEEDS for e in EXPS]
    comp = OUT / "comparison"
    comp.mkdir(exist_ok=True)
    hists = {(r["experiment"], r["seed"]): r.pop("_hist") for r in rows}
    runs = pd.DataFrame(rows)
    runs.to_csv(comp / "all_runs.csv", index=False)

    base = runs[runs.experiment == "baseline"].set_index("seed")
    summary = []
    for exp in EXPS:
        r = runs[runs.experiment == exp].set_index("seed")
        delta = r.val_macro_f1 - base.val_macro_f1
        summary.append({
            "experiment": exp, "mean_macro_f1": r.val_macro_f1.mean(), "std_macro_f1": r.val_macro_f1.std(ddof=1),
            "mean_accuracy": r.val_accuracy.mean(), "std_accuracy": r.val_accuracy.std(ddof=1),
            "delta_f1_vs_baseline": delta.mean(), "delta_f1_std": delta.std(ddof=1),
            "seeds_beating_baseline": int((delta > 0).sum()) if exp != "baseline" else np.nan,
            "mean_val_ce_unweighted": r.val_ce_unweighted.mean(), "mean_train_val_gap": r.train_val_gap.mean(),
            "mean_best_epoch": r.best_epoch.mean(), "mean_train_seconds": r.train_seconds.mean(),
            "mean_sec_per_epoch": r.sec_per_epoch.mean(),
            "mean_caries_as_normal": r.caries_as_normal.mean(), "mean_normal_as_caries": r.normal_as_caries.mean(),
            "mean_periapical_fp": r.periapical_fp.mean(),
        })
    summary = pd.DataFrame(summary)
    s = runs.set_index(["experiment", "seed"]).val_macro_f1
    inter = [s["mixed_sqrt", k] - s["mixed", k] - s["sqrt", k] + s["baseline", k] for k in SEEDS]
    summary.to_csv(comp / "summary.csv", index=False)

    pcs = []
    for _, r in runs.iterrows():
        for c in CLASSES:
            pcs.append({"experiment": r.experiment, "seed": r.seed, "class": c,
                        **{k: r[f"{c}|{k}"] for k in ("precision", "recall", "f1")}})
    pcs = pd.DataFrame(pcs)
    pcs.to_csv(comp / "per_class_metrics.csv", index=False)
    pc_mean = pcs.groupby(["experiment", "class"])[["precision", "recall", "f1"]].agg(["mean", "std"])

    plots(runs, pcs, hists, comp)
    (comp / "interaction.json").write_text(json.dumps({"per_seed": dict(zip(map(str, SEEDS), inter)),
                                                       "mean": float(np.mean(inter)),
                                                       "std": float(np.std(inter, ddof=1))}, indent=2))
    pc_mean.to_csv(comp / "per_class_mean_std.csv")
    print(summary.round(4).to_string(index=False))
    print("interaction per seed:", [round(x, 4) for x in inter], "mean", round(float(np.mean(inter)), 4))
    print("log vs re-eval max |diff|:", float((runs.val_macro_f1 - runs.val_macro_f1_log).abs().max()))
    return 0


def plots(runs: pd.DataFrame, pcs: pd.DataFrame, hists: dict, comp: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"baseline": "#5f6b7a", "mixed": "#2f7ed8", "sqrt": "#e08a1e", "mixed_sqrt": "#2a9d6f"}
    # 1. Macro-F1: từng seed + trung bình ± std
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, exp in enumerate(EXPS):
        v = runs[runs.experiment == exp].val_macro_f1
        ax.bar(i, v.mean(), yerr=v.std(ddof=1), color=colors[exp], alpha=0.85, capsize=6)
        ax.scatter([i] * len(v), v, color="black", zorder=3, s=18)
    ax.set_xticks(range(4), [LABEL[e] for e in EXPS])
    ax.set_ylabel("val Macro-F1 (mean ± std, 3 seed)")
    ax.set_ylim(max(0, runs.val_macro_f1.min() - 0.05), runs.val_macro_f1.max() + 0.03)
    ax.set_title("LeNet-5: Mixed Pooling và Square Root Class Weight")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(comp / "macro_f1_comparison.png", dpi=150)
    plt.close(fig)
    # 2. F1 từng lớp
    m = pcs.groupby(["class", "experiment"]).f1.agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.2
    for j, exp in enumerate(EXPS):
        d = m[m.experiment == exp].set_index("class").loc[CLASSES]
        ax.bar(np.arange(5) + (j - 1.5) * w, d["mean"], w, yerr=d["std"], color=colors[exp],
               label=LABEL[exp], capsize=3)
    ax.set_xticks(range(5), CLASSES)
    ax.set_ylabel("val F1 (mean ± std)")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(comp / "per_class_f1_comparison.png", dpi=150)
    plt.close(fig)
    # 3. Đường cong train (seed 42..44, mỗi cấu hình một màu)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (exp, seed), h in hists.items():
        lab = LABEL[exp] if seed == 42 else None
        axes[0].plot(h.epoch, h.val_macro_f1, color=colors[exp], alpha=0.8, label=lab)
        axes[0].plot(h.epoch, h.train_macro_f1, color=colors[exp], alpha=0.35, ls="--")
        axes[1].plot(h.epoch, h.val_loss, color=colors[exp], alpha=0.8)
    axes[0].set_title("Macro-F1 (liền: val, đứt: train)")
    axes[1].set_title("val loss (có class weight, không so giữa các cách weight)")
    for a in axes:
        a.set_xlabel("epoch")
        a.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(comp / "training_curves.png", dpi=150)
    plt.close(fig)
    # 4. Confusion matrix cộng 3 seed, chuẩn hóa theo hàng
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    short = ["Caries", "Deep", "Periap.", "Impact.", "Normal"]
    for ax, exp in zip(axes, EXPS):
        cm = sum(np.array(json.loads(c)) for c in runs[runs.experiment == exp].cm)
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(5), short, rotation=35)
        ax.set_yticks(range(5), short)
        ax.set_title(f"{LABEL[exp]} (cộng 3 seed)")
        ax.set_xlabel("dự đoán")
    axes[0].set_ylabel("nhãn thật")
    fig.tight_layout()
    fig.savefig(comp / "confusion_matrix_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
