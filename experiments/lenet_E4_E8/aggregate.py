"""Tổng hợp 27 lượt E0–E8 (12 cũ + 15 mới) trên VAL. Không đụng test.

    python experiments/lenet_E4_E8/aggregate.py --data-dir <cls5 giải nén>

1. Suy luận lại best.pt của E4–E8 trên val (FP32) -> logits/E*/seed*/val_logits.csv
   (E0–E3 dùng lại e0_e3_logits/ đã suy luận từ checkpoint cũ).
2. Tính mọi metric từ logits (số chính), so với điểm trong log.
3. Ghi comparison/: all_runs.csv, summary.csv, paired_deltas.csv, per_class_metrics.csv,
   error_analysis.csv, repeated_errors.csv, hình, appendix_history.csv.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import error_analysis as EA  # noqa: E402

RUN = ROOT / "outputs/lenet_E4_E8/20261221"
OLD = ROOT / "outputs/lenet_pool_weight_ablation"
OLD_NAME = {"E0": "baseline", "E1": "mixed", "E2": "sqrt", "E3": "mixed_sqrt"}
CONF = {  # exp: (pool, tỉ lệ max beta, alpha, lr)
    "E0": ("Avg", 0.0, 1.00, 1e-3), "E1": ("Mixed", 0.5, 1.00, 1e-3), "E2": ("Avg", 0.0, 0.50, 1e-3),
    "E3": ("Mixed", 0.5, 0.50, 1e-3), "E4": ("Avg", 0.0, 0.75, 1e-3), "E5": ("Mixed", 0.5, 0.75, 1e-3),
    "E6": ("Mixed", 0.5, 0.65, 1e-3), "E7": ("Mixed", 0.25, 0.50, 1e-3), "E8": ("Mixed", 0.5, 0.50, 3e-3),
}
EXPS = list(CONF)
SEEDS = EA.SEEDS
CLASSES = EA.CLASSES
CONTROLS = {"E4": ["E0", "E2"], "E5": ["E4", "E3"], "E6": ["E5", "E3"], "E7": ["E3", "E2"], "E8": ["E3"],
            "E1": ["E0"], "E2": ["E0"], "E3": ["E0", "E2"]}


def run_dir(e: str, s: int) -> Path:
    return (OLD / OLD_NAME[e] if e in OLD_NAME else RUN / "runs" / e) / f"seed{s}"


def collect_logits(data_dir: Path) -> Path:
    root = RUN / "logits"
    for e in EXPS:
        for s in SEEDS:
            dst = root / e / f"seed{s}" / "val_logits.csv"
            if dst.is_file():
                continue
            if e in OLD_NAME:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(RUN / "e0_e3_logits" / e / f"seed{s}" / "val_logits.csv", dst)
            elif (run_dir(e, s) / "best.pt").is_file():
                subprocess.run([sys.executable, str(HERE / "infer_val.py"), "--data-dir", str(data_dir),
                                "--runs", str(run_dir(e, s)), "--out-root", str(root)], check=True)
    return root


def run_rows(runs: dict) -> pd.DataFrame:
    rows = []
    for (e, s), df in runs.items():
        d = run_dir(e, s)
        cm = EA.cm_of(df)
        m = EA.metrics(cm)
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        cfg = json.loads((d / "experiment_config.json").read_text(encoding="utf-8"))
        hist = pd.read_csv(d / "history.csv")
        best = hist.loc[hist.epoch == summ["best_epoch"]].iloc[0]
        y = df.true.map(CLASSES.index).to_numpy()
        z = df[[f"logit_{c}" for c in CLASSES]].to_numpy()
        lse = np.log(np.exp(z - z.max(1, keepdims=True)).sum(1)) + z.max(1)
        ce = float((lse - z[np.arange(len(y)), y]).mean())
        pool, beta, alpha, lr = CONF[e]
        rows.append({
            "experiment": e, "seed": s, "pool": pool, "max_ratio": beta, "alpha": alpha, "lr": lr,
            "source": "vòng 1 (lenet_pool_weight_ablation)" if e in OLD_NAME else "vòng 2 (lenet_E4_E8)",
            "gpu": cfg.get("gpu"), "params": summ["total_params"],
            "val_macro_f1": m["macro_f1"], "val_macro_f1_log": summ["best_val_macro_f1"],
            "log_minus_reeval": summ["best_val_macro_f1"] - m["macro_f1"], "val_accuracy": m["accuracy"],
            **{f"f1_{c}": m[f"{c}|f1"] for c in CLASSES},
            "best_epoch": summ["best_epoch"], "stopped_epoch": summ["epochs_completed"],
            "train_seconds": cfg.get("train_seconds"), "sec_per_epoch": float(hist.elapsed_sec.astype(float).mean()),
            "train_macro_f1_at_best": float(best.train_macro_f1),
            "train_val_gap": float(best.train_macro_f1) - summ["best_val_macro_f1"],
            "val_ce_unweighted": ce, "val_loss_weighted_log": float(best.val_loss),
        })
    return pd.DataFrame(rows).sort_values(["experiment", "seed"])


def paired_deltas(runs_df: pd.DataFrame) -> pd.DataFrame:
    f = runs_df.set_index(["experiment", "seed"]).val_macro_f1
    rows = []
    for e in EXPS:
        for ref in sorted(set(["E0", "E3"] + CONTROLS.get(e, []))):
            if ref == e:
                continue
            for s in SEEDS:
                if (e, s) in f and (ref, s) in f:
                    rows.append({"experiment": e, "vs": ref, "seed": s, "delta_f1": f[e, s] - f[ref, s]})
    return pd.DataFrame(rows)


def summarize(runs_df: pd.DataFrame, deltas: pd.DataFrame) -> pd.DataFrame:
    out = []
    for e in EXPS:
        r = runs_df[runs_df.experiment == e]
        if r.empty:
            continue
        pool, beta, alpha, lr = CONF[e]
        row = {"experiment": e, "pool": pool, "max_ratio": beta, "alpha": alpha, "lr": lr, "n_seeds": len(r),
               "mean_f1": r.val_macro_f1.mean(), "sd_f1": r.val_macro_f1.std(ddof=1),
               "mean_acc": r.val_accuracy.mean(), "sd_acc": r.val_accuracy.std(ddof=1),
               **{f"mean_f1_{c}": r[f"f1_{c}"].mean() for c in CLASSES},
               "mean_best_epoch": r.best_epoch.mean(), "mean_stopped_epoch": r.stopped_epoch.mean(),
               "mean_train_seconds": r.train_seconds.mean(), "mean_sec_per_epoch": r.sec_per_epoch.mean(),
               "mean_ce_unweighted": r.val_ce_unweighted.mean(), "mean_train_val_gap": r.train_val_gap.mean()}
        for ref in ("E0", "E3"):
            d = deltas[(deltas.experiment == e) & (deltas.vs == ref)].delta_f1
            row[f"delta_vs_{ref}_mean"] = d.mean() if len(d) else np.nan
            row[f"delta_vs_{ref}_sd"] = d.std(ddof=1) if len(d) > 1 else np.nan
            row[f"wins_vs_{ref}"] = f"{int((d > 0).sum())}/{len(d)}" if len(d) else ""
        out.append(row)
    return pd.DataFrame(out)


def history_appendix() -> pd.DataFrame:
    """Các lượt lịch sử 1 seed (seed 42), GPU L4, không gộp vào 27 lượt."""
    rows = []
    hist = {"LeNet gốc (L4)": ROOT / "outputs/colab/cls5_lenet_seed42"}
    for n in ("lenet_clahe", "lenet_m40", "lenet_bn", "lenet_bn_e100", "lenet_lr3e3", "lenet_e100"):
        hist[n] = ROOT / "outputs/colab_abl" / n
    note = {"LeNet gốc (L4)": "cấu hình E0", "lenet_clahe": "CLAHE", "lenet_m40": "margin 40%",
            "lenet_bn": "32/64 kênh + BN", "lenet_bn_e100": "BN, 100 epoch", "lenet_lr3e3": "lr 3e-3, alpha 1",
            "lenet_e100": "100 epoch"}
    for n, d in hist.items():
        f = d / "summary.json"
        if f.is_file():
            s = json.loads(f.read_text(encoding="utf-8"))
            rows.append({"run": n, "condition": note[n], "seed": s.get("seed", 42), "gpu": "L4", "n_seeds": 1,
                         "val_macro_f1_log": s["best_val_macro_f1"], "best_epoch": s["best_epoch"],
                         "params": s["total_params"]})
    return pd.DataFrame(rows)


def plots(runs_df: pd.DataFrame, err: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    exps = [e for e in EXPS if e in set(runs_df.experiment)]
    col = {e: ("#5f6b7a" if e == "E0" else "#2a9d6f" if e == "E3" else "#2f7ed8" if e in ("E4", "E5", "E6", "E7", "E8")
               else "#e08a1e") for e in exps}
    lab = {e: f"{e}\n{CONF[e][0]} {int(CONF[e][1]*100)}%max\nα={CONF[e][2]} lr={CONF[e][3]:g}" for e in exps}
    fig, ax = plt.subplots(figsize=(12, 4.6))
    for i, e in enumerate(exps):
        v = runs_df[runs_df.experiment == e].val_macro_f1
        ax.bar(i, v.mean(), yerr=v.std(ddof=1), color=col[e], alpha=0.85, capsize=5)
        ax.scatter([i] * len(v), v, color="black", s=16, zorder=3)
    base = runs_df[runs_df.experiment == "E0"].val_macro_f1.mean()
    ax.axhline(base, color="#5f6b7a", ls="--", lw=0.8)
    ax.set_xticks(range(len(exps)), [lab[e] for e in exps], fontsize=7.5)
    ax.set_ylim(runs_df.val_macro_f1.min() - 0.03, runs_df.val_macro_f1.max() + 0.02)
    ax.set_ylabel("val Macro-F1 (mean ± SD, chấm = từng seed)")
    ax.set_title("LeNet-5 E0–E8 (T4, seed 42/43/44)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "macro_f1_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4.2))
    w = 0.09
    cmap = plt.get_cmap("tab10")
    for j, e in enumerate(exps):
        r = runs_df[runs_df.experiment == e]
        ax.bar(np.arange(5) + (j - len(exps) / 2 + 0.5) * w, [r[f"f1_{c}"].mean() for c in CLASSES], w,
               yerr=[r[f"f1_{c}"].std(ddof=1) for c in CLASSES], color=cmap(j), label=e, capsize=2)
    ax.set_xticks(range(5), CLASSES)
    ax.set_ylabel("val F1 (mean ± SD)")
    ax.legend(ncol=9, frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "per_class_f1_comparison.png", dpi=150)
    plt.close(fig)

    g = err.groupby("experiment")[["caries_to_normal", "normal_to_caries"]].agg(["mean", "std"]).loc[exps]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(exps))
    ax.bar(x - 0.2, g[("caries_to_normal", "mean")], 0.4, yerr=g[("caries_to_normal", "std")], capsize=3,
           color="#d1495b", label="Caries → Normal (/335)")
    ax.bar(x + 0.2, g[("normal_to_caries", "mean")], 0.4, yerr=g[("normal_to_caries", "std")], capsize=3,
           color="#2e86ab", label="Normal → Caries (/189)")
    ax.set_xticks(x, exps)
    ax.set_ylabel("số crop sai (mean ± SD, 3 seed)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "caries_normal_errors.png", dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    a = ap.parse_args()
    root = collect_logits(a.data_dir)
    out = RUN / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    pairs = [("E0", "E3"), ("E2", "E3"), ("E0", "E2")] + [(ref, e) for e, refs in CONTROLS.items()
                                                          if e not in ("E1", "E2", "E3") for ref in refs]
    r = EA.run_all(root, EXPS, out / "error_detail", pairs)
    runs_df = run_rows(r["runs"])
    deltas = paired_deltas(runs_df)
    summ = summarize(runs_df, deltas)
    runs_df.to_csv(out / "all_runs.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    deltas.to_csv(out / "paired_deltas.csv", index=False)
    pcs = r["met"].drop(columns="cm").melt(id_vars=["experiment", "seed"])
    pcs = pcs[pcs.variable.str.contains(r"\|")]
    pcs[["class", "metric"]] = pcs.variable.str.split("|", expand=True)
    pcs.pivot_table(index=["experiment", "seed", "class"], columns="metric", values="value").reset_index() \
        .to_csv(out / "per_class_metrics.csv", index=False)
    err = r["cn"].merge(r["per"].add_prefix("periapical_").rename(
        columns={"periapical_experiment": "experiment", "periapical_seed": "seed"}), on=["experiment", "seed"]) \
        .merge(r["deep"].drop(columns="caries_to_deep"), on=["experiment", "seed"])
    err.to_csv(out / "error_analysis.csv", index=False)
    r["rep"].to_csv(out / "repeated_errors.csv", index=False)
    history_appendix().to_csv(out / "appendix_history.csv", index=False)
    plots(runs_df, err, out)
    pd.set_option("display.width", 250)
    print(summ[["experiment", "n_seeds", "mean_f1", "sd_f1", "mean_acc", "delta_vs_E0_mean", "wins_vs_E0",
                "delta_vs_E3_mean", "wins_vs_E3"]].round(4).to_string(index=False))
    print("max |log - reeval|:", runs_df.log_minus_reeval.abs().max().round(5))
    return 0


if __name__ == "__main__":
    sys.exit(main())
