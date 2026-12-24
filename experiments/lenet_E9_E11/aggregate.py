"""Tổng hợp E0–E11 (36 lượt train) + bảng phụ E7-TTA và E11 bản thường. Chỉ VAL.

    python experiments/lenet_E9_E11/aggregate.py --data-dir <cls5 giải nén>

Số chính = chấm lại FP32 từ logits. E11 dùng best_ema.pt (một bộ trọng số khi suy luận).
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
sys.path.insert(0, str(ROOT / "experiments/lenet_E4_E8"))
import error_analysis as EA  # noqa: E402

R = ROOT / "outputs/lenet_E9_E11/20261222"
OLD_LOGITS = ROOT / "outputs/lenet_E4_E8/20261221/logits"
OLD_DIR = {"E0": "outputs/lenet_pool_weight_ablation/baseline", "E1": "outputs/lenet_pool_weight_ablation/mixed",
           "E2": "outputs/lenet_pool_weight_ablation/sqrt", "E3": "outputs/lenet_pool_weight_ablation/mixed_sqrt",
           **{e: f"outputs/lenet_E4_E8/20261221/runs/{e}" for e in ("E4", "E5", "E6", "E7", "E8")}}
CONF = {  # mã: alpha, tỉ lệ max, lr, loss, trọng số dùng khi suy luận
    "E0": (1.00, 0.00, 1e-3, "CE", "thường"), "E1": (1.00, 0.50, 1e-3, "CE", "thường"),
    "E2": (0.50, 0.00, 1e-3, "CE", "thường"), "E3": (0.50, 0.50, 1e-3, "CE", "thường"),
    "E4": (0.75, 0.00, 1e-3, "CE", "thường"), "E5": (0.75, 0.50, 1e-3, "CE", "thường"),
    "E6": (0.65, 0.50, 1e-3, "CE", "thường"), "E7": (0.50, 0.25, 1e-3, "CE", "thường"),
    "E8": (0.50, 0.50, 3e-3, "CE", "thường"), "E9": (0.35, 0.25, 1e-3, "CE", "thường"),
    "E10": (0.50, 0.25, 1e-3, "CE + 0,25·CE(Caries, Deep)", "thường"),
    "E11": (0.50, 0.25, 1e-3, "CE", "EMA 0,995"),
}
EXPS = list(CONF)
SEEDS = EA.SEEDS
C = EA.CLASSES


def run_dir(e: str, s: int) -> Path:
    base = ROOT / OLD_DIR[e] if e in OLD_DIR else R / "runs" / e
    return base / f"seed{s}"


def collect(data_dir: Path) -> Path:
    root = R / "logits"
    for e in EXPS + ["E11reg"]:
        for s in SEEDS:
            dst = root / e / f"seed{s}" / "val_logits.csv"
            if dst.is_file():
                continue
            if e in OLD_DIR:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(OLD_LOGITS / e / f"seed{s}" / "val_logits.csv", dst)
                continue
            src = run_dir("E11" if e == "E11reg" else e, s)
            ck = "best_ema.pt" if e == "E11" else "best.pt"
            if (src / ck).is_file():
                subprocess.run([sys.executable, str(ROOT / "experiments/lenet_E4_E8/infer_val.py"), "--data-dir",
                                str(data_dir), "--runs", str(src), "--out-root", str(root), "--ckpt-name", ck,
                                "--out-name", e], check=True)
    return root


def ce_unweighted(df: pd.DataFrame) -> float:
    z = df[[f"logit_{c}" for c in C]].to_numpy()
    y = df.true.map(C.index).to_numpy()
    m = z.max(1, keepdims=True)
    return float((np.log(np.exp(z - m).sum(1)) + m[:, 0] - z[np.arange(len(y)), y]).mean())


def rows(runs: dict) -> pd.DataFrame:
    out = []
    for (e, s), df in runs.items():
        src = run_dir("E11" if e == "E11reg" else e, s)
        summ = json.loads((src / "summary.json").read_text(encoding="utf-8"))
        cfg = json.loads((src / "experiment_config.json").read_text(encoding="utf-8"))
        hist = pd.read_csv(src / "history.csv")
        m = EA.metrics(EA.cm_of(df))
        alpha, beta, lr, loss, wts = CONF["E11" if e == "E11reg" else e]
        if e == "E11reg":
            wts = "thường (đối chứng trong E11)"
        if e == "E11":
            best_ep, log_f1, gap = cfg["ema_best_epoch"], cfg["ema_best_val_macro_f1_log"], np.nan
        else:
            best_ep, log_f1 = summ["best_epoch"], summ["best_val_macro_f1"]
            gap = float(hist.loc[hist.epoch == best_ep, "train_macro_f1"].iloc[0]) - log_f1
        out.append({"experiment": e, "seed": s, "alpha": alpha, "max_ratio": beta, "lr": lr, "loss": loss,
                    "weights": wts, "gpu": cfg.get("gpu"), "params": summ["total_params"],
                    "val_macro_f1": m["macro_f1"], "val_macro_f1_log": log_f1, "log_minus_reeval": log_f1 - m["macro_f1"],
                    "val_accuracy": m["accuracy"], **{f"f1_{c}": m[f"{c}|f1"] for c in C},
                    "val_ce_unweighted": ce_unweighted(df), "best_epoch": best_ep,
                    "stopped_epoch": summ["epochs_completed"], "train_seconds": cfg.get("train_seconds"),
                    "sec_per_epoch": float(hist.elapsed_sec.astype(float).mean()), "train_val_gap": gap,
                    "source": src.relative_to(ROOT).as_posix()})
    return pd.DataFrame(out)


def deltas(df: pd.DataFrame, refs=("E7", "E0")) -> pd.DataFrame:
    f = df.set_index(["experiment", "seed"]).val_macro_f1
    out = []
    for e in df.experiment.unique():
        for ref in refs + (("E2",) if e == "E9" else ()):
            if e == ref:
                continue
            for s in SEEDS:
                if (e, s) in f and (ref, s) in f:
                    out.append({"experiment": e, "vs": ref, "seed": s, "delta_f1": f[e, s] - f[ref, s]})
    return pd.DataFrame(out)


def summary(df: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    out = []
    for e in df.experiment.unique():
        r = df[df.experiment == e]
        row = {"experiment": e, "n": len(r), "alpha": r.alpha.iloc[0], "max_ratio": r.max_ratio.iloc[0],
               "lr": r.lr.iloc[0], "loss": r.loss.iloc[0], "weights": r.weights.iloc[0],
               "f1_seed42": r.set_index("seed").val_macro_f1.get(42), "f1_seed43": r.set_index("seed").val_macro_f1.get(43),
               "f1_seed44": r.set_index("seed").val_macro_f1.get(44),
               "mean_f1": r.val_macro_f1.mean(), "sd_f1": r.val_macro_f1.std(ddof=1), "mean_acc": r.val_accuracy.mean(),
               "mean_ce_unweighted": r.val_ce_unweighted.mean(), "mean_best_epoch": r.best_epoch.mean(),
               "mean_train_seconds": r.train_seconds.mean(), "gpu": "/".join(sorted(set(r.gpu.dropna()))),
               **{f"mean_f1_{c}": r[f"f1_{c}"].mean() for c in C},
               "gap_to_0.58": 0.58 - r.val_macro_f1.mean(), "gap_to_0.60": 0.60 - r.val_macro_f1.mean()}
        for ref in ("E7", "E0"):
            x = d[(d.experiment == e) & (d.vs == ref)].delta_f1
            row[f"delta_vs_{ref}"] = x.mean() if len(x) else np.nan
            row[f"delta_vs_{ref}_sd"] = x.std(ddof=1) if len(x) > 1 else np.nan
            row[f"wins_vs_{ref}"] = f"{int((x > 0).sum())}/{len(x)}" if len(x) else ""
        out.append(row)
    s = pd.DataFrame(out)
    s["rank"] = s.mean_f1.rank(ascending=False, method="min").astype(int)
    return s.sort_values("mean_f1", ascending=False)


def tta_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows_, cls = [], []
    for s in SEEDS:
        t = pd.read_csv(R / "e7_tta" / f"seed{s}" / "tta_val.csv").set_index("crop").sort_index()
        old = pd.read_csv(OLD_LOGITS / "E7" / f"seed{s}" / "val_logits.csv").set_index("crop").loc[t.index]
        tim = json.loads((R / "e7_tta" / f"seed{s}" / "tta_timing.json").read_text())
        mo = EA.metrics(EA.cm_of(t.assign(pred=t.pred_orig)))
        mt = EA.metrics(EA.cm_of(t.assign(pred=t.pred_tta)))
        ok_o, ok_t = t.pred_orig == t.true, t.pred_tta == t.true
        rows_.append({"seed": s, "f1_orig": mo["macro_f1"], "f1_tta": mt["macro_f1"], "delta": mt["macro_f1"] - mo["macro_f1"],
                      "acc_orig": mo["accuracy"], "acc_tta": mt["accuracy"],
                      "max_abs_logit_diff_vs_saved": float(np.abs(t[[f"logit_orig_{c}" for c in C]].values
                                                                 - old[[f"logit_{c}" for c in C]].values).max()),
                      "wrong_to_right": int((~ok_o & ok_t).sum()), "right_to_wrong": int((ok_o & ~ok_t).sum()),
                      "pred_changed": int((t.pred_orig != t.pred_tta).sum()),
                      **{k: tim[k] for k in tim if k.endswith("ms_per_img_batch64") or k.endswith("ms_per_img_batch1")},
                      "gpu": tim["device"]})
        for c in C:
            cls.append({"seed": s, "class": c, "f1_orig": mo[f"{c}|f1"], "f1_tta": mt[f"{c}|f1"],
                        "delta": mt[f"{c}|f1"] - mo[f"{c}|f1"]})
    return pd.DataFrame(rows_), pd.DataFrame(cls)


def ema_compare() -> pd.DataFrame:
    out = []
    for s in SEEDS:
        h = pd.read_csv(R / "runs/E11" / f"seed{s}" / "ema_history.csv")
        h["seed"] = s
        h["ema_minus_regular"] = h.ema_val_macro_f1 - h.regular_val_macro_f1
        out.append(h)
    return pd.concat(out)


def plots(df: pd.DataFrame, err: pd.DataFrame, tta: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    exps = [e for e in EXPS if e in set(df.experiment)]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    for i, e in enumerate(exps):
        v = df[df.experiment == e].val_macro_f1
        col = "#2a9d6f" if e == "E7" else "#5f6b7a" if e == "E0" else "#d1495b" if e in ("E9", "E10", "E11") else "#9aa5b1"
        ax.bar(i, v.mean(), yerr=v.std(ddof=1), color=col, capsize=4)
        ax.scatter([i] * len(v), v, color="black", s=14, zorder=3)
    i = len(exps)
    ax.bar(i, tta.f1_tta.mean(), yerr=tta.f1_tta.std(ddof=1), color="white", edgecolor="#2a9d6f", hatch="//", capsize=4)
    ax.scatter([i] * 3, tta.f1_tta, color="black", s=14, zorder=3)
    for y, lab in ((0.58, "mục tiêu 0,58"), (0.60, "mục tiêu 0,60")):
        ax.axhline(y, color="#d1495b", ls=":", lw=1)
        ax.text(len(exps) + 0.6, y, lab, va="center", fontsize=8, color="#d1495b")
    ax.set_xticks(range(len(exps) + 1), exps + ["E7-TTA\n(2 forward)"])
    ax.set_ylim(0.48, 0.61)
    ax.set_ylabel("val Macro-F1 (mean ± SD, chấm = seed)")
    ax.set_title("LeNet-5 E0–E11 trên T4 (E9–E11 màu đỏ, E7 màu xanh)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "macro_f1_comparison.png", dpi=150)
    plt.close(fig)

    sel = ["E0", "E7", "E9", "E10", "E11"]
    fig, ax = plt.subplots(figsize=(11, 4))
    w = 0.16
    for j, e in enumerate(sel):
        r = df[df.experiment == e]
        ax.bar(np.arange(5) + (j - 2) * w, [r[f"f1_{c}"].mean() for c in C], w,
               yerr=[r[f"f1_{c}"].std(ddof=1) for c in C], capsize=2, label=e)
    ax.set_xticks(range(5), C)
    ax.set_ylabel("val F1 (mean ± SD)")
    ax.legend(frameon=False, ncol=5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "per_class_f1_comparison.png", dpi=150)
    plt.close(fig)

    g = err.groupby("experiment")[["caries_to_normal", "normal_to_caries", "deep_to_caries", "caries_to_deep"]].mean()
    g = g.loc[[e for e in EXPS if e in g.index]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    x = np.arange(len(g))
    for ax, (a, b, la, lb) in zip(axes, [("caries_to_normal", "normal_to_caries", "Caries → Normal", "Normal → Caries"),
                                          ("deep_to_caries", "caries_to_deep", "Deep → Caries", "Caries → Deep")]):
        ax.bar(x - 0.2, g[a], 0.4, label=la, color="#d1495b")
        ax.bar(x + 0.2, g[b], 0.4, label=lb, color="#2e86ab")
        ax.set_xticks(x, g.index)
        ax.legend(frameon=False)
        ax.set_ylabel("số crop sai (trung bình 3 seed)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "two_way_errors.png", dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    a = ap.parse_args()
    root = collect(a.data_dir)
    out = R / "report"
    out.mkdir(parents=True, exist_ok=True)
    pairs = [("E7", "E9"), ("E7", "E10"), ("E7", "E11"), ("E11reg", "E11"), ("E7", "E11reg"), ("E0", "E7")]
    res = EA.run_all(root, EXPS + ["E11reg"], out / "error_detail", pairs)
    allr = rows(res["runs"])
    main_r = allr[allr.experiment != "E11reg"]
    d = deltas(allr)
    summ = summary(main_r, d)
    side = summary(allr[allr.experiment.isin(["E11reg", "E11", "E7"])], d)
    tta, tta_cls = tta_table()
    ema = ema_compare()
    main_r.to_csv(out / "all_runs.csv", index=False)
    allr[allr.experiment == "E11reg"].to_csv(out / "e11_regular_runs.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    side.to_csv(out / "summary_e11_regular_vs_ema.csv", index=False)
    d.to_csv(out / "paired_deltas.csv", index=False)
    tta.to_csv(out / "e7_tta.csv", index=False)
    tta_cls.to_csv(out / "e7_tta_per_class.csv", index=False)
    ema.to_csv(out / "e11_ema_vs_regular_by_epoch.csv", index=False)
    pcs = res["met"].drop(columns="cm").melt(id_vars=["experiment", "seed"])
    pcs = pcs[pcs.variable.str.contains(r"\|")]
    pcs[["class", "metric"]] = pcs.variable.str.split("|", expand=True)
    pcs.pivot_table(index=["experiment", "seed", "class"], columns="metric", values="value").reset_index() \
        .to_csv(out / "per_class_metrics.csv", index=False)
    err = res["cn"].merge(res["per"].add_prefix("periapical_").rename(
        columns={"periapical_experiment": "experiment", "periapical_seed": "seed"}), on=["experiment", "seed"]) \
        .merge(res["deep"].drop(columns="caries_to_deep"), on=["experiment", "seed"])
    err.to_csv(out / "error_analysis.csv", index=False)
    plots(main_r, err, tta, out)
    pd.set_option("display.width", 250)
    print(summ[["rank", "experiment", "mean_f1", "sd_f1", "f1_seed42", "f1_seed43", "f1_seed44", "delta_vs_E7",
                "wins_vs_E7", "delta_vs_E0", "wins_vs_E0"]].round(4).to_string(index=False))
    print(side[["experiment", "mean_f1", "sd_f1", "delta_vs_E7", "wins_vs_E7"]].round(4).to_string(index=False))
    print(tta.round(4).to_string(index=False))
    print("max |log - reeval|:", round(float(allr.log_minus_reeval.abs().max()), 5))
    return 0


if __name__ == "__main__":
    sys.exit(main())
