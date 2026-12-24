"""Phân tích lỗi trên VAL từ val_logits.csv (chạy CPU, không cần GPU).

    python experiments/lenet_E4_E8/error_analysis.py --logits-root <dir có E*/seed*/val_logits.csv> --out <dir>

Mỗi lượt được ghép theo `crop` (đường dẫn duy nhất trong split.csv), không theo vị trí dòng.
Không chọn ngưỡng trên val: AUC chỉ đánh giá thứ tự xếp hạng.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CLASSES = ["Caries", "Deep Caries", "Periapical Lesion", "Impacted", "Normal"]
SHORT = {"Caries": "C", "Deep Caries": "D", "Periapical Lesion": "P", "Impacted": "I", "Normal": "N"}
SEEDS = [42, 43, 44]
VAL_SUPPORT = {"Caries": 335, "Deep Caries": 80, "Periapical Lesion": 24, "Impacted": 90, "Normal": 189}


def load_runs(root: Path, exps: list[str]) -> dict[tuple[str, int], pd.DataFrame]:
    runs, ref = {}, None
    for e in exps:
        for s in SEEDS:
            f = root / e / f"seed{s}" / "val_logits.csv"
            if not f.is_file():
                continue
            df = pd.read_csv(f).set_index("crop").sort_index()
            z = df[[f"logit_{c}" for c in CLASSES]].to_numpy()
            p = df[[f"prob_{c}" for c in CLASSES]].to_numpy()
            assert len(df) == 718 and df.index.is_unique, f
            assert np.isfinite(z).all() and np.allclose(p.sum(1), 1, atol=1e-5), f
            assert (np.array(CLASSES)[z.argmax(1)] == df.pred.to_numpy()).all(), f
            assert df.true.value_counts().to_dict() == VAL_SUPPORT, f
            if ref is None:
                ref = df.true
            assert df.index.equals(ref.index) and (df.true == ref).all(), f"{f}: nhãn/ID khác lượt khác"
            runs[(e, s)] = df
    return runs


def cm_of(df: pd.DataFrame) -> np.ndarray:
    cm = np.zeros((5, 5), int)
    for t, p in zip(df.true.map(CLASSES.index), df.pred.map(CLASSES.index)):
        cm[t, p] += 1
    return cm


def metrics(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(5), where=cm.sum(0) > 0)
    rec = tp / cm.sum(1)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(5), where=(prec + rec) > 0)
    out = {"macro_f1": f1.mean(), "accuracy": tp.sum() / cm.sum()}
    for i, c in enumerate(CLASSES):
        out.update({f"{c}|precision": prec[i], f"{c}|recall": rec[i], f"{c}|f1": f1[i],
                    f"{c}|support": int(cm[i].sum()), f"{c}|n_pred": int(cm[:, i].sum())})
    return out


def per_run_tables(runs: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    i = CLASSES.index
    met, cn, per, deep = [], [], [], []
    for (e, s), df in runs.items():
        cm = cm_of(df)
        m = metrics(cm)
        met.append({"experiment": e, "seed": s, **m, "cm": cm.tolist()})
        # Caries / Normal
        sub = df[df.true.isin(["Caries", "Normal"])]
        score = sub["logit_Caries"] - sub["logit_Normal"]  # = log p_C - log p_N
        auc = roc_auc_score((sub.true == "Caries").astype(int), score)
        C, N = i("Caries"), i("Normal")
        cn.append({
            "experiment": e, "seed": s, "caries_to_normal": cm[C, N], "caries_to_normal_rate": cm[C, N] / 335,
            "normal_to_caries": cm[N, C], "normal_to_caries_rate": cm[N, C] / 189,
            "both_directions": cm[C, N] + cm[N, C], "f1_caries": m["Caries|f1"], "f1_normal": m["Normal|f1"],
            "n_pred_caries": cm[:, C].sum(), "n_pred_normal": cm[:, N].sum(),
            "caries_to_deep": cm[C, i("Deep Caries")], "caries_to_periapical": cm[C, i("Periapical Lesion")],
            "caries_to_impacted": cm[C, i("Impacted")], "normal_to_deep": cm[N, i("Deep Caries")],
            "normal_to_periapical": cm[N, i("Periapical Lesion")], "normal_to_impacted": cm[N, i("Impacted")],
            "auc_caries_vs_normal_524": auc,
            "score_median_true_caries": score[sub.true == "Caries"].median(),
            "score_median_true_normal": score[sub.true == "Normal"].median(),
        })
        P = i("Periapical Lesion")
        per.append({"experiment": e, "seed": s, "tp": cm[P, P], "fp": cm[:, P].sum() - cm[P, P],
                    "fn": cm[P].sum() - cm[P, P], "precision": m["Periapical Lesion|precision"],
                    "recall": m["Periapical Lesion|recall"], "f1": m["Periapical Lesion|f1"],
                    "missed_to_caries": cm[P, C], "missed_to_deep": cm[P, i("Deep Caries")],
                    "missed_to_normal": cm[P, N]})
        D = i("Deep Caries")
        deep.append({"experiment": e, "seed": s, "deep_to_caries": cm[D, C], "caries_to_deep": cm[C, D],
                     "deep_recall_80": m["Deep Caries|recall"], "deep_precision": m["Deep Caries|precision"],
                     "deep_f1": m["Deep Caries|f1"], "deep_to_normal": cm[D, N],
                     "deep_to_periapical": cm[D, P]})
    return tuple(pd.DataFrame(x) for x in (met, cn, per, deep))


def paired(runs: dict, pairs: list[tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """So từng crop cùng seed: lỗi của A được B sửa, đúng ở A bị B làm sai, sai ở cả hai."""
    rows, by_group, changes = [], [], []
    for a, b in pairs:
        for s in SEEDS:
            if (a, s) not in runs or (b, s) not in runs:
                continue
            A, B = runs[(a, s)], runs[(b, s)]
            ok_a, ok_b = A.pred == A.true, B.pred == B.true
            for scope, mask in [("all", slice(None)), ("Caries", A.true == "Caries"),
                                ("Normal", A.true == "Normal"), ("Periapical Lesion", A.true == "Periapical Lesion"),
                                ("Deep Caries", A.true == "Deep Caries")]:
                oa, ob = ok_a[mask], ok_b[mask]
                rows.append({"a": a, "b": b, "seed": s, "scope": scope, "n": int(len(oa)),
                             "fixed_by_b": int((~oa & ob).sum()), "broken_by_b": int((oa & ~ob).sum()),
                             "wrong_both": int((~oa & ~ob).sum()), "right_both": int((oa & ob).sum())})
            for g, idx in A.groupby("group").groups.items():
                oa, ob = ok_a[idx], ok_b[idx]
                by_group.append({"a": a, "b": b, "seed": s, "group": g, "n": len(idx),
                                 "fixed_by_b": int((~oa & ob).sum()), "broken_by_b": int((oa & ~ob).sum()),
                                 "wrong_both": int((~oa & ~ob).sum())})
            diff = A.index[ok_a != ok_b]
            for crop in diff:
                changes.append({"a": a, "b": b, "seed": s, "crop": crop, "source_image": A.at[crop, "source_image"],
                                "group": A.at[crop, "group"], "true": A.at[crop, "true"],
                                "pred_a": A.at[crop, "pred"], "pred_b": B.at[crop, "pred"],
                                "change": "b_sửa_lỗi" if ok_b[crop] else "b_tạo_lỗi",
                                "p_true_a": A.at[crop, f"prob_{A.at[crop, 'true']}"],
                                "p_true_b": B.at[crop, f"prob_{B.at[crop, 'true']}"]})
    return pd.DataFrame(rows), pd.DataFrame(by_group), pd.DataFrame(changes)


def repeated(runs: dict, exps: list[str], conf: float = 0.6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(1) crop sai ở cả 3 seed của một cấu hình. (2) crop bị nhiều lượt đoán sai cùng một lớp với xác suất >= conf."""
    rep = []
    for e in exps:
        dfs = [runs[(e, s)] for s in SEEDS if (e, s) in runs]
        if len(dfs) < 3:
            continue
        wrong = np.all([d.pred != d.true for d in dfs], axis=0)
        for crop in dfs[0].index[wrong]:
            preds = [d.at[crop, "pred"] for d in dfs]
            rep.append({"experiment": e, "crop": crop, "source_image": dfs[0].at[crop, "source_image"],
                        "group": dfs[0].at[crop, "group"], "fdi": dfs[0].at[crop, "fdi"],
                        "true": dfs[0].at[crop, "true"], "preds_3_seeds": "|".join(preds),
                        "mean_p_true": float(np.mean([d.at[crop, f"prob_{d.at[crop, 'true']}"] for d in dfs])),
                        "mean_p_pred": float(np.mean([d.at[crop, f"prob_{d.at[crop, 'pred']}"] for d in dfs])),
                        "n_wrong": 3})
    ref = next(iter(runs.values()))
    shared = []
    for crop in ref.index:
        hits = {}
        for (e, s), d in runs.items():
            p = d.at[crop, "pred"]
            if p != d.at[crop, "true"] and d.at[crop, f"prob_{p}"] >= conf:
                hits.setdefault(p, []).append(f"{e}/s{s}")
        for p, who in hits.items():
            if len(who) >= len(runs) // 2:
                shared.append({"crop": crop, "source_image": ref.at[crop, "source_image"],
                               "group": ref.at[crop, "group"], "fdi": ref.at[crop, "fdi"],
                               "true": ref.at[crop, "true"], "wrong_pred": p, "n_runs": len(who),
                               "of_runs": len(runs), "runs": " ".join(who)})
    return pd.DataFrame(rep), pd.DataFrame(shared).sort_values("n_runs", ascending=False) if shared else pd.DataFrame()


def score_plot(runs: dict, exps: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(exps), figsize=(4.2 * len(exps), 3.4), sharey=True)
    bins = np.linspace(-8, 8, 41)
    for ax, e in zip(np.atleast_1d(axes), exps):
        for lab, col in (("Caries", "#d1495b"), ("Normal", "#2e86ab")):
            sc = np.concatenate([(d.logit_Caries - d.logit_Normal)[d.true == lab] for (x, _), d in runs.items() if x == e])
            ax.hist(np.clip(sc, -8, 8), bins=bins, alpha=0.55, color=col, label=f"thật {lab} (n={len(sc)})")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(e)
        ax.set_xlabel("score = z_Caries − z_Normal")
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Phân bố score Caries vs Normal (cộng 3 seed, val)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def mean_sd(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    g = df.groupby("experiment")[cols]
    out = g.mean().round(4).astype(str) + " ± " + g.std(ddof=1).round(4).astype(str)
    return out


def run_all(root: Path, exps: list[str], out: Path, pairs: list[tuple[str, str]]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root, exps)
    met, cn, per, deep = per_run_tables(runs)
    pr, pg, ch = paired(runs, pairs)
    rep, shared = repeated(runs, exps)
    met.drop(columns="cm").to_csv(out / "run_metrics.csv", index=False)
    cn.to_csv(out / "caries_normal.csv", index=False)
    per.to_csv(out / "periapical.csv", index=False)
    deep.to_csv(out / "deep_caries.csv", index=False)
    pr.to_csv(out / "paired_changes.csv", index=False)
    pg.to_csv(out / "paired_by_group.csv", index=False)
    ch.to_csv(out / "paired_crop_changes.csv", index=False)
    rep.to_csv(out / "repeated_errors.csv", index=False)
    shared.to_csv(out / "shared_high_conf_errors.csv", index=False)
    score_plot(runs, [e for e in exps if any(k[0] == e for k in runs)], out / "caries_normal_score_dist.png")
    return {"runs": runs, "met": met, "cn": cn, "per": per, "deep": deep, "pr": pr, "pg": pg, "ch": ch,
            "rep": rep, "shared": shared}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exps", nargs="+", default=["E0", "E1", "E2", "E3"])
    a = ap.parse_args()
    r = run_all(a.logits_root, a.exps, a.out, [("E0", "E3"), ("E2", "E3"), ("E0", "E2")])
    print(mean_sd(r["met"], ["macro_f1", "accuracy"]))
