"""Combine every evaluate.py run into one comparison table and charts (TV3).

Reads results/all_results.csv (one row per evaluate.py run; the latest row per run+split wins)
and, optionally, the history.csv of each training run for loss / Macro-F1 curves.

Writes to --output-dir:
- comparison.md / comparison.csv : models sorted by Macro-F1
- metrics_bar.png                : accuracy and Macro-F1 per model
- params_vs_f1.png               : model size vs Macro-F1 (bubble = latency)
- curves.png                     : train/val loss and val Macro-F1 per epoch (with --history)

Example:
    python compare_results.py --split val --history "outputs/*/history.csv"
"""

from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

COLUMNS = [
    ("run", "Run"),
    ("model", "Model"),
    ("split", "Split"),
    ("n", "N"),
    ("loss", "Loss"),
    ("accuracy", "Accuracy"),
    ("macro_f1", "Macro-F1"),
    ("weighted_f1", "Weighted-F1"),
    ("params", "Params"),
    ("latency_ms", "ms/img"),
    ("device", "Device"),
]


def load_rows(summary_csv: Path, split: str | None) -> list[dict[str, str]]:
    if not summary_csv.is_file():
        raise FileNotFoundError(f"{summary_csv} not found. Run evaluate.py first.")
    latest: dict[tuple[str, str], dict[str, str]] = {}
    with summary_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if split and row["split"] != split:
                continue
            latest[(row["run"], row["split"])] = row  # later rows overwrite earlier ones
    rows = sorted(latest.values(), key=lambda r: float(r["macro_f1"]), reverse=True)
    if not rows:
        raise ValueError(f"No rows for split={split!r} in {summary_csv}")
    return rows


def write_tables(rows: list[dict[str, str]], out_dir: Path) -> None:
    with (out_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([title for _, title in COLUMNS])
        writer.writerows([[r.get(key, "") for key, _ in COLUMNS] for r in rows])

    def fmt(key: str, value: str) -> str:
        if key == "params":
            return f"{int(value):,}"
        if key in ("accuracy", "macro_f1", "weighted_f1"):
            return f"{float(value):.3f}"
        return value

    lines = ["| " + " | ".join(t for _, t in COLUMNS) + " |",
             "|" + "---|" * len(COLUMNS)]
    for r in rows:
        lines.append("| " + " | ".join(fmt(k, r.get(k, "")) for k, _ in COLUMNS) + " |")
    devices = {r["device"] for r in rows}
    if len(devices) > 1:
        lines.append("")
        lines.append(f"> Lưu ý: thời gian suy luận đo trên nhiều thiết bị khác nhau ({', '.join(sorted(devices))}), "
                     "không so sánh trực tiếp được.")
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_bars(rows: list[dict[str, str]], path: Path) -> None:
    names = [r["run"] for r in rows]
    x = range(len(rows))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(rows) + 2), 4))
    acc = [float(r["accuracy"]) for r in rows]
    f1 = [float(r["macro_f1"]) for r in rows]
    b1 = ax.bar([i - width / 2 for i in x], acc, width, label="Accuracy", color="#9fb7d9")
    b2 = ax.bar([i + width / 2 for i in x], f1, width, label="Macro-F1", color="#1f5fa5")
    ax.bar_label(b1, fmt="%.2f", fontsize=8)
    ax.bar_label(b2, fmt="%.2f", fontsize=8)
    ax.set_xticks(list(x), names, rotation=20, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(f"Model comparison ({rows[0]['split']})")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_size(rows: list[dict[str, str]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    lat = [float(r["latency_ms"]) for r in rows]
    scale = 600 / max(max(lat), 1e-6)
    for i, (r, ms) in enumerate(zip(rows, lat)):
        params_m = int(r["params"]) / 1e6
        f1 = float(r["macro_f1"])
        ax.scatter(params_m, f1, s=40 + ms * scale, alpha=0.6, color="#1f5fa5")
        ax.annotate(f"{r['run']}\n{ms:.1f} ms", (params_m, f1), textcoords="offset points",
                    xytext=(8, 6 if i % 2 == 0 else -22), fontsize=8)
    ax.set_xscale("log")
    ax.margins(x=0.35, y=0.2)
    ax.set_xlabel("Parameters (millions, log scale)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Size vs Macro-F1 (bubble size = latency)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(history_files: list[Path], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, hist in enumerate(history_files):
        with hist.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        ep = [int(r["epoch"]) for r in rows]
        color = f"C{i % 10}"
        name = hist.parent.name
        axes[0].plot(ep, [float(r["train_loss"]) for r in rows], "--", color=color, alpha=0.7)
        axes[0].plot(ep, [float(r["val_loss"]) for r in rows], "-", color=color, label=name)
        axes[1].plot(ep, [float(r["val_macro_f1"]) for r in rows], "-", color=color, label=name)
    axes[0].set_title("Loss (dashed = train, solid = val)")
    axes[1].set_title("Val Macro-F1")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary-csv", default="results/all_results.csv")
    p.add_argument("--split", default="val", help="Only rows of this split ('' = all splits).")
    p.add_argument("--history", nargs="*", default=[],
                   help="history.csv files or glob patterns, e.g. 'outputs/*/history.csv'.")
    p.add_argument("--output-dir", default="results/comparison")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(Path(args.summary_csv), args.split or None)
    write_tables(rows, out_dir)
    plot_bars(rows, out_dir / "metrics_bar.png")
    plot_size(rows, out_dir / "params_vs_f1.png")

    history = sorted({Path(f) for pattern in args.history for f in glob.glob(pattern)})
    if history:
        plot_curves(history, out_dir / "curves.png")

    print((out_dir / "comparison.md").read_text(encoding="utf-8"))
    print(f"Saved table and charts to {out_dir} ({len(rows)} run(s), {len(history)} history file(s)).")


if __name__ == "__main__":
    main()
