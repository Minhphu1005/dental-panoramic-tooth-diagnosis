"""Shared evaluation for DENTEX tooth classification (TV3).

For one checkpoint (best.pt from train.py) on one split, writes to --output-dir:
- metrics.json: loss, accuracy, Macro-F1, weighted-F1, per-class precision/recall/F1,
  confusion matrix, parameter count, inference latency per image
- confusion_matrix.png, per_class.csv, predictions.csv (for error analysis)
- gradcam/*.png when --gradcam N is given (misclassified samples first)
and appends one row to --summary-csv so all models end up in one comparison table.

Examples:
    python evaluate.py --self-test
    python evaluate.py --ckpt outputs/cls5_mobilenetv2/best.pt --data-dir data/cls5
    python evaluate.py --ckpt outputs/cls5_mobilenetv2/best.pt --gradcam 16
    python evaluate.py --ckpt outputs/cls5_mobilenetv2/best.pt --split test --final-test
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import train as T
from models import build_model


# ----------------------------------------------------------------------------- model & data

def load_checkpoint_model(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model recorded in a train.py checkpoint and load its weights."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = T._load_torch_checkpoint(ckpt_path, map_location="cpu")
    # Weights come from the checkpoint, so never download pretrained weights here.
    kwargs = {**ckpt.get("model_kwargs", {}), "pretrained": False}
    model = build_model(
        ckpt["model_name"],
        num_classes=ckpt["num_classes"],
        in_channels=ckpt["in_channels"],
        **kwargs,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), ckpt


def build_eval_dataset(args: argparse.Namespace, ckpt: dict[str, Any]) -> tuple[Dataset, list[str]]:
    """Return the evaluation dataset (same preprocessing as training, no augmentation)."""
    if args.synthetic:
        ds = T.SyntheticToothDataset(
            num_samples=64,
            num_classes=ckpt["num_classes"],
            img_size=ckpt["img_size"],
            in_channels=ckpt["in_channels"],
            seed=args.seed + 1,
        )
        return ds, [f"synthetic_{i:03d}" for i in range(len(ds))]

    data_dir = Path(args.data_dir or ckpt.get("args", {}).get("data_dir", "data/cls5"))
    csv_path = Path(args.csv_path) if args.csv_path else data_dir / "split.csv"
    splits, class_names = T.load_split_metadata(
        csv_path=csv_path,
        data_dir=data_dir,
        task=ckpt["task"],
        num_classes_override=ckpt["num_classes"],
    )
    if class_names != list(ckpt["class_names"]):
        raise ValueError(
            f"Class names in {csv_path} {class_names} differ from the checkpoint "
            f"{ckpt['class_names']}. Evaluate with the same data the model was trained on."
        )
    samples = splits[args.split]
    if not samples:
        raise ValueError(f"No '{args.split}' samples in {csv_path}")
    transform = T.build_image_transform(
        img_size=ckpt["img_size"],
        in_channels=ckpt["in_channels"],
        norm_mode=ckpt["norm_mode"],
        is_train=False,
        use_augment=False,
    )
    return T.SplitCSVDataset(samples, transform), [str(p) for p, _ in samples]


# ----------------------------------------------------------------------------- metrics

def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """cm[i, j] = number of samples of true class i predicted as class j."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def metrics_from_cm(cm: np.ndarray) -> dict[str, Any]:
    """Accuracy, per-class P/R/F1, Macro-F1 (main metric) and support-weighted F1."""
    m = T.compute_metrics_from_cm(cm)
    support = cm.sum(axis=1)
    m["weighted_f1"] = (
        float(np.average(m["per_class_f1"], weights=support)) if support.sum() > 0 else 0.0
    )
    m["support"] = support.tolist()
    return m


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    """Return softmax probabilities (N, K), true labels (N,), and mean cross-entropy loss."""
    probs, targets, loss_sum = [], [], 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += float(F.cross_entropy(logits, labels, reduction="sum"))
        probs.append(logits.softmax(dim=1).cpu())
        targets.append(labels.cpu())
    y_true = torch.cat(targets).numpy()
    return torch.cat(probs).numpy(), y_true, loss_sum / max(len(y_true), 1)


@torch.no_grad()
def measure_latency_ms(model: nn.Module, sample: torch.Tensor, device: torch.device,
                       runs: int = 50, warmup: int = 10) -> float:
    """Mean forward time for one image (batch size 1), after warm-up."""
    x = sample.unsqueeze(0).to(device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        model(x)
    sync()  # GPU runs asynchronously: wait before starting the clock
    start = time.perf_counter()
    for _ in range(runs):
        model(x)
    sync()
    return (time.perf_counter() - start) / runs * 1000.0


# ----------------------------------------------------------------------------- Grad-CAM

# Last feature maps before global pooling, i.e. what the classifier actually sees.
# The last Conv2d is not enough: in DenseNet it outputs only 32 of the 1024 channels.
CAM_LAYERS = {
    "mobilenet": "features.18",
    "resnet": "layer4",
    "densenet": "features.norm5",
}


def default_cam_layer(model: nn.Module, model_name: str) -> str:
    """Default Grad-CAM target layer; falls back to the last Conv2d for other models (LeNet)."""
    for prefix, layer in CAM_LAYERS.items():
        if model_name.startswith(prefix):
            return layer
    return find_last_conv(model)


def find_last_conv(model: nn.Module) -> str:
    """Name of the last nn.Conv2d module."""
    name = None
    for n, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            name = n
    if name is None:
        raise ValueError("Model has no nn.Conv2d layer for Grad-CAM.")
    return name


def grad_cam(model: nn.Module, x: torch.Tensor, layer_name: str,
             class_idx: int | None = None) -> tuple[np.ndarray, int]:
    """Grad-CAM heatmap in [0, 1] with the input's H x W, for one image x of shape (1, C, H, W).

    1. Keep the target layer's feature maps A_k.
    2. Gradient of the class score w.r.t. A_k, averaged over space -> weight alpha_k.
    3. heatmap = ReLU(sum_k alpha_k * A_k), upsampled to the input size.
    """
    layer = dict(model.named_modules())[layer_name]
    store: dict[str, torch.Tensor] = {}
    handle = layer.register_forward_hook(lambda _m, _i, out: store.__setitem__("act", out))
    try:
        with torch.enable_grad():
            logits = model(x)
            idx = int(logits.argmax(dim=1)) if class_idx is None else class_idx
            grads = torch.autograd.grad(logits[0, idx], store["act"])[0]
    finally:
        handle.remove()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"].detach()).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    peak = float(cam.max())
    return (cam / peak if peak > 0 else cam).cpu().numpy(), idx


def save_gradcams(model: nn.Module, dataset: Dataset, ids: list[str], y_true: np.ndarray,
                  probs: np.ndarray, class_names: list[str], layer_name: str,
                  count: int, out_dir: Path, device: torch.device) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    y_pred = probs.argmax(axis=1)
    wrong = [i for i in range(len(y_true)) if y_pred[i] != y_true[i]]
    right = [i for i in range(len(y_true)) if y_pred[i] == y_true[i]]
    chosen = (wrong + right)[:count]

    for rank, i in enumerate(chosen):
        x = dataset[i][0].unsqueeze(0).to(device)
        cam, pred = grad_cam(model, x, layer_name)
        img = x[0, 0].detach().cpu().numpy()
        img = (img - img.min()) / max(float(img.max() - img.min()), 1e-8)

        fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
        axes[0].imshow(img, cmap="gray")
        axes[0].set_title("Input")
        axes[1].imshow(img, cmap="gray")
        axes[1].imshow(cam, cmap="jet", alpha=0.45)
        axes[1].set_title("Grad-CAM")
        for ax in axes:
            ax.axis("off")
        true_name, pred_name = class_names[y_true[i]], class_names[pred]
        fig.suptitle(f"true: {true_name} | pred: {pred_name} ({probs[i, pred]:.0%})", fontsize=10)
        fig.tight_layout()
        tag = "ok" if pred == y_true[i] else "wrong"
        fname = f"{rank:03d}_{tag}_true-{true_name}_pred-{pred_name}.png".replace(" ", "")
        fig.savefig(out_dir / fname, dpi=120)
        plt.close(fig)
    return len(chosen)


# ----------------------------------------------------------------------------- outputs

def save_confusion_png(cm: np.ndarray, class_names: list[str], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = len(class_names)
    row_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.3 * k + 2, 1.1 * k + 2))
    ax.imshow(row_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(k), class_names, rotation=35, ha="right")
    ax.set_yticks(range(k), class_names)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{cm[i, j]}\n{row_norm[i, j]:.0%}", ha="center", va="center",
                    fontsize=9, color="white" if row_norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def append_summary(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


# ----------------------------------------------------------------------------- self-test

def run_self_test() -> None:
    """Checklist TV3.3: metric code must match a hand-computed example (10 samples, 3 classes).

    y_true = 0 0 0 0 1 1 1 2 2 2
    y_pred = 0 0 1 2 1 1 0 2 2 1
    cm = [[2,1,1],[1,2,0],[0,1,2]], accuracy = 6/10
    precision = 2/3, 2/4, 2/3   recall = 2/4, 2/3, 2/3
    F1 = 4/7, 4/7, 2/3          Macro-F1 = 38/63, weighted-F1 = 0.6
    """
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 0, 1, 2, 1, 1, 0, 2, 2, 1])
    cm = confusion_matrix(y_true, y_pred, 3)
    assert cm.tolist() == [[2, 1, 1], [1, 2, 0], [0, 1, 2]], cm
    m = metrics_from_cm(cm)
    close = lambda a, b: np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
    close(m["accuracy"], 0.6)
    close(m["per_class_precision"], [2 / 3, 1 / 2, 2 / 3])
    close(m["per_class_recall"], [1 / 2, 2 / 3, 2 / 3])
    close(m["per_class_f1"], [4 / 7, 4 / 7, 2 / 3])
    close(m["macro_f1"], 38 / 63)
    close(m["weighted_f1"], 0.6)

    try:
        from sklearn.metrics import f1_score
        close(m["macro_f1"], f1_score(y_true, y_pred, average="macro"))
        close(m["weighted_f1"], f1_score(y_true, y_pred, average="weighted"))
        print("[self-test] also matches sklearn.metrics.f1_score")
    except ImportError:
        pass
    print(f"[self-test] PASSED: accuracy=0.600, Macro-F1={38 / 63:.4f}, weighted-F1=0.600")


# ----------------------------------------------------------------------------- main

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a train.py checkpoint on DENTEX tooth crops.")
    p.add_argument("--ckpt", type=str, help="Path to best.pt (or last.pt).")
    p.add_argument("--data-dir", type=str, default=None, help="Dataset root (default: the one used in training).")
    p.add_argument("--csv-path", type=str, default=None, help="Explicit split.csv path.")
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--final-test", action="store_true",
                   help="Required with --split test: the test set is evaluated only once, at the very end.")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Default: results/<checkpoint folder name>/<split>")
    p.add_argument("--summary-csv", type=str, default="results/all_results.csv",
                   help="Comparison table; one row is appended per run.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--gradcam", type=int, default=0, help="Save Grad-CAM for N samples (wrong ones first).")
    p.add_argument("--cam-layer", type=str, default=None, help="Grad-CAM layer name (default: last feature maps before pooling).")
    p.add_argument("--latency-runs", type=int, default=50)
    p.add_argument("--synthetic", action="store_true", help="Evaluate on synthetic data (pipeline check only).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--self-test", action="store_true", help="Check metric formulas on a hand-computed example.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    if not args.ckpt:
        raise SystemExit("--ckpt is required (or use --self-test).")
    if args.split == "test" and not args.final_test:
        raise SystemExit(
            "Refusing to evaluate on the test split without --final-test. "
            "Choose models and settings on val; run test only once at the end."
        )

    T.seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    model, ckpt = load_checkpoint_model(ckpt_path, device)
    class_names = list(ckpt["class_names"])
    split_label = "synthetic" if args.synthetic else args.split

    dataset, ids = build_eval_dataset(args, ckpt)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0 if args.synthetic else args.num_workers,
                        pin_memory=device.type == "cuda")

    probs, y_true, loss = predict(model, loader, device)
    y_pred = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, len(class_names))
    metrics = metrics_from_cm(cm)
    total_params, _ = T.count_parameters(model)
    latency = measure_latency_ms(model, dataset[0][0], device, runs=args.latency_runs)

    run_name = ckpt_path.parent.name or ckpt["model_name"]
    out_dir = Path(args.output_dir) if args.output_dir else Path("results") / run_name / split_label
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "run": run_name,
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": ckpt.get("epoch"),
        "model": ckpt["model_name"],
        "task": ckpt["task"],
        "split": split_label,
        "num_samples": int(len(y_true)),
        "class_names": class_names,
        "loss": loss,
        **metrics,
        "confusion_matrix": cm.tolist(),
        "num_params": total_params,
        "latency_ms_per_image": latency,
        "device": str(device),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    write_csv(out_dir / "per_class.csv", ["class", "precision", "recall", "f1", "support"], [
        [n, f"{p:.4f}", f"{r:.4f}", f"{f1:.4f}", s] for n, p, r, f1, s in zip(
            class_names, metrics["per_class_precision"], metrics["per_class_recall"],
            metrics["per_class_f1"], metrics["support"])
    ])
    write_csv(out_dir / "predictions.csv",
              ["id", "true", "pred", "correct", *[f"p_{n}" for n in class_names]],
              [[ids[i], class_names[y_true[i]], class_names[y_pred[i]], int(y_true[i] == y_pred[i]),
                *[f"{v:.4f}" for v in probs[i]]] for i in range(len(y_true))])
    save_confusion_png(cm, class_names, out_dir / "confusion_matrix.png",
                       f"{run_name} ({split_label}) Macro-F1={metrics['macro_f1']:.3f}")

    if args.gradcam > 0:
        layer = args.cam_layer or default_cam_layer(model, ckpt["model_name"])
        n = save_gradcams(model, dataset, ids, y_true, probs, class_names, layer,
                          args.gradcam, out_dir / "gradcam", device)
        print(f"[gradcam] {n} image(s) from layer '{layer}' -> {out_dir / 'gradcam'}")

    append_summary(Path(args.summary_csv), {
        "run": run_name,
        "model": ckpt["model_name"],
        "task": ckpt["task"],
        "split": split_label,
        "epoch": ckpt.get("epoch"),
        "n": int(len(y_true)),
        "loss": f"{loss:.4f}",
        "accuracy": f"{metrics['accuracy']:.4f}",
        "macro_f1": f"{metrics['macro_f1']:.4f}",
        "weighted_f1": f"{metrics['weighted_f1']:.4f}",
        "params": total_params,
        "latency_ms": f"{latency:.2f}",
        "device": str(device),
    })

    print(f"[eval] {run_name} | split={split_label} | n={len(y_true)} | loss={loss:.4f} | "
          f"acc={metrics['accuracy']:.4f} | macro_f1={metrics['macro_f1']:.4f} | "
          f"params={total_params:,} | {latency:.2f} ms/img on {device}")
    for n, p, r, f1, s in zip(class_names, metrics["per_class_precision"], metrics["per_class_recall"],
                              metrics["per_class_f1"], metrics["support"]):
        print(f"  {n:<20} P={p:.3f} R={r:.3f} F1={f1:.3f} n={s}")
    print(f"[eval] Saved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
