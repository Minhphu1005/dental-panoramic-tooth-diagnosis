"""Shared training pipeline for DENTEX tooth classification.

Supports:
- Reading standardized ``split.csv`` with panoramic-level data leakage check
- Train-only augmentation (horizontal flip, +-10 deg rotation, brightness/contrast)
- Inverse-frequency class-weighted CrossEntropyLoss (toggleable via --no-class-weight)
- AdamW + CosineAnnealingLR + optional CUDA AMP (--amp)
- Validation Macro-F1 tracking, best/last checkpointing, early stopping, CSV/JSON logging
- Seamless --resume (Colab disconnect recovery) and --init-from (T3 pretrain -> fine-tune)
- Self-check modes: --overfit-test (32 fixed samples -> loss ~0) and --synthetic
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from models import build_model, list_models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
GRAYSCALE_MEAN = (0.5,)
GRAYSCALE_STD = (0.5,)

DEFAULT_TASK_CLASSES: dict[str, list[str]] = {
    "cls5": ["Caries", "Deep Caries", "Periapical Lesion", "Impacted", "Normal"],
    "cls4": ["Caries", "Deep Caries", "Periapical Lesion", "Impacted"],
    "tooth4": ["Incisor", "Canine", "Premolar", "Molar"],
}

SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
}


def seed_everything(seed: int) -> None:
    """Fix all random seeds for reproducible splits, initialization, and augmentation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_task_name(task: str) -> str:
    key = task.strip().lower()
    return "tooth4" if key == "tooth" else key


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def build_image_transform(
    img_size: int,
    in_channels: int,
    norm_mode: str,
    is_train: bool,
    use_augment: bool,
) -> transforms.Compose:
    """Construct deterministic val/test transform or augmented train transform."""
    ops: list[Any] = [
        transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BILINEAR),
    ]
    if is_train and use_augment:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(
                    degrees=10.0,
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
            ]
        )
    ops.append(transforms.ToTensor())  # (1, H, W) in [0.0, 1.0]

    if in_channels == 3:
        ops.append(transforms.Lambda(lambda t: t.repeat(3, 1, 1)))
        mean = IMAGENET_MEAN if norm_mode == "imagenet" else (0.5, 0.5, 0.5)
        std = IMAGENET_STD if norm_mode == "imagenet" else (0.5, 0.5, 0.5)
        ops.append(transforms.Normalize(mean=mean, std=std))
    elif in_channels == 1:
        ops.append(transforms.Normalize(mean=GRAYSCALE_MEAN, std=GRAYSCALE_STD))
    else:
        raise ValueError(f"Unsupported in_channels={in_channels}; expected 1 or 3.")

    return transforms.Compose(ops)


def _find_column(fieldnames: list[str], candidates: tuple[str, ...], kind: str) -> str:
    lower_map = {name.strip().lower(): name for name in fieldnames}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    raise ValueError(
        f"Could not find {kind} column in split.csv. "
        f"Expected one of {candidates}, found columns: {fieldnames}"
    )


def _find_optional_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {name.strip().lower(): name for name in fieldnames}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def load_split_metadata(
    csv_path: Path,
    data_dir: Path,
    task: str,
    num_classes_override: int | None = None,
    check_leakage: bool = True,
) -> tuple[dict[str, list[tuple[Path, int]]], list[str]]:
    """Parse split.csv, verify no panoramic image leakage across splits, and map labels."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"split.csv not found at: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header in {csv_path}")
        fieldnames = list(reader.fieldnames)
        path_col = _find_column(
            fieldnames,
            ("path", "filepath", "crop_path", "image_path", "file"),
            "image path",
        )
        label_col = _find_column(
            fieldnames,
            ("label", "class_id", "target", "category"),
            "label",
        )
        split_col = _find_column(
            fieldnames,
            ("split", "subset", "set"),
            "split",
        )
        source_col = _find_optional_column(
            fieldnames,
            ("source_image", "image_id", "panoramic_id", "orig_image", "parent_image"),
        )
        label_name_col = _find_optional_column(
            fieldnames,
            ("label_name", "class_name", "category_name"),
        )

        raw_rows = list(reader)

    if not raw_rows:
        raise ValueError(f"No rows found in {csv_path}")

    # Determine whether labels are integer IDs or string class names.
    raw_labels = [row[label_col].strip() for row in raw_rows]
    all_int = True
    for val in raw_labels:
        try:
            int(val)
        except ValueError:
            all_int = False
            break

    default_names = DEFAULT_TASK_CLASSES.get(task, [])
    if all_int:
        int_labels = [int(v) for v in raw_labels]
        inferred_k = max(int_labels) + 1
        num_classes = num_classes_override or max(inferred_k, len(default_names) or inferred_k)
        if min(int_labels) < 0 or max(int_labels) >= num_classes:
            raise ValueError(
                f"Integer labels must be in [0, {num_classes - 1}], "
                f"got range [{min(int_labels)}, {max(int_labels)}]."
            )
        if len(default_names) == num_classes:
            class_names = list(default_names)
        else:
            class_names = [f"class_{i}" for i in range(num_classes)]
        if label_name_col:
            for row, idx in zip(raw_rows, int_labels):
                cname = row[label_name_col].strip()
                if cname:
                    class_names[idx] = cname
        mapped_labels = int_labels
    else:
        unique_raw = sorted(set(raw_labels))
        lower_to_default = {name.lower(): i for i, name in enumerate(default_names)}
        if default_names and all(lbl.lower() in lower_to_default for lbl in unique_raw):
            class_names = list(default_names)
            label_to_idx = {name.lower(): i for i, name in enumerate(class_names)}
            mapped_labels = [label_to_idx[lbl.lower()] for lbl in raw_labels]
        else:
            class_names = unique_raw
            if num_classes_override and num_classes_override != len(class_names):
                raise ValueError(
                    f"--num-classes={num_classes_override} does not match "
                    f"unique string labels in CSV ({len(class_names)}: {class_names})."
                )
            label_to_idx = {name: i for i, name in enumerate(class_names)}
            mapped_labels = [label_to_idx[lbl] for lbl in raw_labels]

    splits: dict[str, list[tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    sources_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for row_idx, (row, target) in enumerate(zip(raw_rows, mapped_labels), start=2):
        raw_split = row[split_col].strip().lower()
        if raw_split not in SPLIT_ALIASES:
            raise ValueError(
                f"Unknown split '{row[split_col]}' at CSV line {row_idx}. "
                f"Expected train / val / test."
            )
        norm_split = SPLIT_ALIASES[raw_split]

        rel_or_abs = Path(row[path_col].strip())
        if rel_or_abs.is_absolute():
            resolved = rel_or_abs
        else:
            candidate = data_dir / rel_or_abs
            resolved = candidate if candidate.exists() else (csv_path.parent / rel_or_abs)

        splits[norm_split].append((resolved, target))
        if source_col:
            src_val = row[source_col].strip()
            if src_val:
                sources_by_split[norm_split].add(src_val)

    if check_leakage and source_col:
        for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = sources_by_split[s1] & sources_by_split[s2]
            if overlap:
                examples = sorted(overlap)[:5]
                raise ValueError(
                    f"Data leakage detected! {len(overlap)} panoramic source image(s) "
                    f"appear in both '{s1}' and '{s2}' splits (e.g. {examples})."
                )

    return splits, class_names


class SplitCSVDataset(Dataset):
    """Grayscale tooth-crop dataset backed by parsed split.csv records."""

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        transform: transforms.Compose,
    ) -> None:
        if not samples:
            raise ValueError("SplitCSVDataset received an empty sample list.")
        self.samples = samples
        self.targets = [label for _, label in samples]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        with Image.open(img_path) as img:
            gray = img.convert("L")
            tensor = self.transform(gray)
        return tensor, label


class SyntheticToothDataset(Dataset):
    """Deterministic synthetic dataset for --synthetic and --overfit-test verification."""

    def __init__(
        self,
        num_samples: int,
        num_classes: int,
        img_size: int,
        in_channels: int,
        seed: int = 42,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.targets = [i % num_classes for i in range(num_samples)]
        self.images = torch.empty((num_samples, in_channels, img_size, img_size), dtype=torch.float32)

        yy = torch.linspace(-1.0, 1.0, steps=img_size).view(1, img_size, 1)
        xx = torch.linspace(-1.0, 1.0, steps=img_size).view(1, 1, img_size)

        for idx, cls_id in enumerate(self.targets):
            angle = (cls_id + 1) * (np.pi / (num_classes + 1))
            cx = 0.45 * float(np.cos(angle))
            cy = 0.45 * float(np.sin(angle))
            blob = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (0.08 + 0.02 * cls_id))
            noise = 0.25 * torch.randn((1, img_size, img_size), generator=gen)
            sample = (blob + noise).clamp(-1.0, 1.0)
            if in_channels == 3:
                sample = sample.repeat(3, 1, 1)
            self.images[idx] = sample

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.images[index], self.targets[index]


def compute_class_weights(targets: list[int], num_classes: int) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights: w_c = N / (K * count_c)."""
    counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=num_classes)
    present = counts > 0
    weights = np.ones(num_classes, dtype=np.float32)
    total = float(counts.sum())
    num_present = float(present.sum())
    if total > 0 and num_present > 0:
        weights[present] = total / (num_present * counts[present].astype(np.float32))
        # Normalize mean weight of present classes to 1.0 for stable loss magnitude.
        weights[present] /= weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)


def compute_metrics_from_cm(cm: np.ndarray) -> dict[str, Any]:
    """Compute accuracy, per-class precision/recall/F1, and Macro-F1 from confusion matrix."""
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp

    precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1.0), 0.0)
    recall = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1.0), 0.0)
    f1 = np.where(
        precision + recall > 0,
        2.0 * precision * recall / np.maximum(precision + recall, 1e-12),
        0.0,
    )

    total = int(cm.sum())
    accuracy = float(tp.sum() / max(total, 1))
    macro_f1 = float(np.mean(f1)) if len(f1) > 0 else 0.0

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
    }


def _load_torch_checkpoint(path: Path, map_location: torch.device | str = "cpu") -> dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_pretrained_backbone(model: nn.Module, ckpt_path: Path) -> None:
    """Load matching layers from a pretrain checkpoint (e.g., T3 tooth4 -> cls5)."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"--init-from checkpoint not found: {ckpt_path}")

    raw = _load_torch_checkpoint(ckpt_path, map_location="cpu")
    source_state = raw.get("model_state_dict", raw)
    if not isinstance(source_state, dict):
        raise ValueError(f"Unexpected checkpoint format in {ckpt_path}")

    target_state = model.state_dict()
    matched: dict[str, torch.Tensor] = {}
    skipped: list[str] = []

    for key, tensor in source_state.items():
        clean_key = key[7:] if key.startswith("module.") and key not in target_state else key
        if clean_key in target_state and target_state[clean_key].shape == tensor.shape:
            matched[clean_key] = tensor
        else:
            skipped.append(key)

    if not matched:
        raise RuntimeError(
            f"No matching parameter shapes found when loading --init-from {ckpt_path}."
        )

    model.load_state_dict(matched, strict=False)
    print(
        f"[init-from] Loaded {len(matched)}/{len(target_state)} tensors from {ckpt_path}. "
        f"Skipped {len(skipped)} mismatched tensor(s): {skipped[:6]}"
    )


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: Any | None = None,
    use_amp: bool = False,
) -> tuple[float, dict[str, Any], np.ndarray]:
    """Run one training epoch (if optimizer is provided) or evaluation epoch."""
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_samples = 0
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    grad_ctx = torch.enable_grad() if is_train else torch.no_grad()
    with grad_ctx:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = int(targets.size(0))
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1)
            y_true = targets.detach().cpu().numpy()
            y_pred = preds.detach().cpu().numpy()
            np.add.at(cm, (y_true, y_pred), 1)

    avg_loss = total_loss / max(total_samples, 1)
    metrics = compute_metrics_from_cm(cm)
    return avg_loss, metrics, cm


def run_overfit_sanity_test(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    steps: int,
    lr: float,
    seed: int,
) -> None:
    """Checklist TV2.3 sanity test: overfit 32 fixed samples until training loss approaches 0."""
    seed_everything(seed)
    subset_size = min(32, len(dataset))
    subset = Subset(dataset, list(range(subset_size)))
    loader = DataLoader(subset, batch_size=subset_size, shuffle=False, num_workers=0)
    images, targets = next(iter(loader))
    images = images.to(device)
    targets = targets.to(device)

    # Disable dropout modules during the deterministic 32-sample overfit check
    # while keeping BatchNorm in training mode.
    model.train()
    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout2d)):
            mod.p = 0.0

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    print(
        f"[overfit-test] Overfitting {subset_size} fixed samples for {steps} steps "
        f"on {device} (lr={lr})..."
    )
    initial_loss = 0.0
    final_loss = 0.0
    final_acc = 0.0

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        loss_val = float(loss.item())
        acc_val = float((logits.argmax(dim=1) == targets).float().mean().item())
        if step == 1:
            initial_loss = loss_val
        final_loss = loss_val
        final_acc = acc_val

        if step == 1 or step % 20 == 0 or step == steps:
            print(f"  step {step:03d}/{steps:03d} | loss={loss_val:.5f} | acc={acc_val * 100:.1f}%")

    if final_loss >= 0.05 or final_acc < 0.99:
        raise RuntimeError(
            f"Overfit sanity test FAILED: initial_loss={initial_loss:.4f} -> "
            f"final_loss={final_loss:.4f} (expected < 0.05), final_acc={final_acc * 100:.1f}%."
        )
    print(
        f"[overfit-test] PASSED: loss dropped {initial_loss:.4f} -> {final_loss:.5f}, "
        f"acc={final_acc * 100:.1f}%."
    )


def _write_history_csv(history_path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "epoch",
        "lr",
        "train_loss",
        "train_acc",
        "train_macro_f1",
        "val_loss",
        "val_acc",
        "val_macro_f1",
        "elapsed_sec",
    ]
    with history_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CNN models on DENTEX tooth crops (cls5 / tooth4)."
    )
    parser.add_argument("--list-models", action="store_true", help="List registered models and exit.")
    parser.add_argument("--model", type=str, default="resnet18", help="Registered model name.")
    parser.add_argument(
        "--task",
        type=str,
        default="cls5",
        choices=["cls5", "cls4", "tooth4", "tooth"],
        help="Classification task: cls5 (5-class disease+normal) or tooth4 (4 tooth groups).",
    )
    parser.add_argument("--num-classes", type=int, default=None, help="Override class count.")
    parser.add_argument("--data-dir", type=str, default="data/cls5", help="Dataset root folder.")
    parser.add_argument("--csv-path", type=str, default=None, help="Explicit path to split.csv.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for checkpoints/logs.")
    parser.add_argument("--img-size", type=int, default=224, help="Input square crop resolution.")
    parser.add_argument("--in-channels", type=int, default=1, choices=[1, 3], help="Input channels.")
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Use ImageNet pretrained weights (automatically switches to 3-channel ImageNet norm).",
    )

    parser.add_argument("--epochs", type=int, default=50, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate.")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="Minimum cosine learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early stopping patience (epochs without val Macro-F1 improvement).",
    )
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision on CUDA.")

    parser.add_argument(
        "--no-class-weight",
        action="store_true",
        help="Disable inverse-frequency class weights in CrossEntropyLoss.",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable training data augmentation.",
    )
    parser.add_argument(
        "--allow-leakage",
        action="store_true",
        help="Bypass source_image overlap check across splits (not recommended).",
    )

    parser.add_argument("--resume", type=str, default=None, help="Path to last.pt to resume training.")
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Path to pretrained checkpoint (e.g. tooth4 best.pt) to initialize backbone weights.",
    )

    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic synthetic data to verify training loop without real images.",
    )
    parser.add_argument(
        "--overfit-test",
        action="store_true",
        help="Run 32-sample overfit sanity check (Checklist TV2.3) and exit.",
    )
    parser.add_argument(
        "--overfit-steps",
        type=int,
        default=100,
        help="Number of gradient steps for --overfit-test.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.list_models:
        print("Registered models:", ", ".join(list_models()))
        return 0

    if args.resume and args.init_from:
        raise ValueError("Cannot use --resume and --init-from at the same time.")

    task = normalize_task_name(args.task)
    seed_everything(args.seed)

    in_channels = 3 if args.pretrained else args.in_channels
    norm_mode = "imagenet" if args.pretrained else "grayscale_0.5"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    data_dir = Path(args.data_dir)
    csv_path = Path(args.csv_path) if args.csv_path else (data_dir / "split.csv")

    # Prepare dataset splits (real split.csv if available and not --synthetic, else synthetic).
    use_synthetic = args.synthetic or (args.overfit_test and not csv_path.is_file())
    if use_synthetic:
        default_names = DEFAULT_TASK_CLASSES.get(task, [f"class_{i}" for i in range(5)])
        num_classes = args.num_classes or len(default_names)
        class_names = (
            list(default_names)
            if len(default_names) == num_classes
            else [f"class_{i}" for i in range(num_classes)]
        )
        train_dataset: Dataset = SyntheticToothDataset(
            num_samples=128 if not args.overfit_test else 32,
            num_classes=num_classes,
            img_size=args.img_size,
            in_channels=in_channels,
            seed=args.seed,
        )
        val_dataset: Dataset = SyntheticToothDataset(
            num_samples=64,
            num_classes=num_classes,
            img_size=args.img_size,
            in_channels=in_channels,
            seed=args.seed + 1,
        )
        train_targets = list(train_dataset.targets)
    else:
        splits, class_names = load_split_metadata(
            csv_path=csv_path,
            data_dir=data_dir,
            task=task,
            num_classes_override=args.num_classes,
            check_leakage=not args.allow_leakage,
        )
        num_classes = len(class_names)
        if not splits["train"]:
            raise ValueError(f"No 'train' samples found in {csv_path}")
        if not args.overfit_test and not splits["val"]:
            raise ValueError(f"No 'val' samples found in {csv_path}")

        train_tf = build_image_transform(
            img_size=args.img_size,
            in_channels=in_channels,
            norm_mode=norm_mode,
            is_train=True,
            use_augment=not (args.no_augment or args.overfit_test),
        )
        val_tf = build_image_transform(
            img_size=args.img_size,
            in_channels=in_channels,
            norm_mode=norm_mode,
            is_train=False,
            use_augment=False,
        )
        train_dataset = SplitCSVDataset(splits["train"], transform=train_tf)
        val_dataset = (
            SplitCSVDataset(splits["val"], transform=val_tf)
            if splits["val"]
            else train_dataset
        )
        train_targets = list(train_dataset.targets)

    model_kwargs: dict[str, Any] = {"pretrained": bool(args.pretrained)}
    model = build_model(
        args.model,
        num_classes=num_classes,
        in_channels=in_channels,
        **model_kwargs,
    ).to(device)

    total_params, trainable_params = count_parameters(model)
    print(
        f"[setup] task={task} | model={args.model} | classes={num_classes} | "
        f"in_channels={in_channels} | params={total_params:,} (trainable={trainable_params:,}) | "
        f"device={device}"
    )

    if args.init_from:
        load_pretrained_backbone(model, Path(args.init_from))

    if args.overfit_test:
        run_overfit_sanity_test(
            model=model,
            dataset=train_dataset,
            device=device,
            steps=args.overfit_steps,
            lr=args.lr,
            seed=args.seed,
        )
        return 0

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("outputs") / f"{task}_{args.model.lower()}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    pin_memory = device.type == "cuda"
    num_workers = 0 if (os.name == "nt" and use_synthetic) else args.num_workers
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    if args.no_class_weight:
        class_weights = None
        criterion = nn.CrossEntropyLoss()
        print("[setup] class_weight: disabled")
    else:
        class_weights = compute_class_weights(train_targets, num_classes=num_classes)
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        formatted_w = ", ".join(f"{w:.3f}" for w in class_weights.tolist())
        print(f"[setup] class_weight: [{formatted_w}]")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs, 1),
        eta_min=args.min_lr,
    )
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch = 1
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    best_cm: list[list[int]] = []
    patience_counter = 0
    history_rows: list[dict[str, Any]] = []
    history_path = output_dir / "history.csv"

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"--resume checkpoint not found: {resume_path}")
        ckpt = _load_torch_checkpoint(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if args.epochs > getattr(scheduler, "T_max", args.epochs):
            scheduler.T_max = args.epochs
        if use_amp and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        last_done_epoch = int(ckpt["epoch"])
        start_epoch = last_done_epoch + 1
        best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
        best_val_acc = float(ckpt.get("best_val_acc", 0.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        best_cm = ckpt.get("best_confusion_matrix", [])
        patience_counter = int(ckpt.get("patience_counter", 0))

        if history_path.is_file():
            with history_path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if int(row["epoch"]) <= last_done_epoch:
                        history_rows.append(row)
        print(
            f"[resume] Resumed from {resume_path} at epoch {start_epoch}/{args.epochs} "
            f"(best_val_f1={best_val_f1:.4f} @ epoch {best_epoch})."
        )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_loss, train_metrics, _ = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
        )
        val_loss, val_metrics, val_cm = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            optimizer=None,
            scaler=None,
            use_amp=use_amp,
        )
        scheduler.step()
        elapsed = time.perf_counter() - t0

        val_f1 = float(val_metrics["macro_f1"])
        val_acc = float(val_metrics["accuracy"])
        improved = val_f1 > best_val_f1 + 1e-8
        if improved:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = epoch
            best_cm = val_cm.tolist()
            patience_counter = 0
        else:
            patience_counter += 1

        row = {
            "epoch": epoch,
            "lr": f"{current_lr:.8f}",
            "train_loss": f"{train_loss:.6f}",
            "train_acc": f"{train_metrics['accuracy']:.6f}",
            "train_macro_f1": f"{train_metrics['macro_f1']:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "val_acc": f"{val_acc:.6f}",
            "val_macro_f1": f"{val_f1:.6f}",
            "elapsed_sec": f"{elapsed:.2f}",
        }
        history_rows.append(row)
        _write_history_csv(history_path, history_rows)

        ckpt_payload = {
            "epoch": epoch,
            "model_name": args.model.lower(),
            "model_kwargs": model_kwargs,
            "task": task,
            "num_classes": num_classes,
            "class_names": class_names,
            "in_channels": in_channels,
            "img_size": args.img_size,
            "norm_mode": norm_mode,
            "num_params": total_params,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "val_macro_f1": val_f1,
            "val_acc": val_acc,
            "best_val_f1": best_val_f1,
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
            "best_confusion_matrix": best_cm,
            "patience_counter": patience_counter,
            "args": vars(args),
        }
        torch.save(ckpt_payload, output_dir / "last.pt")
        if improved:
            torch.save(ckpt_payload, output_dir / "best.pt")

        marker = " *best*" if improved else ""
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | lr={current_lr:.2e} | "
            f"train_loss={train_loss:.4f} acc={train_metrics['accuracy']:.4f} f1={train_metrics['macro_f1']:.4f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f} | "
            f"{elapsed:.1f}s{marker}"
        )

        if args.patience > 0 and patience_counter >= args.patience:
            print(
                f"[early-stop] No val Macro-F1 improvement for {args.patience} epoch(s). "
                f"Best val Macro-F1={best_val_f1:.4f} at epoch {best_epoch}."
            )
            break

    summary = {
        "task": task,
        "model": args.model.lower(),
        "num_classes": num_classes,
        "class_names": class_names,
        "in_channels": in_channels,
        "img_size": args.img_size,
        "norm_mode": norm_mode,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "class_weights": class_weights.tolist() if class_weights is not None else None,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "best_val_accuracy": best_val_acc,
        "best_val_confusion_matrix": best_cm,
        "epochs_completed": int(history_rows[-1]["epoch"]) if history_rows else 0,
        "seed": args.seed,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(
        f"[done] Best val Macro-F1={best_val_f1:.4f} (acc={best_val_acc:.4f}) "
        f"at epoch {best_epoch}. Checkpoints saved to: {output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
