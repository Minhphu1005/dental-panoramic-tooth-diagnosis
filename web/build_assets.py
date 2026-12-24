"""Gom mọi thứ web demo cần vào web/assets/ (chạy 1 lần, chạy lại khi Models đổi).

- weights/*.pt   : chỉ giữ trọng số + thông tin model (bỏ optimizer/scheduler) -> nhẹ hơn ~5 lần
- metrics.json   : số liệu test/val, ma trận nhầm lẫn, ablation, dataset
- samples/       : ảnh toàn hàm mẫu (tập test, phần val chính thức của DENTEX) + crop từng răng

Chạy từ thư mục gốc dự án:
    python web/build_assets.py
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "Models-20261222T101745Z-1-001" / "Models"
# Bản chuẩn cả nhóm dùng: giống hệt cls5.zip trên Drive (SHA-256 e8f521d0..., 110.133.946 byte).
# KHÔNG dùng data/cls5 hay data/_drive/DENTEX_crops: đó là bản cũ, Normal chia đều 4 nhóm răng.
CLS5_ZIP = ROOT / "dental-cls5-normal" / "cls5.zip"
CLS5_SHA256 = "e8f521d04ba7"
RAW = ROOT / "data" / "_rawtest"                     # ảnh toàn hàm gốc DENTEX
PREVIEW = ROOT / "dental-cls5-normal" / "cls5_preview"
OUT = Path(__file__).resolve().parent / "assets"

CLASSES = ["Caries", "Deep Caries", "Periapical Lesion", "Impacted", "Normal"]
N_SAMPLES = 12

# id web -> (thành viên, tên hiển thị, nhóm, checkpoint, tên run trong bảng chấm chung của TV3)
WEB_MODELS = {
    "lenet": ("TV1", "LeNet-5", "scratch",
              "TV1/TV1_LeNet/checkpoints/cls5_lenet_seed42", "cls5_lenet"),
    "resnet18": ("TV2", "ResNet-18", "scratch",
                 "TV2/output_resnet18/output_resnet18", "cls5_resnet18"),
    "mobilenetv2": ("TV3", "MobileNetV2", "scratch",
                    "TV3/TV3_MobileNetV2/checkpoints/cls5_mobilenetv2", "cls5_mobilenetv2"),
    "densenet121": ("TV4", "DenseNet-121", "scratch",
                    "TV4/TV4_DenseNet121/checkpoints/cls5_densenet121_scratch", "cls5_densenet121_scratch"),
    "densenet121_imagenet": ("TV4", "DenseNet-121 (ImageNet)", "transfer",
                             "TV4/TV4_DenseNet121/checkpoints/cls5_densenet121_imagenet",
                             "cls5_densenet121_imagenet"),
}

# Ablation: (thành viên, checkpoint, mô tả thay đổi, có phải bản chính không)
ABLATIONS = [
    ("TV1", "TV1/TV1_LeNet/checkpoints/cls5_lenet_seed42", "LeNet-5 gốc", True),
    ("TV1", "TV1/TV1_LeNet/ablation/checkpoints/lenet_clahe", "Tăng tương phản CLAHE", False),
    ("TV1", "TV1/TV1_LeNet/ablation/checkpoints/lenet_m40", "Nới khung cắt 40% (thay vì 15%)", False),
    ("TV1", "TV1/TV1_LeNet/ablation/checkpoints/lenet_bn", "Thêm BatchNorm, 32/64 kênh", False),
    ("TV1", "TV1/TV1_LeNet/ablation/checkpoints/lenet_lr3e3", "lr 3e-3 (thay vì 1e-3)", False),
    ("TV1", "TV1/TV1_LeNet/ablation/checkpoints/lenet_e100", "100 epoch (thay vì 50)", False),
    ("TV2", "TV2/output_resnet18/output_resnet18", "ResNet-18 gốc", True),
    ("TV2", "TV2/output_resnet18_noskip/output_resnet18_noskip", "Bỏ skip connection", False),
    ("TV2", "TV2/output_resnet18_no_cw/output_resnet18_no_cw", "Bỏ class weight", False),
    ("TV3", "TV3/TV3_MobileNetV2/checkpoints/cls5_mobilenetv2", "MobileNetV2 gốc", True),
    ("TV3", "TV3/TV3_MobileNetV2/checkpoints/cls5_mobilenetv2_050", "Thu hẹp mạng 0,5×", False),
    ("TV3", "TV3/TV3_MobileNetV2/checkpoints/cls5_mobilenetv2_noaug", "Bỏ augmentation", False),
    ("TV4", "TV4/TV4_DenseNet121/checkpoints/cls5_densenet121_scratch", "DenseNet-121 train từ đầu", True),
    ("TV4", "TV4/TV4_DenseNet121/checkpoints/cls5_densenet121_from_tooth4_lr1e-3",
     "Khởi tạo từ model nhận nhóm răng (tooth4)", False),
    ("TV4", "TV4/TV4_DenseNet121/checkpoints/cls5_densenet121_imagenet", "Khởi tạo từ ImageNet", False),
]


def load_ckpt(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def build_weights() -> None:
    (OUT / "weights").mkdir(parents=True, exist_ok=True)
    for web_id, (_, _, _, ckpt_dir, _) in WEB_MODELS.items():
        ckpt = load_ckpt(MODELS / ckpt_dir / "best.pt")
        kwargs = {k: v for k, v in ckpt.get("model_kwargs", {}).items() if k != "pretrained"}
        slim = {
            "model_name": ckpt["model_name"],
            "model_kwargs": kwargs,  # bỏ pretrained để lúc nạp không tải lại ImageNet
            "class_names": ckpt["class_names"],
            "in_channels": ckpt["in_channels"],
            "img_size": ckpt["img_size"],
            "norm_mode": ckpt["norm_mode"],
            "best_epoch": ckpt.get("best_epoch"),
            "model_state_dict": ckpt["model_state_dict"],
        }
        assert slim["class_names"] == CLASSES, web_id
        torch.save(slim, OUT / "weights" / f"{web_id}.pt")
        print(f"weights/{web_id}.pt  {(OUT / 'weights' / f'{web_id}.pt').stat().st_size / 1e6:.1f} MB")


def read_metrics(split: str, run: str) -> dict:
    folder = "final_test" if split == "test" else "compare_all_val"
    path = MODELS / "TV3/TV3_MobileNetV2/results" / folder / run / split / "metrics.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    keep = ["accuracy", "macro_f1", "weighted_f1", "per_class_precision", "per_class_recall",
            "per_class_f1", "support", "confusion_matrix", "num_params", "latency_ms_per_image", "num_samples"]
    return {k: m[k] for k in keep}


def build_metrics() -> dict:
    models = []
    for web_id, (member, label, group, ckpt_dir, run) in WEB_MODELS.items():
        size_mb = (OUT / "weights" / f"{web_id}.pt").stat().st_size / 1e6
        models.append({"id": web_id, "member": member, "label": label, "group": group,
                       "weights_mb": round(size_mb, 1),
                       "test": read_metrics("test", run), "val": read_metrics("val", run)})

    ablation = []
    for member, ckpt_dir, desc, is_main in ABLATIONS:
        s = json.loads((MODELS / ckpt_dir / "summary.json").read_text(encoding="utf-8"))
        ablation.append({"member": member, "change": desc, "main": is_main,
                         "val_macro_f1": round(s["best_val_macro_f1"], 4),
                         "best_epoch": s.get("best_epoch")})

    with open(PREVIEW / "counts.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    counts = {r["label"]: {k: int(r[k]) for k in ("train", "val", "test", "tổng")} for r in rows}

    return {"classes": CLASSES, "models": models, "ablation": ablation,
            "dataset": {"counts": counts}}


def build_samples() -> list[dict]:
    digest = hashlib.sha256(CLS5_ZIP.read_bytes()).hexdigest()
    assert digest.startswith(CLS5_SHA256), f"{CLS5_ZIP} không phải bản chuẩn ({digest[:12]})"
    zf = zipfile.ZipFile(CLS5_ZIP)
    split = pd.read_csv(io.BytesIO(zf.read("split.csv")))
    raw = {p.name: p for p in RAW.rglob("*.png") if ".ipynb_checkpoints" not in p.parts}
    test = split[(split.split == "test") & split.source_image.isin(raw)]

    # Ưu tiên ảnh có nhiều lớp khác nhau, bắt buộc có đủ 5 lớp trong cả bộ mẫu.
    stats = test.groupby("source_image").label.agg(lambda s: set(s))
    order = sorted(stats.index, key=lambda i: (-len(stats[i]), -int("Periapical Lesion" in stats[i]), i))
    chosen = order[:N_SAMPLES]
    covered = set().union(*(stats[i] for i in chosen))
    assert covered == set(CLASSES), f"Bộ mẫu thiếu lớp {set(CLASSES) - covered}"

    (OUT / "samples" / "crops").mkdir(parents=True, exist_ok=True)
    samples = []
    # Tên hiển thị "Ảnh test 01..12": tên gốc DENTEX (val_14.png) dễ bị hiểu nhầm là tập val của nhóm,
    # trong khi các ảnh này thuộc tập TEST. Tên gốc vẫn giữ trong source_image để truy ngược.
    for k, img_name in enumerate(chosen, start=1):
        image_file = f"anh_test_{k:02d}.jpg"
        with Image.open(raw[img_name]) as im:
            gray = im.convert("L")
            width, height = gray.size
            scale = min(1.0, 1600 / width)
            gray.resize((round(width * scale), round(height * scale))).save(
                OUT / "samples" / image_file, quality=88)
        teeth = []
        for row in test[test.source_image == img_name].itertuples():
            crop_id = Path(row.path).stem
            (OUT / "samples" / "crops" / f"{crop_id}.png").write_bytes(zf.read(row.path))
            teeth.append({"crop_id": crop_id, "label": row.label, "fdi": int(row.fdi),
                          "box": [row.x / width, row.y / height, row.w / width, row.h / height]})
        samples.append({"image": image_file, "display": f"Ảnh test {k:02d}", "source_image": img_name,
                        "teeth": teeth})
    print(f"{len(samples)} ảnh mẫu, {sum(len(s['teeth']) for s in samples)} răng, đủ 5 lớp")
    return samples


def main() -> None:
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định không in được tiếng Việt
    OUT.mkdir(exist_ok=True)
    build_weights()
    data = build_metrics()
    data["samples"] = build_samples()
    shutil.copy(PREVIEW / "crops_20.png", OUT / "crops_20.png")
    (OUT / "metrics.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Đã ghi {OUT / 'metrics.json'}")


if __name__ == "__main__":
    main()
