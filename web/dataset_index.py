"""Danh sách ảnh test của dataset chuẩn, chia theo lớp và đánh số.

Dùng chung cho make_test_folders.py (tạo thư mục) và app.py (chức năng chọn ảnh trên web),
nên số thứ tự trên web luôn trùng số trong tên file của thư mục.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Bản giải nén của cls5.zip chuẩn (giống hệt file trên Drive). Đổi bằng biến môi trường nếu để chỗ khác.
CROPS_DIR = Path(os.environ.get("DENTEX_CROPS_DIR",
                                 ROOT / "dental-cls5-normal" / "build" / "cls5_normal_matched"))
# SHA-256 của split.csv trong cls5.zip chuẩn: sai là đang trỏ nhầm bản cũ.
SPLIT_SHA256 = "e27639a3ea4c"
TEST_FOLDERS = ROOT / "dental-cls5-normal" / "build" / "test_by_class"

CLASSES = ["Caries", "Deep Caries", "Periapical Lesion", "Impacted", "Normal"]
FOLDER_NAME = {c: f"{i + 1}_{c.replace(' ', '_')}" for i, c in enumerate(CLASSES)}
SOURCE_ORDER = {"val": 0, "test": 1}  # ảnh val_* (cùng hệ nhãn với train) xếp trước


def _sort_key(name: str) -> tuple:
    prefix, image, tooth = re.match(r"(\w+?)_(\d+)_(\d+)\.png$", name).groups()
    return SOURCE_ORDER[prefix], int(image), int(tooth)


def split_digest(crops_dir: Path = CROPS_DIR) -> str:
    return hashlib.sha256((crops_dir / "split.csv").read_bytes()).hexdigest()


def load_test_index(crops_dir: Path = CROPS_DIR) -> dict[str, list[dict]]:
    """{lớp: [{no, name, fdi, source}]} của tập test, đánh số từ 1 trong từng lớp."""
    digest = split_digest(crops_dir)
    if not digest.startswith(SPLIT_SHA256):
        raise ValueError(f"{crops_dir} không phải dataset chuẩn (split.csv {digest[:12]}).")
    with open(crops_dir / "split.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    index = {}
    for cls in CLASSES:
        names = sorted((r for r in rows if r["label"] == cls), key=lambda r: _sort_key(Path(r["path"]).name))
        index[cls] = [{"no": i + 1, "name": Path(r["path"]).name, "fdi": int(float(r["fdi"])),
                       "source": r["source_set"]} for i, r in enumerate(names)]
    return index


def numbered_name(no: int, name: str) -> str:
    return f"{no:03d}_{name}"


def original_name(filename: str) -> str:
    """'012_val_14_03.png' hoặc 'val_14_03.png' -> 'val_14_03.png'."""
    return re.sub(r"^\d{3}_", "", Path(filename).name)
