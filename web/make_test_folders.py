"""Chép ảnh tập test của dataset chuẩn ra thư mục chia theo lớp, tên file có số thứ tự.

    python web/make_test_folders.py

Kết quả: dental-cls5-normal/build/test_by_class/
    1_Caries/001_val_1_02.png ...
    2_Deep_Caries/ ...
    ...
    danh_sach.csv   (lớp, số, tên file gốc, số răng FDI, nguồn)
Số thứ tự trùng với số trên web (tab Chẩn đoán > Chọn từ dataset). Chỉ chép, không sửa bản gốc.
"""

from __future__ import annotations

import csv
import shutil
import sys

from dataset_index import CROPS_DIR, FOLDER_NAME, TEST_FOLDERS, load_test_index, numbered_name


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    index = load_test_index()
    if TEST_FOLDERS.exists():
        raise SystemExit(f"{TEST_FOLDERS} đã tồn tại: xoá thư mục này rồi chạy lại.")
    rows = []
    for cls, items in index.items():
        folder = TEST_FOLDERS / FOLDER_NAME[cls]
        folder.mkdir(parents=True)
        for it in items:
            shutil.copy2(CROPS_DIR / "crops" / it["name"], folder / numbered_name(it["no"], it["name"]))
            rows.append([cls, it["no"], it["name"], it["fdi"], it["source"]])
        print(f"{FOLDER_NAME[cls]:22s} {len(items):5d} ảnh")
    with open(TEST_FOLDERS / "danh_sach.csv", "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([["lop", "so", "ten_goc", "rang_fdi", "nguon"], *rows])
    print(f"Tổng {len(rows)} ảnh -> {TEST_FOLDERS}")


if __name__ == "__main__":
    main()
