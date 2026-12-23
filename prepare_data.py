"""TV1.2 + TV1.3: cắt từng răng từ ảnh panoramic DENTEX -> bộ dữ liệu cls5 cho train.py / evaluate.py.

Đầu vào:
- --eda-dir: thư mục HK7-ML-CK/eda/ trên Drive, kết quả EDA của TV1
  (annotations_all.csv, normal_candidates.csv, overlap_pairs.csv)
- --raw-dir: ảnh DENTEX đã giải nén; chưa có thì tự tải từ HuggingFace (~12 GB)

Đầu ra trong --out-dir:
- <name>.zip: split.csv ở gốc zip + crops/*.png (đúng chỗ colab_run.ipynb tìm)
- <name>_preview/: hình kiểm tra bằng mắt + bảng số crop mỗi lớp

Chạy trên Colab (sau khi mount Drive):
    python prepare_data.py --eda-dir /content/drive/MyDrive/HK7-ML-CK/eda \\
        --raw-dir /content/dentex_raw --out-dir /content/drive/MyDrive/HK7-ML-CK/DENTEX_crops
Ablation (cách chia tập giữ nguyên):
    ... --name cls5_clahe --clahe
    ... --name cls5_m40 --margin 0.40
Bản cũ, Normal chia đều 4 nhóm răng (chỉ để so sánh trong báo cáo):
    ... --even-normal
Bài phụ T3 của TV4 (4 nhóm răng từ tập (b), ra tooth4.zip):
    ... --task tooth
"""

from __future__ import annotations

import argparse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

# ---------------------------------------------------------------- quy tắc của nhóm (đổi ở đây)

CLASSES = ["Caries", "Deep Caries", "Periapical Lesion", "Impacted", "Normal"]

# Một răng có nhiều nhãn bệnh: lấy nhãn đứng trước.
PRIORITY = ["Periapical Lesion", "Impacted", "Deep Caries", "Caries", "Normal"]

# Nhãn test theo hệ khác và DENTEX không công bố bảng quy đổi: đây là quy ước của nhóm.
# Nhãn không có ở đây và không thuộc CLASSES (küretaj, çekim, kırık) thì bỏ.
TEST_LABEL_MAP = {"test: kanal (chữa tuỷ)": "Deep Caries"}

# Số răng Normal = 4 nhóm răng x số này. Mặc định chia lại theo tỉ lệ nhóm răng của răng bệnh
# (xem match_normal_groups); --even-normal thì giữ đều mỗi nhóm.
NORMAL_PER_GROUP = {"train": 300, "test": 100}
VAL_RATIO = 0.15
SAME_TOOTH_IOU = 0.5  # hai khung đè nhau hơn mức này là cùng một răng
MIN_BOX = 30  # khung nhỏ hơn (pixel) là lỗi gán nhãn

# ---------------------------------------------------------------- tải dữ liệu


def ensure_raw(raw_dir: Path) -> None:
    """Tải và giải nén ảnh DENTEX nếu chưa có (cùng cấu trúc thư mục với notebook EDA)."""
    for name in ("validation_data", "test_data", "training_data"):
        dest = raw_dir / name
        if (dest / ".extracted").exists():
            continue
        from huggingface_hub import hf_hub_download

        print(f"Đang tải {name}.zip ...", flush=True)
        path = Path(hf_hub_download("ibrahimhamamci/DENTEX", f"DENTEX/{name}.zip",
                                    repo_type="dataset", local_dir=str(raw_dir / "_zips")))
        with zipfile.ZipFile(path) as z:
            z.extractall(dest, [n for n in z.namelist() if "unlabelled/" not in n])
        (dest / ".extracted").touch()
        path.unlink()


# ---------------------------------------------------------------- gộp nhãn (TV1.2)


def iou(a, b) -> float:
    """Tỉ lệ diện tích chung / diện tích hợp của hai khung [x, y, w, h]."""
    w = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    h = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    return 0.0 if w <= 0 or h <= 0 else w * h / (a.w * a.h + b.w * b.h - w * h)


def one_label_per_tooth(boxes: pd.DataFrame) -> pd.DataFrame:
    """Gộp các khung của cùng một răng, giữ khung có nhãn ưu tiên nhất.

    So bằng IoU chứ không bằng số răng, vì DENTEX có vài răng bị ghi sai số.
    """
    boxes = boxes.assign(rank=boxes.label.map(PRIORITY.index)).sort_values(["path", "rank", "x", "y"])
    keep = []
    for _, image_boxes in boxes.groupby("path"):
        kept = []
        for box in image_boxes.itertuples():
            if all(iou(box, k) <= SAME_TOOTH_IOU for k in kept):
                kept.append(box)
        keep += [k.Index for k in kept]
    return boxes.loc[keep].drop(columns="rank")


def load_box_pools(eda_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc khung bệnh và toàn bộ ứng viên Normal đủ điều kiện."""
    cols = ["source_set", "path", "label", "fdi", "group", "x", "y", "w", "h"]

    ann = pd.read_csv(eda_dir / "annotations_all.csv")
    ann = ann[ann.subset == "c"].rename(columns={"split": "source_set"})
    ann["label"] = ann.disease.replace(TEST_LABEL_MAP)
    ann = ann[ann.label.isin(CLASSES)]
    teeth = one_label_per_tooth(ann[cols].reset_index(drop=True))

    # Normal = răng có khung trong tập (b) nhưng không có khung trong tập (c),
    # cộng răng được ghi rõ "sağlam" (khoẻ) trong nhãn test.
    normal = pd.read_csv(eda_dir / "normal_candidates.csv").rename(columns={"split": "source_set"})
    normal = pd.concat([normal.assign(label="Normal")[cols], teeth[teeth.label == "Normal"]])
    normal = normal[(normal.w >= MIN_BOX) & (normal.h >= MIN_BOX)]

    # Ảnh trùng giữa train và val/test: bỏ khỏi train để không rò rỉ.
    pairs = pd.read_csv(eda_dir / "overlap_pairs.csv")
    leaked = set(pairs[pairs.so_sanh.isin(["(c)-train ↔ (c)-val", "(c)-train ↔ (c)-test"])].anh_A)
    print(f"Bỏ {len(leaked)} ảnh train trùng val/test: {sorted(Path(p).name for p in leaked)}")
    teeth, normal = (df[~df.path.isin(leaked)] for df in (teeth[teeth.label != "Normal"], normal))

    return teeth, normal


def load_boxes(eda_dir: Path, seed: int, *, match_normal: bool = True) -> pd.DataFrame:
    """Trả về một dòng cho mỗi răng, kèm cột split: khung bệnh + răng Normal đã lấy mẫu.

    Chia tập luôn tính trên mẫu Normal chia đều, nên hai bản có cùng ảnh ở cùng tập.
    """
    disease, normal = load_box_pools(eda_dir)
    in_test = normal.source_set.isin(["val", "test"])
    sampled = [
        group.sample(min(NORMAL_PER_GROUP[name], len(group)), random_state=seed)
        for name, part in (("train", normal[~in_test]), ("test", normal[in_test]))
        for _, group in part.sort_values(["path", "x", "y"]).groupby("group")
    ]
    original = pd.concat([disease, *sampled], ignore_index=True)
    original["split"] = assign_splits(original, seed)
    return match_normal_groups(original, normal, seed) if match_normal else original


# ---------------------------------------------------------------- chia tập theo ảnh panoramic


def assign_splits(teeth: pd.DataFrame, seed: int, trials: int = 2000) -> pd.Series:
    """Val + test chính thức -> test. Train chính thức -> train/val, chia theo ẢNH, giữ tỉ lệ lớp.

    Thử nhiều cách chia ngẫu nhiên, chọn cách có tỉ lệ val của mọi lớp gần VAL_RATIO nhất.
    """
    counts = pd.crosstab(teeth.path, teeth.label)[lambda t: t.index.isin(teeth[teeth.source_set == "train"].path)]
    matrix, total = counts.to_numpy(), counts.to_numpy().sum(axis=0)
    n_val, rng = round(len(counts) * VAL_RATIO), np.random.default_rng(seed)
    candidates = (rng.permutation(len(counts))[:n_val] for _ in range(trials))
    best = min(candidates, key=lambda idx: np.abs(matrix[idx].sum(axis=0) / total - VAL_RATIO).max())
    val_images = set(counts.index[best])
    return pd.Series(np.where(teeth.source_set != "train", "test",
                              np.where(teeth.path.isin(val_images), "val", "train")), index=teeth.index)


def match_normal_groups(
    original: pd.DataFrame, candidates: pd.DataFrame, seed: int
) -> pd.DataFrame:
    """Lấy lại Normal theo tỉ lệ nhóm răng bệnh trong từng tập của cls5."""
    split_by_image = original.drop_duplicates("path").set_index("path").split
    candidates = candidates.assign(split=candidates.path.map(split_by_image))
    disease = original[original.label != "Normal"]
    budgets = original[original.label == "Normal"].groupby("split").size()
    sampled = []
    for split, budget in budgets.items():
        pool = candidates[candidates.split == split].sort_values(["path", "x", "y"])
        pools = dict(iter(pool.groupby("group")))
        capacity = {group: len(boxes) for group, boxes in pools.items()}
        if sum(capacity.values()) < budget:
            raise ValueError(f"Tập {split} không đủ {budget} ứng viên Normal có nhóm răng.")

        shares = disease.loc[disease.split == split, "group"].value_counts(normalize=True)
        if shares.empty:
            raise ValueError(f"Tập {split} không có nhóm răng bệnh để khớp Normal.")
        targets = {group: budget * shares.get(group, 0) for group in pools}
        counts = dict.fromkeys(pools, 0)
        # Bù nhóm còn thiếu nhiều nhất, đến khi đủ tổng số mẫu trong tập.
        for _ in range(budget):
            group = max(
                (group for group in pools if counts[group] < capacity[group]),
                key=lambda group: targets[group] - counts[group],
            )
            counts[group] += 1

        sampled.extend(
            pools[group].sample(count, random_state=seed)
            for group, count in counts.items()
            if count
        )

    return pd.concat([disease, *sampled], ignore_index=True)


# ---------------------------------------------------------------- T3: 4 nhóm răng (TV4.3)

# Tên lớp phải trùng DEFAULT_TASK_CLASSES["tooth4"] trong train.py.
TOOTH_CLASSES = ["Incisor", "Canine", "Premolar", "Molar"]
TOOTH_GROUPS = {"cửa": "Incisor", "nanh": "Canine", "tiền hàm": "Premolar", "hàm": "Molar"}
TOOTH_SPLIT = {"val": 0.15, "test": 0.15}  # phần còn lại là train


def load_tooth_boxes(eda_dir: Path, seed: int) -> pd.DataFrame:
    """Mọi khung răng của tập (b), nhãn = nhóm răng. Chia train/val/test theo ảnh.

    Bỏ ảnh (b) trùng với ảnh mà cls5 dùng để chọn hoặc chấm mô hình (val + test của cls5),
    để lúc fine-tune từ T3 backbone chưa từng thấy các ảnh đó.
    """
    ann = pd.read_csv(eda_dir / "annotations_all.csv")
    teeth = ann[ann.subset == "b"].rename(columns={"split": "source_set"})
    teeth = teeth.assign(label=teeth.group.map(TOOTH_GROUPS))
    teeth = teeth[(teeth.w >= MIN_BOX) & (teeth.h >= MIN_BOX)]

    # Ảnh val/test của cls5 (tính lại bằng đúng hàm và seed đã tạo cls5, chỉ cần CSV).
    cls5 = load_boxes(eda_dir, seed)
    cls5_held_out = set(cls5[cls5.split != "train"].path)

    pairs = pd.read_csv(eda_dir / "overlap_pairs.csv")
    b_vs_c = pairs[pairs.so_sanh.str.startswith("(b) ↔ (c)")]
    # Trùng val/test chính thức: bỏ hết, kể cả ảnh (c) không có khung nên không vào cls5.
    official = b_vs_c.so_sanh.isin(["(b) ↔ (c)-val", "(b) ↔ (c)-test"])
    leaked = set(b_vs_c[official | b_vs_c.anh_B.isin(cls5_held_out)].anh_A)
    # Ảnh giống hệt nhau ngay trong (b): giữ một bản, bỏ bản kia (không thêm thông tin, dễ rò rỉ train/val).
    duplicates = set(pairs[pairs.so_sanh == "trong (b)"].anh_B)
    print(f"T3: bỏ {len(leaked)} ảnh (b) trùng val/test của cls5, {len(duplicates - leaked)} ảnh trùng trong (b)")
    teeth = teeth[~teeth.path.isin(leaked | duplicates)]

    images = np.random.default_rng(seed).permutation(sorted(teeth.path.unique()))
    n_val, n_test = (round(len(images) * TOOTH_SPLIT[s]) for s in ("val", "test"))
    split_of = {path: "val" for path in images[:n_val]}
    split_of |= {path: "test" for path in images[n_val:n_val + n_test]}
    teeth["split"] = teeth.path.map(split_of).fillna("train")
    return teeth[["source_set", "path", "label", "fdi", "group", "x", "y", "w", "h", "split"]]


# ---------------------------------------------------------------- cắt ảnh


def crop_tooth(image: Image.Image, box, margin: float, size: int) -> Image.Image:
    """Nới khung, cắt, đệm đen thành hình vuông (để răng không bị méo), rồi resize."""
    dx, dy = box.w * margin / 2, box.h * margin / 2
    left, top = max(0, round(box.x - dx)), max(0, round(box.y - dy))
    right = min(image.width, round(box.x + box.w + dx))
    bottom = min(image.height, round(box.y + box.h + dy))
    tooth = image.crop((left, top, right, bottom))
    side = max(tooth.size)
    square = Image.new("L", (side, side), 0)
    square.paste(tooth, ((side - tooth.width) // 2, (side - tooth.height) // 2))
    return square.resize((size, size), Image.Resampling.BILINEAR)


def load_gray(path: Path, clahe: bool) -> Image.Image:
    with Image.open(path) as im:
        gray = im.convert("L")
    if clahe:
        import cv2

        gray = Image.fromarray(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(np.asarray(gray)))
    return gray


def write_crops(teeth: pd.DataFrame, args: argparse.Namespace, work_dir: Path) -> None:
    def one_image(item) -> None:
        rel_path, boxes = item
        image = load_gray(args.raw_dir / rel_path, args.clahe)
        for box in boxes.itertuples():
            crop_tooth(image, box, args.margin, args.img_size).save(work_dir / box.crop)

    (work_dir / "crops").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one_image, teeth.groupby("path")))


# ---------------------------------------------------------------- kiểm tra và xem trước


def check(teeth: pd.DataFrame, work_dir: Path, classes: list[str]) -> None:
    """Các điều kiện "Done khi" của TV1.3; sai thì dừng, không xuất zip."""
    per_image = teeth.groupby("source_image").split.nunique()
    assert (per_image == 1).all(), f"Rò rỉ: ảnh nằm ở 2 tập {list(per_image[per_image > 1].index)}"
    assert teeth.crop.is_unique, "Tên crop bị trùng"
    assert set(teeth.label) == set(classes), f"Thiếu hoặc thừa lớp: {set(teeth.label) ^ set(classes)}"
    assert pd.crosstab(teeth.split, teeth.label).to_numpy().min() > 0, "Có tập bị thiếu lớp"
    missing = [c for c in teeth.crop if not (work_dir / c).is_file()]
    assert not missing, f"Thiếu {len(missing)} file crop, ví dụ {missing[:3]}"


def write_preview(teeth: pd.DataFrame, args: argparse.Namespace, work_dir: Path, out: Path,
                  classes: list[str]) -> None:
    """4 crop ngẫu nhiên mỗi lớp (mỗi lớp một hàng) và 3 ảnh panoramic có vẽ khung."""
    out.mkdir(parents=True, exist_ok=True)
    size, label_w = args.img_size, 170
    sheet = Image.new("L", (label_w + 4 * size, len(classes) * size), 255)
    for row, name in enumerate(classes):
        ImageDraw.Draw(sheet).text((8, row * size + size // 2), name, fill=0)
        for col, crop in enumerate(teeth[teeth.label == name].sample(4, random_state=args.seed).crop):
            with Image.open(work_dir / crop) as im:
                sheet.paste(im, (label_w + col * size, row * size))
    sheet.save(out / f"crops_{4 * len(classes)}.png")

    # cls5: chọn ảnh có răng Normal để thấy cả khung xanh lẫn đỏ. tooth4: ảnh nào cũng đủ khung.
    with_normal = teeth[teeth.label == "Normal"] if "Normal" in classes else teeth
    with_normal = with_normal.drop_duplicates("path")
    for row in with_normal.groupby("split").sample(1, random_state=args.seed).itertuples():
        image = load_gray(args.raw_dir / row.path, args.clahe).convert("RGB")
        draw = ImageDraw.Draw(image)
        for box in teeth[teeth.path == row.path].itertuples():
            color = "lime" if box.label == "Normal" else "red"
            draw.rectangle((box.x, box.y, box.x + box.w, box.y + box.h), outline=color, width=5)
            draw.text((box.x + 6, box.y + 6), f"{int(box.fdi)} {box.label}", fill=color, font_size=28)
        image.save(out / f"boxes_{row.split}_{row.source_image}")


# ---------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description="Cắt răng DENTEX thành bộ dữ liệu cls5 (hoặc tooth4 cho T3).")
    p.add_argument("--task", choices=["cls5", "tooth"], default="cls5",
                   help="cls5: bài chính 5 lớp. tooth: T3, 4 nhóm răng từ tập (b) (TV4).")
    p.add_argument("--eda-dir", type=Path, required=True)
    p.add_argument("--raw-dir", type=Path, default=Path("/content/dentex_raw"))
    p.add_argument("--out-dir", type=Path, required=True, help="Nơi đặt file zip, ví dụ .../DENTEX_crops")
    p.add_argument("--work-dir", type=Path, default=Path("data"), help="Nơi ghi crop trước khi nén.")
    p.add_argument("--name", help="Tên bộ dữ liệu (mặc định cls5, hoặc cls5_even khi có --even-normal).")
    p.add_argument("--even-normal", action="store_true",
                   help="Lấy Normal đều 4 nhóm răng như bản cũ (để so sánh).")
    p.add_argument("--margin", type=float, default=0.15, help="Nới khung thêm bao nhiêu (0.15 = 15%%).")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--clahe", action="store_true", help="Tăng tương phản cục bộ (ablation).")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.task == "tooth":
        args.name, classes = args.name or "tooth4", TOOTH_CLASSES
    else:
        args.name, classes = args.name or ("cls5_even" if args.even_normal else "cls5"), CLASSES
    work_dir = args.work_dir / args.name
    if work_dir.exists():
        raise SystemExit(f"{work_dir} đã tồn tại: xoá thư mục này hoặc đổi --name rồi chạy lại.")

    if args.task == "tooth":
        teeth = load_tooth_boxes(args.eda_dir, args.seed)
    else:
        teeth = load_boxes(args.eda_dir, args.seed, match_normal=not args.even_normal)
    teeth["source_image"] = teeth.path.map(lambda s: Path(s).name)
    teeth = teeth.sort_values(["split", "source_image", "x", "y"]).reset_index(drop=True)
    number = teeth.groupby("source_image").cumcount()
    teeth["crop"] = [f"crops/{Path(s).stem}_{n:02d}.png" for s, n in zip(teeth.source_image, number)]

    ensure_raw(args.raw_dir)
    write_crops(teeth, args, work_dir)
    check(teeth, work_dir, classes)

    # source_set: train/val/test gốc của DENTEX. Trong tập test, "val" dùng cùng hệ nhãn với train
    # còn "test" dùng hệ nhãn khác, nên báo cáo có thể tách điểm hai phần này.
    split_csv = teeth.drop(columns="path").rename(columns={"crop": "path"})
    split_csv = split_csv[["path", "label", "split", "source_image", "source_set", "fdi", "group", "x", "y", "w", "h"]]
    split_csv.to_csv(work_dir / "split.csv", index=False)

    preview = args.out_dir / f"{args.name}_preview"
    write_preview(teeth, args, work_dir, preview, classes)
    table = pd.crosstab(teeth.label, teeth.split, margins=True, margins_name="tổng").reindex([*classes, "tổng"])
    table = table[["train", "val", "test", "tổng"]]
    table.loc["số ảnh"] = [*(teeth[teeth.split == s].source_image.nunique() for s in ("train", "val", "test")),
                           teeth.source_image.nunique()]
    table.to_csv(preview / "counts.csv", encoding="utf-8-sig")
    print("\nSố crop mỗi lớp ở mỗi tập:\n" + table.to_string())

    zip_path = args.out_dir / f"{args.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        z.write(work_dir / "split.csv", "split.csv")
        for crop in teeth.crop:
            z.write(work_dir / crop, crop)
    print(f"\nKhông có ảnh gốc nào nằm ở hai tập. Đã xuất {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)")
    print(f"Xem thử hình trong {preview}")


if __name__ == "__main__":
    main()
