"""Suy luận lại best.pt trên 718 crop VAL (FP32, model.eval, inference_mode, không augmentation).

Ghi <out-root>/<experiment>/<seed>/val_logits.csv (hoặc <run>/val_logits.csv nếu không có --out-root): crop (path trong split.csv), source_image, group, fdi, true, pred, logit_* , prob_*
Đầy đủ độ chính xác (predictions.csv của evaluate.py làm tròn 4 chữ số).
Chỉ đọc split "val": hàm load_val() từ chối mọi split khác.

    python experiments/lenet_E4_E8/infer_val.py --data-dir <cls5 giải nén> --runs <exp>/<seed> ... [--out-root DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import train as T  # noqa: E402
from models import build_model  # noqa: E402

CLASSES = ["Caries", "Deep Caries", "Periapical Lesion", "Impacted", "Normal"]


def load_val(data_dir: Path, ckpt: dict) -> tuple[T.SplitCSVDataset, pd.DataFrame]:
    split = "val"  # cố định, không có tuỳ chọn khác
    splits, class_names = T.load_split_metadata(csv_path=data_dir / "split.csv", data_dir=data_dir,
                                                task=ckpt["task"], num_classes_override=ckpt["num_classes"])
    assert class_names == CLASSES == list(ckpt["class_names"]), class_names
    samples = splits[split]
    assert len(samples) == 718, len(samples)
    tf = T.build_image_transform(img_size=ckpt["img_size"], in_channels=ckpt["in_channels"],
                                 norm_mode=ckpt["norm_mode"], is_train=False, use_augment=False)
    meta = pd.read_csv(data_dir / "split.csv")
    meta = meta[meta.split == split].set_index("path")
    rows = []
    for path, label in samples:
        key = Path(path).relative_to(data_dir).as_posix()
        m = meta.loc[key]
        assert CLASSES[label] == m.label
        rows.append({"crop": key, "source_image": m.source_image, "group": m.group, "fdi": m.fdi,
                     "true": m.label})
    return T.SplitCSVDataset(samples, tf), pd.DataFrame(rows)


@torch.inference_mode()
def infer(run: Path, data_dir: Path, device: torch.device, out: Path, ckpt_name: str = "best.pt") -> pd.DataFrame:
    ckpt = T._load_torch_checkpoint(run / ckpt_name, map_location="cpu")
    model = build_model(ckpt["model_name"], num_classes=ckpt["num_classes"], in_channels=ckpt["in_channels"],
                        **{**ckpt.get("model_kwargs", {}), "pretrained": False})
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval().float()
    ds, df = load_val(data_dir, ckpt)
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    logits = torch.cat([model(x.to(device).float()).float().cpu() for x, _ in loader]).numpy().astype(np.float64)
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    df["pred"] = [CLASSES[i] for i in logits.argmax(1)]
    for i, c in enumerate(CLASSES):
        df[f"logit_{c}"] = logits[:, i]
    for i, c in enumerate(CLASSES):
        df[f"prob_{c}"] = probs[:, i]
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "val_logits.csv", index=False, float_format="%.8g")
    return df


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--out-root", type=Path, default=None, help="Ghi ra ngoài thư mục run (không đụng kết quả cũ).")
    p.add_argument("--ckpt-name", default="best.pt", help="Tên checkpoint trong thư mục run (vd best_ema.pt).")
    p.add_argument("--out-name", default=None, help="Tên thư mục experiment khi ghi (mặc định = tên thư mục cha của run).")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for run in a.runs:
        out = a.out_root / (a.out_name or run.parent.name) / run.name if a.out_root else run
        if (out / "val_logits.csv").is_file() and not a.force:
            continue
        df = infer(run, a.data_dir, dev, out, a.ckpt_name)
        acc = (df.pred == df.true).mean()
        print(f"[infer] {run}: n={len(df)} acc={acc:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
