"""E7-TTA: chấm best.pt trên 718 crop VAL bằng ảnh gốc và trung bình 50/50 softmax(gốc) + softmax(lật ngang).

    python experiments/lenet_E9_E11/tta.py --data-dir <cls5> --ckpt <best.pt> --out <dir>

Không train. FP32, model.eval(), inference_mode. Lật ngang: x.flip(-1) trên tensor NCHW.
Ghi <out>/tta_val.csv (logits gốc, logits lật, xác suất gốc / lật / gộp) và <out>/tta_timing.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/lenet_E4_E8"))
import train as T  # noqa: E402
from infer_val import CLASSES, load_val  # noqa: E402  (chỉ đọc split val)
from models import build_model  # noqa: E402


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


@torch.inference_mode()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = T._load_torch_checkpoint(a.ckpt, map_location="cpu")
    m = build_model(ck["model_name"], num_classes=ck["num_classes"], in_channels=ck["in_channels"],
                    **{**ck.get("model_kwargs", {}), "pretrained": False})
    m.load_state_dict(ck["model_state_dict"])
    m = m.to(dev).eval().float()
    ds, df = load_val(a.data_dir, ck)
    xs = torch.stack([ds[i][0] for i in range(len(ds))]).to(dev).float()  # 718 x 1 x 224 x 224
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

    def run(fn, bs):
        outs = []
        for i in range(0, len(xs), bs):
            outs.append(fn(xs[i:i + bs]))
        return torch.cat(outs)

    for _ in range(3):  # warm-up
        m(xs[:64])
        m(xs[:64].flip(-1))
    timing = {}
    for name, fn in (("orig", lambda x: m(x)), ("tta", lambda x: torch.stack([m(x), m(x.flip(-1))], dim=1))):
        for bs in (64, 1):
            sync()
            t0 = time.perf_counter()
            res = run(fn, bs) if bs == 64 else run(fn, 1)
            sync()
            timing[f"{name}_ms_per_img_batch{bs}"] = (time.perf_counter() - t0) / len(xs) * 1000
            if bs == 64:
                timing[f"{name}_result"] = res
    z_o = timing.pop("orig_result").cpu().numpy().astype(np.float64)
    both = timing.pop("tta_result").cpu().numpy().astype(np.float64)
    assert np.allclose(both[:, 0], z_o, atol=1e-4), "logit gốc trong TTA phải khớp lần chấm gốc"
    z_f = both[:, 1]
    p_o, p_f = softmax(z_o), softmax(z_f)
    p_t = 0.5 * p_o + 0.5 * p_f
    df["pred_orig"] = [CLASSES[i] for i in p_o.argmax(1)]
    df["pred_tta"] = [CLASSES[i] for i in p_t.argmax(1)]
    for tag, arr in (("logit_orig", z_o), ("logit_flip", z_f), ("prob_orig", p_o), ("prob_flip", p_f), ("prob_tta", p_t)):
        for i, c in enumerate(CLASSES):
            df[f"{tag}_{c}"] = arr[:, i]
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "tta_val.csv", index=False, float_format="%.8g")
    timing.update({"device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "n": len(df),
                   "ckpt": str(a.ckpt), "acc_orig": float((df.pred_orig == df.true).mean()),
                   "acc_tta": float((df.pred_tta == df.true).mean())})
    (a.out / "tta_timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(f"[tta] {a.ckpt}: acc gốc={timing['acc_orig']:.4f} TTA={timing['acc_tta']:.4f} | "
          f"ms/ảnh batch64 gốc={timing['orig_ms_per_img_batch64']:.3f} TTA={timing['tta_ms_per_img_batch64']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
