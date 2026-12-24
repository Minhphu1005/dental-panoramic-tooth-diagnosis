"""E7-TTA và E9–E11, chạy trên máy Colab. colab_job.py chèn dòng `MODE, EXP, SEED = ...` lên đầu file.

MODE = "smoke" | "tta" | "train"
"""
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

REPO = "https://github.com/Minhphu1005/dental-panoramic-tooth-diagnosis.git"
C = Path(os.environ.get("PLW_ROOT", "/content"))  # PLW_ROOT chỉ dùng khi chạy thử local
SHA256 = "e8f521d04ba7882fbf7ec9585c52cff48b92405a635b4bb81fb4e2e3c4be2e81"
CONFIGS = {  # đều là E7 (lenet_mixed25, lr 1e-3) + đúng một thay đổi
    "E9": ["--class-weight-alpha", "0.35"],
    "E10": ["--class-weight-alpha", "0.5", "--pair-lambda", "0.25"],
    "E11": ["--class-weight-alpha", "0.5", "--ema-decay", "0.995"],
}
TRAIN = ["--model", "lenet_mixed25", "--task", "cls5", "--batch-size", "32", "--lr", "1e-3",
         "--weight-decay", "1e-4", "--patience", "10", "--num-workers", "4", "--amp"]
CODE = {"lenet.py": "models/lenet.py", "run_exp.py": "experiments/lenet_E9_E11/run_exp.py",
        "tta.py": "experiments/lenet_E9_E11/tta.py", "infer_val.py": "experiments/lenet_E4_E8/infer_val.py"}


def run(cmd, cwd=None, log=None):
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(log, "w", encoding="utf-8") if log else open(os.devnull, "w") as f:
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
    if p.wait():
        raise RuntimeError(f"exit {p.returncode}: {cmd}")


def setup() -> Path:
    run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    repo = C / "repo"
    if not repo.exists():
        run(["git", "clone", "--depth", "1", "-b", "tv1", REPO, str(repo)])
    for src, dst in CODE.items():  # code local chưa commit
        (repo / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(C / src, repo / dst)
    data = C / "data/cls5"
    if not (data / "split.csv").exists():
        blob = b"".join(p.read_bytes() for p in sorted(C.glob("cls5.zip.[0-9]*")))
        if hashlib.sha256(blob).hexdigest() != SHA256:
            raise RuntimeError(f"cls5.zip hỏng ({len(blob)} byte)")
        (C / "cls5.zip").write_bytes(blob)
        with zipfile.ZipFile(C / "cls5.zip") as z:
            z.extractall(data)
    rows = list(csv.DictReader(open(data / "split.csv", encoding="utf-8")))
    dist = Counter((r["split"], r["label"]) for r in rows)
    print("[check] cls5 sha256 OK |", {s: sum(v for (sp, _), v in dist.items() if sp == s) for s in ("train", "val")})
    print("[check] train:", {lab: n for (sp, lab), n in sorted(dist.items()) if sp == "train"})
    print("[check] val:", {lab: n for (sp, lab), n in sorted(dist.items()) if sp == "val"})
    v = {r["source_image"] for r in rows if r["split"] == "val"}
    t = {r["source_image"] for r in rows if r["split"] == "train"}
    print(f"[check] val ảnh toàn hàm={len(v)} | trùng train={len(v & t)}")
    return data


def train_one(exp: str, seed: int, data: Path, out: Path, epochs: int) -> None:
    if out.exists():
        shutil.rmtree(out)  # lượt trước bị ngắt: train lại từ đầu đúng lượt này
    (out / "code").mkdir(parents=True)
    for dst in CODE.values():
        shutil.copy(C / "repo" / dst, out / "code" / Path(dst).name)
    shutil.copy(C / "repo/train.py", out / "code/train.py")
    print(f"[check] exp={exp} seed={seed} epochs={epochs} extra={CONFIGS[exp]}", flush=True)
    run([sys.executable, "-u", "experiments/lenet_E9_E11/run_exp.py", "--experiment", exp, *CONFIGS[exp], "--",
         *TRAIN, "--data-dir", str(data), "--output-dir", str(out), "--epochs", str(epochs), "--seed", str(seed)],
        cwd=C / "repo", log=out / "train_log.txt")


data = setup()
if MODE == "smoke":  # noqa: F821
    import torch
    sys.path.insert(0, str(C / "repo"))
    from models import build_model
    m = build_model("lenet_mixed25", num_classes=5, in_channels=1)
    y = m(torch.randn(8, 1, 224, 224))
    y.sum().backward()
    print(f"[smoke] lenet_mixed25: max_ratio={m.max_ratio} params={sum(p.numel() for p in m.parameters()):,} "
          f"out={tuple(y.shape)} backward=OK")
    for exp in CONFIGS:
        train_one(exp, 42, data, C / "smoke" / exp, epochs=1)
    assert (C / "smoke/E10/pair_loss_log.csv").is_file() and (C / "smoke/E11/best_ema.pt").is_file()
    print("SMOKE OK")
elif MODE == "tta":  # noqa: F821
    for s in (42, 43, 44):
        run([sys.executable, "-u", "experiments/lenet_E9_E11/tta.py", "--data-dir", str(data),
             "--ckpt", str(C / f"e7_best_seed{s}.pt"), "--out", str(C / "e7tta" / f"seed{s}")], cwd=C / "repo")
    shutil.make_archive(str(C / "e7tta"), "zip", C / "e7tta")
    print("SAVED", C / "e7tta.zip")
else:
    name = f"e911_{EXP}_seed{SEED}"  # noqa: F821
    train_one(EXP, SEED, data, C / "e911" / name, epochs=50)  # noqa: F821
    shutil.make_archive(str(C / name), "zip", C / "e911" / name)
    print("SAVED", C / f"{name}.zip")
