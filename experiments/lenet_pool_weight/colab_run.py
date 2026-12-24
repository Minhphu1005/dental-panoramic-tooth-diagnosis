"""Chạy trên máy Colab. colab_job.py chèn dòng `EXP, SEED, SMOKE = ...` lên đầu file này."""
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
CONFIGS = {  # experiment -> (model, class weight mode)
    "baseline": ("lenet", "inverse"),
    "mixed": ("lenet_mixed", "inverse"),
    "sqrt": ("lenet", "sqrt"),
    "mixed_sqrt": ("lenet_mixed", "sqrt"),
}
TRAIN = ["--task", "cls5", "--batch-size", "32", "--lr", "1e-3", "--weight-decay", "1e-4",
         "--patience", "10", "--num-workers", "4", "--amp"]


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
    # Code local chưa commit: ghi đè bản GitHub bằng bản vừa upload.
    shutil.copy(C / "lenet.py", repo / "models/lenet.py")
    (repo / "experiments/lenet_pool_weight").mkdir(parents=True, exist_ok=True)
    shutil.copy(C / "run_exp.py", repo / "experiments/lenet_pool_weight/run_exp.py")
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
    print("[check] cls5 sha256 OK |", {s: sum(v for (sp, _), v in dist.items() if sp == s)
                                       for s in ("train", "val", "test")})
    print("[check] train:", {lab: n for (sp, lab), n in sorted(dist.items()) if sp == "train"})
    return data


def train_one(exp: str, seed: int, data: Path, out: Path, epochs: int) -> None:
    model, mode = CONFIGS[exp]
    if out.exists():
        shutil.rmtree(out)  # lần chạy trước bị ngắt giữa chừng: train lại từ đầu
    out.mkdir(parents=True)
    print(f"[check] exp={exp} model={model} class_weight={mode} seed={seed} epochs={epochs}", flush=True)
    run([sys.executable, "-u", "experiments/lenet_pool_weight/run_exp.py",
         "--class-weight-mode", mode, "--experiment", exp, "--",
         "--model", model, "--data-dir", str(data), "--output-dir", str(out),
         "--epochs", str(epochs), "--seed", str(seed), *TRAIN],
        cwd=C / "repo", log=out / "train_log.txt")


data = setup()
if SMOKE:  # noqa: F821
    import torch
    sys.path.insert(0, str(C / "repo"))
    from models import build_model
    for name in ("lenet", "lenet_mixed"):
        m = build_model(name, num_classes=5, in_channels=1)
        print(f"[smoke] {name}: pool={m.pool_type} params={sum(p.numel() for p in m.parameters()):,} "
              f"out={tuple(m(torch.randn(2, 1, 224, 224)).shape)}")
    for exp in CONFIGS:
        train_one(exp, 42, data, C / "smoke" / exp, epochs=1)
    print("SMOKE OK")
else:
    name = f"plw_{EXP}_seed{SEED}"  # noqa: F821
    train_one(EXP, SEED, data, C / "plw" / name, epochs=50)  # noqa: F821
    shutil.make_archive(str(C / name), "zip", C / "plw" / name)
    print("SAVED", C / f"{name}.zip")
