"""E4–E8, chạy trên máy Colab. colab_job.py chèn dòng `EXP, SEED, SMOKE = ...` lên đầu file này."""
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
CONFIGS = {  # experiment -> (model, alpha, lr)
    "E4": ("lenet", 0.75, "1e-3"),          # avg
    "E5": ("lenet_mixed", 0.75, "1e-3"),    # 50% avg + 50% max
    "E6": ("lenet_mixed", 0.65, "1e-3"),
    "E7": ("lenet_mixed25", 0.50, "1e-3"),  # 75% avg + 25% max
    "E8": ("lenet_mixed", 0.50, "3e-3"),
}
TRAIN = ["--task", "cls5", "--batch-size", "32", "--weight-decay", "1e-4",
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
    (repo / "experiments/lenet_E4_E8").mkdir(parents=True, exist_ok=True)
    shutil.copy(C / "run_exp.py", repo / "experiments/lenet_E4_E8/run_exp.py")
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
    print("[check] val:", {lab: n for (sp, lab), n in sorted(dist.items()) if sp == "val"})
    val_img = {r["source_image"] for r in rows if r["split"] == "val"}
    tr_img = {r["source_image"] for r in rows if r["split"] == "train"}
    print(f"[check] val ảnh toàn hàm={len(val_img)} | trùng train={len(val_img & tr_img)}")
    return data


def train_one(exp: str, seed: int, data: Path, out: Path, epochs: int) -> None:
    model, alpha, lr = CONFIGS[exp]
    if out.exists():
        shutil.rmtree(out)  # lần chạy trước bị ngắt giữa chừng: train lại từ đầu
    (out / "code").mkdir(parents=True)
    for f in ("models/lenet.py", "experiments/lenet_E4_E8/run_exp.py", "train.py"):  # mã nguồn thực chạy
        shutil.copy(C / "repo" / f, out / "code" / Path(f).name)
    print(f"[check] exp={exp} model={model} alpha={alpha} lr={lr} seed={seed} epochs={epochs}", flush=True)
    run([sys.executable, "-u", "experiments/lenet_E4_E8/run_exp.py",
         "--class-weight-alpha", str(alpha), "--experiment", exp, "--",
         "--model", model, "--data-dir", str(data), "--output-dir", str(out), "--lr", lr,
         "--epochs", str(epochs), "--seed", str(seed), *TRAIN],
        cwd=C / "repo", log=out / "train_log.txt")


data = setup()
if SMOKE:  # noqa: F821
    import torch
    sys.path.insert(0, str(C / "repo"))
    import torch.nn.functional as F
    import train as T
    from models import build_model
    from models.lenet import MixedPool2d
    sys.path.insert(0, str(C / "repo/experiments/lenet_E4_E8"))
    from run_exp import power_class_weights
    for name in ("lenet", "lenet_mixed", "lenet_mixed25"):
        m = build_model(name, num_classes=5, in_channels=1)
        y = m(torch.randn(8, 1, 224, 224))
        y.sum().backward()
        print(f"[smoke] {name}: pool={m.pool_type} max_ratio={m.max_ratio} "
              f"params={sum(p.numel() for p in m.parameters()):,} out={tuple(y.shape)} backward=OK")
    x = torch.randn(2, 16, 53, 53)
    assert torch.equal(MixedPool2d(5, 0.0)(x), F.adaptive_avg_pool2d(x, 5))
    assert torch.equal(MixedPool2d(5, 0.5)(x), 0.5 * F.adaptive_avg_pool2d(x, 5) + 0.5 * F.adaptive_max_pool2d(x, 5))
    rows = list(csv.DictReader(open(data / "split.csv", encoding="utf-8")))
    names = ["Caries", "Deep Caries", "Periapical Lesion", "Impacted", "Normal"]
    t = [names.index(r["label"]) for r in rows if r["split"] == "train"]
    assert torch.allclose(power_class_weights(t, 5, 1.0), T.compute_class_weights(t, 5), atol=1e-6)
    for a in (1.0, 0.75, 0.65, 0.5):
        print(f"[smoke] alpha={a}: weights={[round(float(w), 3) for w in power_class_weights(t, 5, a)]}")
    print("[smoke] beta=0 / 0.5 và alpha=1 khôi phục đúng cách cũ")
    for exp in CONFIGS:
        train_one(exp, 42, data, C / "smoke" / exp, epochs=1)
    print("SMOKE OK")
else:
    name = f"e48_{EXP}_seed{SEED}"  # noqa: F821
    train_one(EXP, SEED, data, C / "e48" / name, epochs=50)  # noqa: F821
    shutil.make_archive(str(C / name), "zip", C / "e48" / name)
    print("SAVED", C / f"{name}.zip")
