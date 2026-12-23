"""Web demo DENTEX: phân loại 5 lớp trên ảnh crop từng răng, so sánh model của TV1-TV4.

Chạy (từ thư mục web/):
    python build_assets.py      # 1 lần, gom trọng số + số liệu vào assets/
    python -m uvicorn app:app --port 8000
Mở http://localhost:8000
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
sys.path.insert(0, str(HERE / "model_code"))
from models import build_model  # noqa: E402  (code model chép từ nhánh main của nhóm)

sys.path.insert(0, str(HERE))
import dataset_index as dsi  # noqa: E402

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MAX_UPLOAD = 8 * 1024 * 1024

# Lớp lấy Grad-CAM: lớp tích chập cuối trước khi pool về vector.
CAM_LAYER = {"lenet": "features.4", "resnet18": "layer4", "mobilenetv2": "features", "densenet121": "features"}

for stream in (sys.stdout, sys.stderr):  # console Windows mặc định không in được tiếng Việt
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")
torch.set_num_threads(4)  # giữ CPU máy dưới mức quá tải
METRICS = json.loads((ASSETS / "metrics.json").read_text(encoding="utf-8"))
CLASSES = METRICS["classes"]
CROP_IDS = {t["crop_id"] for s in METRICS["samples"] for t in s["teeth"]}
LABELS = {t["crop_id"]: t["label"] for s in METRICS["samples"] for t in s["teeth"]}

# Tập test của dataset chuẩn (chọn theo lớp + số). Không có thư mục thì web vẫn chạy, chỉ ẩn chức năng này.
try:
    TEST_INDEX = dsi.load_test_index()
    DATASET_ERROR = None
except (OSError, ValueError) as exc:
    TEST_INDEX, DATASET_ERROR = {}, str(exc)
TEST_BY_NAME = {it["name"]: {**it, "label": cls} for cls, items in TEST_INDEX.items() for it in items}


class LoadedModel:
    def __init__(self, web_id: str) -> None:
        ckpt = torch.load(ASSETS / "weights" / f"{web_id}.pt", map_location="cpu", weights_only=True)
        self.name = ckpt["model_name"]
        self.in_channels = ckpt["in_channels"]
        self.img_size = ckpt["img_size"]
        self.norm_mode = ckpt["norm_mode"]
        self.model = build_model(self.name, num_classes=len(CLASSES), in_channels=self.in_channels,
                                 **ckpt["model_kwargs"])
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        for m in self.model.modules():  # ReLU inplace làm hỏng gradient của Grad-CAM
            if isinstance(m, (nn.ReLU, nn.ReLU6)):
                m.inplace = False
        self.cam_layer = dict(self.model.named_modules())[CAM_LAYER[self.name]]
        self.lock = threading.Lock()

    def preprocess(self, gray: Image.Image) -> torch.Tensor:
        """Giống transform val/test của train.py: resize 224, ToTensor, chuẩn hóa theo checkpoint."""
        img = gray.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)[None, None]
        if self.in_channels == 3:
            x = x.repeat(1, 3, 1, 1)
            mean, std = (IMAGENET_MEAN, IMAGENET_STD) if self.norm_mode == "imagenet" else ((0.5,) * 3, (0.5,) * 3)
            x = (x - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]
        else:
            x = (x - 0.5) / 0.5
        return x

    def predict(self, gray: Image.Image) -> dict:
        x = self.preprocess(gray)
        store: dict[str, torch.Tensor] = {}
        hook = self.cam_layer.register_forward_hook(lambda _m, _i, out: store.__setitem__("act", out))
        try:
            with self.lock, torch.enable_grad():
                logits = self.model(x)
                probs = logits.softmax(1)[0]
                pred = int(probs.argmax())
                grads = torch.autograd.grad(logits[0, pred], store["act"])[0]
        finally:
            hook.remove()
        act = store["act"].detach()
        cam = F.relu((grads.mean((2, 3), keepdim=True) * act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return {"probs": [round(float(p), 4) for p in probs], "pred": CLASSES[pred],
                "gradcam": overlay(gray, cam.numpy(), self.img_size)}


def overlay(gray: Image.Image, cam: np.ndarray, size: int) -> str:
    base = np.asarray(gray.resize((size, size), Image.Resampling.BILINEAR).convert("RGB"))
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    mixed = np.uint8(base * 0.55 + heat * 0.45)
    buf = io.BytesIO()
    Image.fromarray(mixed).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


print("Đang nạp model...", flush=True)
LOADED = {m["id"]: LoadedModel(m["id"]) for m in METRICS["models"]}
print(f"Đã nạp {len(LOADED)} model: {', '.join(LOADED)}", flush=True)

app = FastAPI(title="DENTEX demo")


class PredictRequest(BaseModel):
    crop_id: str | None = None       # răng trong ảnh mẫu
    dataset_name: str | None = None  # hoặc ảnh tập test chọn theo lớp + số, vd "val_14_03.png"
    image: str | None = None         # hoặc ảnh tải lên, dạng data URL base64
    filename: str | None = None      # tên file tải lên: trùng ảnh test chuẩn thì biết nhãn thật


def dataset_file(name: str) -> Path:
    if name not in TEST_BY_NAME:  # chỉ nhận tên có trong tập test, không đọc file tùy ý
        raise HTTPException(404, "Không có ảnh này trong tập test.")
    return dsi.CROPS_DIR / "crops" / name


def match_upload(filename: str | None, raw: bytes) -> dict | None:
    """Ảnh tải lên giống hệt (từng byte) một ảnh test chuẩn thì trả về thông tin ảnh đó."""
    if not filename:
        return None
    name = dsi.original_name(filename)
    if name in TEST_BY_NAME and dataset_file(name).read_bytes() == raw:
        return TEST_BY_NAME[name]
    return None


def predict_all(gray: Image.Image) -> list[dict]:
    return [{"id": web_id, **m.predict(gray)} for web_id, m in LOADED.items()]


@app.get("/api/meta")
def meta() -> dict:
    return METRICS


@app.get("/api/dataset")
def dataset() -> dict:
    return {"available": bool(TEST_INDEX), "error": DATASET_ERROR,
            "crops_dir": str(dsi.CROPS_DIR / "crops"), "folders_dir": str(dsi.TEST_FOLDERS),
            "folder_names": dsi.FOLDER_NAME, "classes": TEST_INDEX}


@app.get("/dataset/crop/{name}")
def dataset_crop(name: str) -> FileResponse:
    return FileResponse(dataset_file(name), headers={"Cache-Control": "max-age=86400"})


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict:
    if req.crop_id:
        if req.crop_id not in CROP_IDS:  # chỉ nhận id có trong bộ mẫu, không đọc file tùy ý
            raise HTTPException(404, "Không có răng mẫu này.")
        with Image.open(ASSETS / "samples" / "crops" / f"{req.crop_id}.png") as im:
            gray = im.convert("L")
        return {"truth": LABELS[req.crop_id], "results": predict_all(gray)}
    if req.dataset_name:
        with Image.open(dataset_file(req.dataset_name)) as im:
            gray = im.convert("L")
        return {"truth": TEST_BY_NAME[req.dataset_name]["label"], "results": predict_all(gray)}
    if req.image:
        raw = base64.b64decode(re.sub(r"^data:image/[\w.+-]+;base64,", "", req.image), validate=False)
        if len(raw) > MAX_UPLOAD:
            raise HTTPException(413, "Ảnh lớn hơn 8 MB.")
        try:
            with Image.open(io.BytesIO(raw)) as im:
                gray = im.convert("L")
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "File không phải ảnh hợp lệ.") from None
        found = match_upload(req.filename, raw)
        return {"truth": found["label"] if found else None, "matched": found, "results": predict_all(gray)}
    raise HTTPException(400, "Cần crop_id hoặc image.")


app.mount("/assets", StaticFiles(directory=ASSETS / "samples"), name="samples")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/crops_20.png")
def crops_preview() -> FileResponse:
    return FileResponse(ASSETS / "crops_20.png")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "static" / "index.html")
