# Dental Panoramic Tooth Diagnosis (DENTEX)

Đồ án Học máy & Ứng dụng: Phân loại bệnh lý răng trên ảnh X-quang toàn cảnh nha khoa (**DENTEX**), tự cài đặt và so sánh công bằng các kiến trúc CNN trên PyTorch.

- Kế hoạch tổng thể: [`PLAN.md`](PLAN.md)
- Checklist tuần 1 & câu hỏi vấn đáp: [`CHECKLIST.md`](CHECKLIST.md)

---

## 1. Cấu trúc thư mục dùng chung

```text
dental-panoramic-tooth-diagnosis/
├── prepare_data.py        # (TV1 / TV4) Cắt crop răng, chia tập theo ảnh panoramic -> split.csv
├── models/
│   ├── __init__.py        # Registry dùng chung: @register_model(...), build_model(...)
│   ├── lenet.py           # (TV1) LeNet-5
│   ├── resnet.py          # (TV2) ResNet-18 & biến thể cải tiến
│   ├── mobilenet.py       # (TV3) MobileNetV2
│   └── ...                # (TV4) Mô hình thứ 4 / Transfer learning
├── train.py               # (TV2 - dùng chung) Vòng lặp train, class weight, early stopping, checkpoint
├── evaluate.py            # (TV3 - dùng chung) Metric, confusion matrix, Grad-CAM, tốc độ suy luận
├── colab_run.ipynb        # Notebook mẫu chạy trên Google Colab + Google Drive
├── notes/                 # Ghi chú trả lời mục "Phải hiểu" (TV1.md .. TV4.md)
├── PLAN.md
├── CHECKLIST.md
└── requirements.txt
```

---

## 2. Quy ước chuẩn `split.csv` (dùng chung cho `prepare_data.py`, `train.py`, `evaluate.py`)

Thư mục dữ liệu (ví dụ `data/cls5/` hoặc `data/tooth4/`) cần chứa ảnh crop và file `split.csv` với các cột:

| Cột | Bắt buộc | Mô tả |
|---|---|---|
| `path` | Có | Đường dẫn tương đối tới ảnh crop tính từ thư mục `data-dir` (ví dụ `crops/img_0001_t02.png`). Chấp nhận alias: `filepath`, `crop_path`, `image_path`. |
| `label` | Có | Nhãn lớp: số nguyên `0..K-1` hoặc tên lớp chuỗi (ví dụ `Caries`, `Deep Caries`, `Periapical Lesion`, `Impacted`, `Normal`). Chấp nhận alias: `class_id`, `target`. |
| `split` | Có | Tập dữ liệu: `train`, `val` (hoặc `valid`/`validation`), `test`. Chia **theo ảnh panoramic gốc** để chống rò rỉ dữ liệu. |
| `source_image` | Khuyến nghị | Tên/ID ảnh panoramic gốc để kiểm tra tự động không trùng ảnh giữa `train`/`val`/`test`. |

---

## 3. Cách mỗi thành viên thêm mô hình mới vào `models/`

Chỉ cần tạo file riêng của mình trong `models/` (ví dụ `models/lenet.py`, `models/resnet.py`, `models/mobilenet.py`, `models/densenet.py`) và đăng ký bằng `@register_model`:

```python
import torch.nn as nn
from models import register_model


class MyModel(nn.Module):
    def __init__(self, num_classes: int = 5, in_channels: int = 1, **kwargs):
        super().__init__()
        ...

    def forward(self, x):
        # Input: (B, in_channels, H, W) -> Output: raw logits (B, num_classes)
        return logits


@register_model("my_model")
def build_my_model(num_classes: int = 5, in_channels: int = 1, **kwargs) -> nn.Module:
    return MyModel(num_classes=num_classes, in_channels=in_channels, **kwargs)
```

`models/__init__.py` tự động nạp các file `lenet`, `resnet`, `mobilenet`, `densenet`, `vgg`, `alexnet` nếu file đã tồn tại, nên các thành viên làm độc lập trên nhánh riêng không gây xung đột code.

---

## 4. Hướng dẫn chạy `train.py`

### Cài đặt môi trường
```bash
pip install -r requirements.txt
```

### Kiểm tra nhanh trước khi có dữ liệu thật
```bash
# 1. Xem danh sách model hiện đã đăng ký
python train.py --list-models

# 2. Test overfit trên 32 mẫu cố định (loss phải giảm về ~0, accuracy đạt 100%)
python train.py --model smoke_cnn --overfit-test

# 3. Chạy thử toàn bộ vòng lặp train/val/checkpoint với dữ liệu giả lập
python train.py --model smoke_cnn --synthetic --epochs 5 --output-dir outputs/test_run
```

### Huấn luyện trên dữ liệu thật (`cls5` hoặc `tooth4`)
```bash
python train.py \
    --model resnet18 \
    --task cls5 \
    --data-dir data/cls5 \
    --output-dir outputs/cls5_resnet18 \
    --epochs 50 \
    --batch-size 32 \
    --lr 1e-3 \
    --weight-decay 1e-4 \
    --patience 10 \
    --amp \
    --seed 42
```

### Các cờ hữu ích cho thực nghiệm & Ablation
- `--resume outputs/cls5_resnet18/last.pt`: tiếp tục train đúng epoch, optimizer và LR scheduler khi Colab ngắt.
- `--init-from outputs/tooth4_resnet18/best.pt`: nạp trọng số backbone đã pretrain (ví dụ từ T3 `tooth4`) để fine-tune sang `cls5` (tự động bỏ qua lớp `fc` khác số chiều).
- `--pretrained`: bật chế độ pretrained ImageNet (tự chuyển sang 3 kênh lặp từ ảnh xám + chuẩn hóa mean/std ImageNet).
- `--no-class-weight`: tắt trọng số lớp trong hàm `CrossEntropyLoss` (dùng cho ablation lệch lớp).
- `--no-augment`: tắt augmentation tập train (dùng cho ablation làm giàu dữ liệu).

Kết quả đầu ra trong `--output-dir`:
- `best.pt`: checkpoint có **Macro-F1 trên `val`** cao nhất (kèm cấu hình tiền xử lý & tên lớp để `evaluate.py` tự động đọc).
- `last.pt`: checkpoint ở epoch mới nhất để `--resume`.
- `history.csv`: log từng epoch (`lr`, `train_loss`, `train_acc`, `train_macro_f1`, `val_loss`, `val_acc`, `val_macro_f1`).
- `summary.json`: tổng hợp tham số, trọng số lớp, kết quả tốt nhất và confusion matrix trên `val`.

---

## 5. Đánh giá mô hình với `evaluate.py`

```bash
# Kiểm tra công thức metric bằng ví dụ tính tay (10 mẫu, 3 lớp)
python evaluate.py --self-test

# Đánh giá trên val (mặc định), kèm Grad-CAM cho 16 ảnh (ảnh đoán sai trước)
python evaluate.py --ckpt outputs/cls5_resnet18/best.pt --data-dir data/cls5 --gradcam 16

# Test cuối: chỉ chạy MỘT lần khi đã chốt mô hình
python evaluate.py --ckpt outputs/cls5_resnet18/best.pt --data-dir data/cls5 --split test --final-test
```

`evaluate.py` đọc tên mô hình, số lớp và cách chuẩn hóa ảnh từ checkpoint, nên dùng chung được cho mọi mô hình đã đăng ký.

Kết quả trong `results/<tên thư mục checkpoint>/<split>/`:
- `metrics.json`: loss, accuracy, Macro-F1, weighted-F1, precision/recall/F1 từng lớp, confusion matrix, số tham số, thời gian suy luận mỗi ảnh.
- `confusion_matrix.png`, `per_class.csv`, `predictions.csv` (từng ảnh: nhãn đúng, dự đoán, xác suất).
- `gradcam/`: ảnh Grad-CAM khi dùng `--gradcam N` (mặc định lấy lớp `Conv2d` cuối, đổi bằng `--cam-layer`).

Mỗi lần chạy thêm một dòng vào `results/all_results.csv` để gộp bảng so sánh cuối kỳ. Trên Colab nên trỏ `--output-dir` và `--summary-csv` vào thư mục `results/` trên Drive chung.

### Gộp bảng so sánh các mô hình
```bash
python compare_results.py --split val --history "outputs/*/history.csv"
```
Đọc `results/all_results.csv` (lấy lần chấm mới nhất của mỗi run) và các `history.csv`, xuất vào `results/comparison/`: `comparison.md`/`.csv` (xếp theo Macro-F1), `metrics_bar.png` (accuracy, Macro-F1), `params_vs_f1.png` (kích thước so với Macro-F1, bong bóng là tốc độ), `curves.png` (loss train/val và val Macro-F1 theo epoch).

### Kiểm tra MobileNetV2
```bash
python tests/test_mobilenet.py
```
So số tham số và kích thước từng lớp với `torchvision.models.mobilenet_v2` (chỉ dùng torchvision trong test).

---

## 6. Quy trình làm việc nhóm với Git

1. Clone repo về máy và tạo nhánh riêng: `git checkout -b tv1` (hoặc `tv2`, `tv3`, `tv4`).
2. Mỗi người làm trên file mình sở hữu + ghi câu trả lời vấn đáp vào `notes/TVx.md`.
3. Khi cần chỉnh file của thành viên khác, tạo **Pull Request** vào `main` để chủ file review.
4. Không commit dữ liệu (`data/`), trọng số (`*.pt`) hay kết quả nặng (`outputs/`) lên GitHub.
