# TV3: Drive + gán nhãn + `evaluate.py` + MobileNetV2

> Câu trả lời mục "Phải hiểu" phải **tự viết bằng lời của mình** (CHECKLIST, quy tắc 3).

## Tiến độ

### Làm ngay
- [x] `models/mobilenet.py`: output `(8, 5)`, 2.229.701 tham số (width 1.0), qua test overfit
- [x] `tests/test_mobilenet.py`: khớp từng lớp với torchvision
- [x] `compare_results.py`: bảng so sánh + biểu đồ, thử với model giả
- [x] `evaluate.py`: qua `--self-test` (ví dụ tính tay 10 mẫu, 3 lớp), chạy được trên dữ liệu thật dạng `split.csv`
- [x] Drive chung `HK7-ML-CK/` (`DENTEX_crops/`, `checkpoints/`, `results/`)
- [ ] Chia quyền sửa thư mục Drive cho 3 thành viên
- [x] Project CVAT `HK7-DENTEX-normal` (#474792, workspace cá nhân), nhãn `normal` và `benh`
- [ ] Mời nhóm vào CVAT (cần Organization; project hiện ở workspace cá nhân)
- [ ] Hoàn thiện [hướng dẫn vẽ khung](huong_dan_ve_khung.md): thêm ảnh minh họa
- [ ] Hỏi TV1: đã tải DENTEX chưa, ảnh (b) có trùng (c) không, định dạng file nhãn

### Chờ TV1
- [ ] Upload ảnh train tập (c), nạp khung bệnh có sẵn vào nhãn `benh`
- [ ] Chia job khoảng 75 ảnh/người, gửi link + hướng dẫn
- [ ] Tự vẽ khung phần của mình
- [ ] Xuất COCO, gửi TV1
- [ ] Chấm LeNet đầu tiên của TV1 bằng `evaluate.py`

### Khi có `cls5/`
- [ ] Train MobileNetV2 (Colab/Kaggle, GPU)
- [ ] Thí nghiệm: `mobilenetv2_050`; `--no-augment`
- [ ] Grad-CAM cho cả 4 mô hình (`evaluate.py --gradcam 16`)

### Cuối kỳ
- [ ] Test cuối MobileNetV2, chạy **một lần** (`--split test --final-test`)
- [ ] Gộp bảng so sánh chung + biểu đồ: `python compare_results.py --split test --history "<thư mục checkpoint>/*/history.csv"` (script đã có)
- [ ] Viết chương "Thực nghiệm và kết quả"

## Setup CVAT (app.cvat.ai)
1. Tạo **Project**, thêm 2 nhãn kiểu rectangle: `normal`, `benh`.
2. Tạo **Task** trong project, upload ảnh train chính thức của tập (c).
3. Đặt *segment size* = 75 để chia job, giao mỗi job cho một người.
4. Upload nhãn bệnh có sẵn vào task (Upload annotations) dưới nhãn `benh`. Có thể phải đổi định dạng file nhãn DENTEX trước.
5. Vẽ thử 1 ảnh theo hướng dẫn, chụp màn hình làm ví dụ.
6. Khi xong: Export dataset dạng **COCO 1.0**, gửi TV1.

Ghi chú: Roboflow bản miễn phí để project công khai, nên dùng CVAT.

## Chạy `evaluate.py`

```bash
python evaluate.py --self-test
python evaluate.py --ckpt <thư mục checkpoint>/best.pt --data-dir data/cls5
python evaluate.py --ckpt <thư mục checkpoint>/best.pt --data-dir data/cls5 --gradcam 16
python evaluate.py --ckpt <thư mục checkpoint>/best.pt --data-dir data/cls5 --split test --final-test
```

Kết quả: `results/<tên thư mục checkpoint>/<split>/` (`metrics.json`, `confusion_matrix.png`,
`per_class.csv`, `predictions.csv`, `gradcam/`) và một dòng thêm vào `results/all_results.csv`.
Trên Colab nên đặt `--output-dir` và `--summary-csv` vào thư mục `results/` trên Drive chung.

## Phải hiểu

### C1. Setup
- Branch là gì? Vì sao mỗi người một nhánh rồi gộp qua Pull Request?
  - Trả lời:
- Vì sao không commit data và checkpoint lên GitHub?
  - Trả lời:

### C2. Nền tảng CNN
- Công thức kích thước output conv `(W − K + 2P) / S + 1`: từng ký hiệu nghĩa là gì?
  - Trả lời:
- Số tham số một lớp conv; vì sao conv ít tham số hơn fully connected?
  - Trả lời:
- Pooling, ReLU để làm gì? Bỏ hàm kích hoạt thì sao?
  - Trả lời:
- Softmax + cross-entropy: mô hình xuất ra gì, loss đo gì?
  - Trả lời:
- Một vòng train gồm 4 bước gì?
  - Trả lời:
- Overfitting là gì? Train / val / test khác nhau thế nào, vì sao test chỉ dùng một lần?
  - Trả lời:

### C3. Vẽ khung răng không bệnh
- Vì sao chỉ lấy răng trong ảnh tập (c)?
  - Trả lời:
- Vì sao không tự chẩn đoán bệnh? Giả định và giới hạn của lớp Normal?
  - Trả lời:
- Vì sao chọn trải đều các nhóm răng?
  - Trả lời:

### TV3.1. Gán nhãn
- Vì sao cần hướng dẫn chung khi nhiều người cùng gán nhãn?
  - Trả lời:

### TV3.2. MobileNetV2
- Depthwise separable conv là gì? Tính: conv 3×3, 64 → 128 kênh, conv thường và bản tách đôi tốn bao nhiêu tham số, giảm bao nhiêu lần?
  - Trả lời:
- "Inverted" residual ngược với residual của ResNet ở chỗ nào?
  - Trả lời:
- Vì sao lớp project cuối không dùng ReLU (linear bottleneck)?
  - Trả lời:
- ReLU6 là gì, vì sao dùng?
  - Trả lời:
- `width_mult` làm gì? Giảm còn 0.5 thì số tham số giảm khoảng bao nhiêu?
  - Trả lời:

### TV3.3. `evaluate.py`
- Precision, recall, F1 tính thế nào? Ví dụ từ confusion matrix.
  - Trả lời:
- Macro-F1 khác micro-F1 và weighted-F1 ra sao? Vì sao data lệch lớp chọn macro?
  - Trả lời:
- Ví dụ mô hình luôn đoán lớp đông nhất: accuracy cao, Macro-F1 thấp.
  - Trả lời:
- Trong chẩn đoán y tế, recall lớp bệnh hay precision quan trọng hơn? Vì sao?
  - Trả lời:
- Đo thời gian suy luận trên GPU phải chú ý gì?
  - Trả lời:

### TV3.4. Kết quả đầu tiên
- Đọc cùng TV1: kết quả LeNet có hợp lý không, chỗ nào đáng ngờ?
  - Trả lời:

## Cần ôn
-
