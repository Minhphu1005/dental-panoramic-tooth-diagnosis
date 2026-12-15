# TV3: MobileNetV2, `evaluate.py`, Grad-CAM, so sánh kết quả

> Câu trả lời mục "Phải hiểu" phải **tự viết bằng lời của mình** (CHECKLIST, quy tắc 3).

## Việc của TV3

| Việc | Trạng thái |
|---|---|
| `models/mobilenet.py` (MobileNetV2, ảnh 1 kênh, `width_mult`) | Xong |
| `tests/test_mobilenet.py` (khớp từng lớp với torchvision) | Xong, 6/6 test qua |
| `evaluate.py` (metrics, confusion matrix, tham số, tốc độ, Grad-CAM) | Xong, qua `--self-test` |
| `compare_results.py` (bảng so sánh và biểu đồ) | Xong |
| Notebook Kaggle `kaggle_tv3_mobilenetv2.ipynb` | Xong |
| Drive chung `HK7-ML-CK/` | Đã tạo; **chưa chia quyền sửa cho nhóm** |
| Kiểm tra dữ liệu `cls5` | Xong (xem mục Dữ liệu) |
| Train MobileNetV2 và 2 ablation (width 0.5, không augmentation) | Xong (xem mục Kết quả) |
| Grad-CAM cho cả 4 mô hình | Chờ `best.pt` của TV1, TV2, TV4 |
| Test cuối, chạy **một lần** (`--split test --final-test`) | Chờ cả nhóm chốt mô hình |
| Bảng so sánh chung 4 mô hình | Chờ kết quả cả nhóm |
| Chương "Thực nghiệm và kết quả" | Chưa làm |

Không cần vẽ khung tay trên CVAT nữa: răng Normal đã lấy từ khung tập (b) trùng ảnh với tập (c) (TV1 làm trong `cls5`).

## Dữ liệu `cls5` (bản TV1 cập nhật, `DENTEX_crops/cls5.zip` trên Drive)

- 6.402 ảnh xám 224×224; `split.csv` đủ cột `train.py` cần.
- Chia theo ảnh toàn cảnh, không ảnh nào nằm ở hai tập. Đã bỏ ảnh trùng `train_332` = `test_181`.
- Bản đầu có lỗi: khung Normal hẹp hơn khung bệnh nên ảnh Normal có nhiều viền đen hơn hẳn (67% so với khoảng 43%); chỉ nhìn viền đen đã đoán được Normal. TV1 đã sửa (Normal còn 49%, mẹo viền đen không còn tác dụng).
- Còn lại: răng 36 của `train_696.png` (tập val) bị cắt 2 lần với 2 nhãn (Periapical Lesion và Deep Caries).

| Lớp | Train | Val | Test |
|---|---|---|---|
| Caries | 1.819 | 335 | 840 |
| Deep Caries | 454 | 80 | 167 |
| Periapical Lesion | 134 | 24 | 84 |
| Impacted | 514 | 90 | 261 |
| Normal | 1.011 | 189 | 400 |
| **Tổng** | **3.932** | **718** | **1.752** |

Val là 15% tách từ train chính thức; test là val và test chính thức gộp lại.

## Kết quả trên val (718 răng)

Cùng dữ liệu, seed 42, 30 epoch, AdamW lr 1e-3, weight decay 1e-4, batch 32, class weight, GPU T4 (Kaggle).
Mỗi cấu hình mới chạy 1 seed; Macro-F1 trên val dao động khoảng ±0,03 giữa các epoch liền nhau.
Checkpoint và hình nằm trong tab Output của notebook Kaggle "TV3 MobileNetV2 ablation cls5".

| Run | Tham số | Accuracy | Macro-F1 | Weighted-F1 | Loss val | ms/ảnh (GPU, batch 1) |
|---|---|---|---|---|---|---|
| `cls5_mobilenetv2` (gốc) | 2.229.701 | 0,625 | **0,612** | 0,630 | 0,94 | 4,9 |
| `cls5_mobilenetv2_050` (width 0.5) | 693.797 | 0,589 | 0,556 | 0,604 | 0,99 | 5,2 |
| `cls5_mobilenetv2_noaug` (không augmentation) | 2.229.701 | 0,617 | 0,542 | 0,610 | 1,75 | 5,0 |

F1 từng lớp:

| Lớp (số mẫu val) | Gốc | Width 0.5 | Không aug |
|---|---|---|---|
| Caries (335) | 0,639 | 0,643 | 0,681 |
| Deep Caries (80) | 0,485 | 0,426 | 0,380 |
| Periapical Lesion (24) | 0,469 | 0,326 | 0,278 |
| Impacted (90) | 0,894 | 0,865 | 0,874 |
| Normal (189) | 0,572 | 0,521 | 0,499 |

Quan sát:
- Gốc: lỗi nhiều nhất là Caries bị đoán thành Normal (85/335, 25%). Từ khoảng epoch 20, loss train vẫn giảm (0,40) nhưng loss val đi lên lại (đáy 0,86).
- Width 0.5: ít hơn 3,2 lần tham số, Macro-F1 giảm 0,056; giảm nhiều nhất ở lớp hiếm (Periapical). Trên GPU tốc độ gần như không đổi.
- Không augmentation: train đạt gần 100% accuracy, loss val tăng lên 2,9, Macro-F1 giảm 0,07, lớp hiếm giảm mạnh (Periapical recall 0,21). Accuracy gần bằng gốc nhờ lớp đông nhất (Caries) nên phải nhìn Macro-F1.
- Grad-CAM của bản gốc: phần lớn tập trung vào thân răng; vài ảnh còn vệt ở mép ảnh.

## Cần hỏi nhóm

- TV1: răng 36 của `train_696.png` giữ nhãn nào?
- TV1: nhãn "kanal" ở tập test đã quy thành Deep Caries chưa?
- TV1: có làm bộ `tooth4` để pretrain (bước T3) không?
- Cả nhóm: email để chia quyền sửa thư mục Drive.

## Cách chạy

Train và chấm trên Kaggle: import `kaggle_tv3_mobilenetv2.ipynb`, bật **GPU** và **Internet** trong Settings
(tài khoản cần xác minh số điện thoại), sửa `RUNS` nếu cần, rồi **Save Version → Save & Run All**.

Chạy tay:

```bash
python evaluate.py --self-test
python evaluate.py --ckpt <thư mục checkpoint>/best.pt --data-dir data/cls5
python evaluate.py --ckpt <thư mục checkpoint>/best.pt --data-dir data/cls5 --gradcam 16
python evaluate.py --ckpt <thư mục checkpoint>/best.pt --data-dir data/cls5 --split test --final-test   # chỉ chạy một lần, cuối kỳ
python compare_results.py --split val --history "outputs/*/history.csv"
```

Kết quả: `results/<tên thư mục checkpoint>/<split>/` (`metrics.json`, `confusion_matrix.png`,
`per_class.csv`, `predictions.csv`, `gradcam/`) và một dòng thêm vào `results/all_results.csv`.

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

### C3. Lớp Normal
- Răng Normal lấy từ đâu? Vì sao chỉ lấy răng trong ảnh tập (c)?
  - Trả lời:
- Vì sao không tự chẩn đoán bệnh? Giả định và giới hạn của lớp Normal?
  - Trả lời:
- Vì sao chọn trải đều các nhóm răng?
  - Trả lời:
- Lỗi viền đen ở bản dữ liệu đầu là gì, vì sao nguy hiểm?
  - Trả lời:

### TV3.1. MobileNetV2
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
- Vì sao ảnh đầu vào chỉ có 1 kênh?
  - Trả lời:

### TV3.2. `evaluate.py`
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
- Grad-CAM hoạt động thế nào? Nhìn vào đâu để biết mô hình học đúng chỗ?
  - Trả lời:

### TV3.3. Kết quả và ablation
- Vì sao bỏ augmentation thì train gần 100% mà val lại kém đi?
  - Trả lời:
- Vì sao width 0.5 ít hơn 3 lần tham số mà trên GPU không nhanh hơn?
  - Trả lời:
- Vì sao Caries hay bị đoán thành Normal?
  - Trả lời:
- Chạy 1 seed có đủ để kết luận không? Muốn chắc hơn thì làm gì?
  - Trả lời:

## Cần ôn
-
