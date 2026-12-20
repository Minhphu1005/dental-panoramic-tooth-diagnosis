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
- Bản đầu có lỗi: một nửa răng Normal là răng cửa và răng nanh (hẹp), còn răng bệnh chủ yếu là răng hàm (rộng), nên ảnh Normal có nhiều viền đen hơn hẳn (67% so với khoảng 43%); chỉ nhìn viền đen đã đoán được Normal. TV1 đã chọn lại Normal theo tỉ lệ loại răng của răng bệnh (Normal còn 49%, mẹo viền đen không còn tác dụng).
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

Cùng dữ liệu, seed 42, tối đa 50 epoch (early stopping patience 10), AdamW lr 1e-3, weight decay 1e-4, batch 32, class weight, GPU T4 (Kaggle).
Mỗi cấu hình mới chạy 1 seed; Macro-F1 trên val dao động khoảng ±0,03 giữa các epoch liền nhau.
Checkpoint và hình nằm trong tab Output của notebook Kaggle "TV3 MobileNetV2 ablation cls5" (Version 2; Version 1 là bản 30 epoch).

| Run | Tham số | Accuracy | Macro-F1 | Weighted-F1 | Loss val | Epoch tốt nhất | ms/ảnh (GPU, batch 1) |
|---|---|---|---|---|---|---|---|
| `cls5_mobilenetv2` (gốc) | 2.229.701 | 0,671 | **0,649** | 0,675 | 0,93 | 37 (dừng ở 47) | 5,5 |
| `cls5_mobilenetv2_050` (width 0.5) | 693.797 | 0,652 | 0,624 | 0,654 | 1,07 | 46 (hết 50) | 5,2 |
| `cls5_mobilenetv2_noaug` (không augmentation) | 2.229.701 | 0,610 | 0,545 | 0,604 | 2,05 | 31 (dừng ở 41) | 4,7 |

So với lần chạy 30 epoch (Macro-F1 trên val):

| Run | 30 epoch | 50 epoch | Thay đổi |
|---|---|---|---|
| Gốc | 0,612 | 0,649 | +0,038 |
| Width 0.5 | 0,556 | 0,624 | +0,068 |
| Không aug | 0,542 | 0,545 | +0,003 |

F1 từng lớp:

| Lớp (số mẫu val) | Gốc | Width 0.5 | Không aug |
|---|---|---|---|
| Caries (335) | 0,702 | 0,699 | 0,668 |
| Deep Caries (80) | 0,540 | 0,469 | 0,350 |
| Periapical Lesion (24) | 0,500 | 0,510 | 0,333 |
| Impacted (90) | 0,909 | 0,878 | 0,870 |
| Normal (189) | 0,595 | 0,566 | 0,505 |

Quan sát:
- Gốc: lỗi nhiều nhất vẫn là nhầm Caries và Normal: 64/335 Caries bị đoán thành Normal (19%), 58/189 Normal bị đoán thành Caries (31%). Loss val thấp nhất ở epoch 24 (0,91) rồi tăng dần tới 1,23 trong khi loss train còn 0,22: có overfit, nhưng Macro-F1 vẫn tăng tới epoch 37.
- Width 0.5: ít hơn 3,2 lần tham số, Macro-F1 chỉ thấp hơn 0,025, nằm trong mức dao động nên chưa kết luận được bản nào hơn. Trên GPU tốc độ gần như không đổi.
- Không augmentation: train đạt gần 100% accuracy, loss val tăng lên 3,5, Macro-F1 thấp hơn gốc 0,10; train lâu hơn không giúp gì. Lớp hiếm giảm mạnh (Periapical recall 0,25 so với 0,67).
- Grad-CAM của bản gốc (xem 6 ảnh trong notebook, toàn ca đoán sai vì `evaluate.py` ưu tiên chọn ca sai): nhiều vùng nóng nằm ở mép ảnh và viền đen, không nằm trên răng. Chưa xem ca đoán đúng nên chưa kết luận cho cả mô hình.

### Dò lr và weight decay (trên val)

Notebook Kaggle "TV3 MobileNetV2 tuning lr wd". Mỗi bản chỉ đổi một tham số so với gốc, 1 seed (42), tối đa 50 epoch.

| lr | Weight decay | Accuracy | Macro-F1 | Weighted-F1 | Loss val | Epoch tốt nhất |
|---|---|---|---|---|---|---|
| 1e-3 | 1e-4 (gốc) | 0,671 | **0,649** | 0,675 | 0,93 | 37 |
| 1e-3 | 1e-2 | 0,649 | 0,629 | 0,651 | 0,91 | 31 |
| 1e-3 | 5e-2 | 0,660 | 0,647 | 0,665 | 0,96 | 42 |
| 5e-4 | 1e-4 | 0,653 | 0,610 | 0,653 | 1,07 | 47 |
| 2e-3 | 1e-4 | 0,625 | 0,609 | 0,628 | 0,87 | 31 |

- Không bản nào hơn gốc, nên giữ lr 1e-3, weight decay 1e-4.
- Đổi lr theo cả hai hướng đều thấp hơn khoảng 0,04. Weight decay chênh trong mức dao động (±0,03), chưa kết luận được.
- Tăng weight decay không hết overfit: ở 5e-2 loss train vẫn xuống 0,19 còn loss val lên 1,15.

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
