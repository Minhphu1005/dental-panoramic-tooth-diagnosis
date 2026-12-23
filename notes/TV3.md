# TV3: MobileNetV2, `evaluate.py`, Grad-CAM, so sánh kết quả

> Câu trả lời mục "Phải hiểu" phải **tự viết bằng lời của mình** (CHECKLIST, quy tắc 3).

## Việc của TV3

| Việc | Trạng thái |
|---|---|
| `models/mobilenet.py` (MobileNetV2, ảnh 1 kênh, `width_mult`) | Xong |
| `evaluate.py` (metrics, confusion matrix, tham số, tốc độ, Grad-CAM) | Xong, qua `--self-test` |
| `compare_results.py` (bảng so sánh và biểu đồ) | Xong |
| Notebook Kaggle `kaggle_tv3_mobilenetv2.ipynb`, `kaggle_tv3_compare_all_val.ipynb` | Xong |
| Drive chung `HK7-ML-CK/` | Đã tạo; **chưa chia quyền sửa cho nhóm** |
| Kiểm tra dữ liệu `cls5` | Xong (xem mục Dữ liệu) |
| Train MobileNetV2 và 2 ablation (width 0.5, không augmentation) | Xong (xem mục Kết quả) |
| Grad-CAM cho cả 4 mô hình | Xong trên val (xem mục So sánh chung) |
| Test cuối, chạy **một lần** (`--split test --final-test`) | Xong 22/12 (xem mục Kết quả test cuối) |
| Bảng so sánh chung 4 mô hình | Xong trên val (xem mục So sánh chung) |
| Chương "Thực nghiệm và kết quả" | Chưa làm |

Không cần vẽ khung tay trên CVAT nữa: răng Normal đã lấy từ khung tập (b) trùng ảnh với tập (c) (TV1 làm trong `cls5`).

## Dữ liệu `cls5` (bản TV1 cập nhật, `DENTEX_crops/cls5.zip` trên Drive)

- 6.402 ảnh xám 224×224; `split.csv` đủ cột `train.py` cần.
- Chia theo ảnh toàn cảnh, không ảnh nào nằm ở hai tập. Đã bỏ ảnh trùng `train_332` = `test_181`.
- Bản đầu có lỗi: một nửa răng Normal là răng cửa và răng nanh (hẹp), còn răng bệnh chủ yếu là răng hàm (rộng), nên ảnh Normal có nhiều viền đen hơn hẳn (67% so với khoảng 43%); chỉ nhìn viền đen đã đoán được Normal. TV1 đã chọn lại Normal theo tỉ lệ loại răng của răng bệnh (Normal còn 49%, mẹo viền đen không còn tác dụng).
- Còn lại: răng 36 của `train_696.png` (tập val) bị cắt 2 lần với 2 nhãn (Periapical Lesion và Deep Caries), khung này nằm trong khung kia. IoU 0,31 nên quy tắc gộp của TV1 (IoU > 0,5) không bắt được. Có 6 cặp khác trùng số răng trong cùng ảnh nhưng khung nằm ở vị trí khác, nhiều khả năng là hai răng khác nhau bị DENTEX ghi sai số.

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
- Gốc: lỗi nhiều nhất vẫn là nhầm Caries và Normal: 64/335 Caries bị đoán thành Normal (19%), 58/189 Normal bị đoán thành Caries (31%). Loss val có trọng số trong `history.csv` thấp nhất ở epoch 24 (0,91) rồi tăng dần tới 1,23 trong khi loss train còn 0,22: có overfit, nhưng Macro-F1 vẫn tăng tới epoch 37.
- Width 0.5: ít hơn 3,2 lần tham số, Macro-F1 chỉ thấp hơn 0,025, nằm trong mức dao động nên chưa kết luận được bản nào hơn. Trên GPU tốc độ gần như không đổi.
- Không augmentation: train đạt gần 100% accuracy, loss val tăng lên 3,5, Macro-F1 thấp hơn gốc 0,10; train lâu hơn không giúp gì. Lớp hiếm giảm mạnh (Periapical recall 0,25 so với 0,67).
- Grad-CAM: 6 ảnh đầu trong notebook ablation toàn ca đoán sai (`evaluate.py` ưu tiên chọn ca sai) nên trông như mô hình nhìn vào viền đen. Kết quả đo trên cả 718 ảnh val ở mục So sánh chung. Hình trong notebook ablation dùng lớp cũ `features.18.0`; hình đúng lớp `features.18` của cả 3 bản nằm ở notebook Kaggle "TV3 MobileNetV2 gradcam val" (chấm lại từ `best.pt`, điểm không đổi).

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

## So sánh chung cả nhóm (val, 718 răng)

Notebook Kaggle "TV3 compare all models val" (`kaggle_tv3_compare_all_val.ipynb`, Version 1, chạy 215 giây).
Chấm lại mọi `best.pt` trên Drive `HK7-ML-CK/Models` bằng cùng `evaluate.py`, cùng dữ liệu, cùng GPU T4. Code mô hình lấy từ nhánh của từng người (`tv1`, `main`, `tv4`).
Số chấm lại trùng ma trận nhầm lẫn lúc train ở 5/6 mô hình; ResNet-18 đúng nhiều hơn 1 ảnh (Macro-F1 0,6412 so với 0,6405), có thể do lúc train chấm bằng AMP còn `evaluate.py` dùng float32. Chưa đụng tập test.
Kiểm tra lại bằng notebook Kaggle "TV3 audit evaluate val": khoảng tin cậy, đo tốc độ 5 vòng, thử che viền đen.

| Run | Người | Tham số | Accuracy | Macro-F1 | Weighted-F1 | Loss val | ms/ảnh (GPU) | ms/ảnh (CPU 2 luồng) |
|---|---|---|---|---|---|---|---|---|
| DenseNet-121, pretrain ImageNet | TV4 | 6.958.981 | 0,721 | **0,720** | 0,722 | 0,99 | 15,2 | 77 |
| DenseNet-121, pretrain tooth4 | TV4 | 6.952.709 | 0,673 | 0,660 | 0,672 | 1,13 | 15,2 | 78 |
| DenseNet-121, từ đầu | TV4 | 6.952.709 | 0,646 | 0,655 | 0,649 | 0,87 | 15,2 | 76 |
| MobileNetV2, từ đầu | TV3 | 2.229.701 | 0,671 | 0,649 | 0,675 | 0,93 | 5,1 | 21 |
| ResNet-18, từ đầu | TV2 | 11.172.805 | 0,656 | 0,641 | 0,656 | 0,95 | 3,2 | 28 |
| LeNet-5 | TV1 | 61.281 | 0,558 | 0,528 | 0,564 | 1,03 | 0,35 | 2,4 |

Tốc độ: batch 1, trung vị của 5 vòng đo. Loss ở bảng này là cross-entropy không trọng số; loss trong `history.csv` có nhân class weight nên hai số không so trực tiếp được.

Khoảng tin cậy 95% của Macro-F1 (bootstrap 2.000 lần theo 102 ảnh toàn cảnh): LeNet 0,485–0,572; ResNet-18 0,590–0,688; MobileNetV2 0,602–0,692; DenseNet từ đầu 0,597–0,702; DenseNet tooth4 0,619–0,699; DenseNet ImageNet 0,675–0,760.

F1 từng lớp:

| Lớp (số mẫu val) | LeNet | ResNet-18 | MobileNetV2 | DenseNet từ đầu | DenseNet tooth4 | DenseNet ImageNet |
|---|---|---|---|---|---|---|
| Caries (335) | 0,557 | 0,694 | 0,702 | 0,659 | 0,714 | **0,738** |
| Deep Caries (80) | 0,433 | 0,506 | 0,540 | 0,541 | 0,506 | **0,616** |
| Periapical Lesion (24) | 0,282 | 0,563 | 0,500 | 0,627 | 0,625 | **0,692** |
| Impacted (90) | 0,831 | 0,894 | **0,909** | 0,877 | 0,889 | 0,892 |
| Normal (189) | 0,540 | 0,549 | 0,595 | 0,569 | 0,569 | **0,659** |

Grad-CAM và viền đen (718 ảnh val; viền đen chiếm trung bình 39,3% diện tích ảnh). Tỉ lệ dưới 1: vùng nóng rơi vào viền ít hơn mức chia đều theo diện tích. Hai cột cuối: tô viền đen thành xám rồi cho mô hình đoán lại.

| Run | Vùng nóng ở viền | Tỉ lệ | Macro-F1 khi viền xám | Dự đoán bị đổi |
|---|---|---|---|---|
| LeNet (582 ảnh; 136 ảnh có Grad-CAM trống) | 35,1% | 0,97 | 0,371 | 49% |
| ResNet-18 | 27,7% | 0,71 | 0,510 | 31% |
| MobileNetV2 | 30,5% | 0,78 | 0,581 | 20% |
| DenseNet từ đầu | 24,6% | 0,63 | 0,548 | 32% |
| DenseNet tooth4 | 21,7% | 0,55 | 0,418 | 43% |
| DenseNet ImageNet | 17,1% | 0,44 | 0,702 | 9% |

Accuracy theo nhóm răng:

| Run | Cửa (34) | Nanh (22) | Tiền hàm (138) | Hàm (524) |
|---|---|---|---|---|
| LeNet | 0,324 | 0,591 | 0,449 | 0,601 |
| ResNet-18 | 0,647 | 0,727 | 0,543 | 0,683 |
| MobileNetV2 | 0,588 | 0,682 | 0,580 | 0,700 |
| DenseNet từ đầu | 0,588 | 0,591 | 0,551 | 0,677 |
| DenseNet tooth4 | 0,618 | 0,591 | 0,674 | 0,679 |
| DenseNet ImageNet | 0,647 | 0,727 | 0,739 | 0,721 |

Quan sát:
- DenseNet pretrain ImageNet tốt nhất: hơn từng mô hình còn lại 0,06–0,19 Macro-F1, khoảng tin cậy của mọi hiệu số đều trên 0. Tốt nhất ở 4/5 lớp, đạt đỉnh sớm (epoch 15).
- ResNet-18, MobileNetV2, DenseNet từ đầu và DenseNet pretrain tooth4 (0,641–0,661) **không phân biệt được**: khoảng tin cậy của mọi hiệu số đều chứa 0. Cả bốn đều hơn LeNet rõ.
- MobileNetV2 đạt mức tương đương ResNet-18 với ít hơn 5 lần tham số, tương đương DenseNet không pretrain ImageNet với ít hơn 3 lần.
- Tốc độ không theo số tham số. Trên GPU, ResNet-18 nhanh hơn MobileNetV2 (3,2 so với 5,1 ms); trên CPU thì MobileNetV2 nhanh hơn (21 so với 28 ms).
- Viền đen: chưa kết luận được là mô hình có dùng mẹo viền đen hay không. Vùng nóng nghiêng về phía răng (trừ LeNet, gần như chia đều), nhưng tô xám viền làm Macro-F1 của MobileNetV2 giảm 0,07. Ảnh viền xám khác ảnh lúc train nên điểm giảm chưa chứng minh là học mẹo. Khi xóa răng, chỉ giữ hình dạng viền, Macro-F1 của MobileNetV2 còn 0,14, gần bằng luôn đoán Caries (0,13).
- Lỗi chung lớn nhất là nhầm Caries và Normal. Periapical Lesion chỉ có 24 mẫu nên F1 lớp này dao động mạnh (0,28–0,69).
- Theo nhóm răng: LeNet yếu ở răng cửa (0,32). Nhóm cửa (34 răng) và nanh (22 răng) ít mẫu nên không so sánh chắc được.
- Giới hạn: mỗi mô hình mới chạy 1 seed; epoch tốt nhất được chọn trên chính tập val nên điểm val hơi lạc quan. Khoảng tin cậy chưa tính dao động do seed.

## Kết quả test cuối (1.752 răng, 294 ảnh panoramic)

Chạy một lần ngày 22/12 bằng notebook `kaggle_tv3_final_test.ipynb` (Kaggle "TV3 final test cls5", phiên bản 2; phiên bản 1 dừng trước khi chấm vì thiếu cờ `--final-test`, chưa ra điểm nào). Nhóm đã chốt trước khi chạy: nhãn "kanal" tính là Deep Caries; bảng cuối gồm đúng 6 mô hình dưới đây. Kết quả nằm trên Drive `Models/TV3` sau khi tải lên.

| Mô hình | Tham số | Accuracy | Macro-F1 [CI 95%] | F1 nguồn `test` (1.504) | F1 nguồn `val` (248) | Val Macro-F1 |
|---|---|---|---|---|---|---|
| DenseNet-121 ImageNet (TV4) | 6.958.981 | 0,722 | **0,681** [0,647; 0,713] | 0,674 | 0,713 | 0,720 |
| DenseNet-121 tooth4 (TV4) | 6.952.709 | 0,679 | 0,635 [0,602; 0,666] | 0,631 | 0,651 | 0,660 |
| DenseNet-121 từ đầu (TV4) | 6.952.709 | 0,660 | 0,620 [0,591; 0,648] | 0,621 | 0,614 | 0,655 |
| **MobileNetV2 (TV3)** | 2.229.701 | 0,663 | 0,607 [0,577; 0,636] | 0,610 | 0,582 | 0,649 |
| ResNet-18 (TV2) | 11.172.805 | 0,660 | 0,601 [0,569; 0,631] | 0,594 | 0,648 | 0,641 |
| LeNet-5 (TV1) | 61.281 | 0,552 | 0,496 [0,467; 0,523] | 0,493 | 0,501 | 0,528 |

CI 95% tính bằng bootstrap 2.000 lần, lấy mẫu theo ảnh panoramic (răng cùng ảnh đi cùng nhau). Nguồn `test` có nhãn đã quy đổi (gồm "kanal"), nguồn `val` cùng hệ nhãn với train.

- Ba bản DenseNet khớp đúng số TV4 tự chấm trước đó (0,620 / 0,635 / 0,681).
- Thứ hạng giữ như trên val. Mọi mô hình giảm 0,02–0,04 so với val, đúng như dự đoán vì epoch tốt nhất được chọn trên val.
- Chênh lệch rõ (CI của hiệu số không chứa 0): ImageNet hơn mọi mô hình khác; mọi mô hình hơn LeNet; DenseNet tooth4 hơn ResNet-18 (0,034).
- Không rõ: MobileNetV2 so với ResNet-18 (+0,006), DenseNet từ đầu (−0,013), DenseNet tooth4 (−0,028); DenseNet từ đầu so với tooth4 (−0,015). Nghĩa là MobileNetV2 ngang các mô hình lớn hơn 3–5 lần, nhưng không chứng minh được là hơn.
- Accuracy theo nhóm răng (test): MobileNetV2 cửa 0,573, hàm 0,681, nanh 0,524, tiền hàm 0,625; răng nanh khó nhất với mọi mô hình trừ ImageNet.
- Đã dùng tập test, không chỉnh mô hình theo số này nữa.

## Cần hỏi nhóm

- TV1: răng 36 của `train_696.png` (val) có 2 nhãn. Đề xuất giữ nguyên dữ liệu và ghi vào phần giới hạn.
- Đã chốt 22/12: "kanal" → Deep Caries; bảng cuối gồm 6 mô hình ở mục Kết quả test cuối.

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
