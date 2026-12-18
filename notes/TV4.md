# TV4: DenseNet-121 + Transfer learning (T3 / ImageNet)

> Câu trả lời mục "Phải hiểu" phải **tự viết bằng lời của mình** (CHECKLIST, quy tắc 3).

## Việc của TV4

| Việc | Trạng thái |
|---|---|
| Nhánh `tv4`, commit đầu (`notes/TV4.md`) | Xong |
| Merge `tv1` vào `tv4` để dùng lại `prepare_data.py` | Xong |
| Đọc paper DenseNet, Transfer learning, CheXNet | Xong |
| `models/densenet.py` (DenseNet-121, tên layer giống torchvision) | Xong |
| Data T3 `tooth4/` (`prepare_data.py --task tooth`, PR cho TV1) | `tooth4.zip` đã lên Drive. Còn PR cho TV1 |
| Chạy thử T3 | Xong (chính là lượt B) |
| 4 lượt train: từ đầu / pretrain T3 / fine-tune từ T3 / fine-tune từ ImageNet | A (từ đầu) xong: val Macro-F1 0,6548. D (ImageNet) xong: 0,7196. B (pretrain T3) xong: val Macro-F1 `tooth4` 0,9479. C (fine-tune từ T3, LR `1e-4`) xong: 0,6367. C2 (fine-tune từ T3, LR `1e-3`) xong: 0,6605. Còn chấm test A, C2, D |
| Mục báo cáo Transfer learning + Nhận xét, kết luận + slide | Chưa làm |

Không cần vẽ khung tay (C3): răng Normal đã lấy từ khung tập (b) trùng ảnh với tập (c) (TV1 làm trong `cls5`).

## Cần báo nhóm

- TV4 đổi từ "ResNet-18 pretrained gọi thư viện" sang **DenseNet-121 tự viết**, so sánh 3 cách khởi tạo: train từ đầu, pretrain T3 (`tooth4`), pretrain ImageNet. Bản pretrain ImageNet vẫn giữ vai trò mô hình đối chiếu như PLAN.
- `tooth4` do TV4 làm. Loại 103 ảnh (b) trùng val/test chính thức của (c) theo `eda/overlap_pairs.csv` của TV1, và loại thêm 42 ảnh (b) trùng val của `cls5` (tổng 145).

## Kết quả

### TV4.2. `models/densenet.py`

Đăng ký tên `densenet121` (hoặc `densenet`). Các thay đổi so với bản gốc ghi ở đầu file.

| Phần | Cách tính | Tham số |
|---|---|---|
| Dense layer đầu block 1 (vào 64 kênh) | $2 \cdot 64 + 64 \cdot 128 + 2 \cdot 128 + 3 \cdot 3 \cdot 128 \cdot 32$ | 45.440 |
| Dense block 1 (6 layer) | | 335.040 |
| Transition 1 (256 → 128) | $2 \cdot 256 + 256 \cdot 128$ | 33.280 |
| `conv0` 1 kênh / 3 kênh | $7 \cdot 7 \cdot 64 \cdot C_{in}$ | 3.136 / 9.408 |
| `classifier` 1024 → 5 | $1024 \cdot 5 + 5$ | 5.125 |
| **Cả mạng, 1 kênh, 5 lớp** | | **6.952.709** |
| **Cả mạng, 3 kênh, 5 lớp** | | **6.958.981** |

Đã kiểm tra:

- `model(torch.randn(8, 1, 224, 224))` ra `(8, 5)`.
- So với `torchvision.models.densenet121()`: 727 key giống hệt và cùng thứ tự, `load_state_dict(strict=True)` không lỗi, `eval()` cùng input thì `allclose(atol=1e-5)` đúng.
- `pretrained=True`: bỏ `classifier.*`, nạp 725/727 key. Bản 1 kênh (`conv0` cộng theo kênh) với ảnh xám cho `features` giống torchvision với cùng ảnh lặp thành 3 kênh.
- `python train.py --model densenet121 --overfit-test --synthetic --img-size 112`: loss 1,6503 → 0,00011, acc 100% sau 100 bước. Chạy ảnh 112 vì máy local chỉ có RTX 3050 Ti 4 GB: ảnh 224 với batch 32 làm đầy VRAM nên rất chậm.
- Colab L4 (23 GB), ảnh 224, 1 kênh, `--amp`, đo forward + backward (2026-12-17):

  | Batch size | Peak VRAM | Ảnh/giây |
  |---|---|---|
  | 32 | 2,12 GB | 315 |
  | 64 | 4,11 GB | 356 |
  | 128 | 8,04 GB | 331 |

  Batch 32 (giống cả nhóm) dư VRAM xa. Batch to hơn gần như không nhanh hơn.

### TV4.3. Data T3 `tooth4`

`prepare_data.py --task tooth` (hàm `load_tooth_boxes`). Notebook: `MyDrive/TV4_densenet/tv4_tooth4_prepare.ipynb`. Kết quả: `HK7-ML-CK/DENTEX_crops/tooth4.zip` (155 MB) và `tooth4_preview/`.

- Nguồn: mọi khung răng của tập (b) (634 ảnh, 18.095 khung). Nhãn lấy từ cột `group` của `annotations_all.csv`: cửa (răng 1–2) → Incisor, nanh (3) → Canine, tiền hàm (4–5) → Premolar, hàm (6–8) → Molar. Bỏ 6 khung nhỏ hơn 30 px. Cắt giống `cls5`: nới khung 15%, đệm đen thành hình vuông, resize 224.
- Loại 145 ảnh (b) trùng ảnh mà `cls5` dùng để chọn hoặc chấm mô hình:
  - 85 trùng test chính thức, 18 trùng val chính thức (cả hai nằm trong test của `cls5`).
  - 42 trùng ảnh (c)-train mà TV1 chia vào **val của `cls5`**. Lượt C chọn `best.pt` bằng val này, nên backbone không được thấy các ảnh đó lúc pretrain. Danh sách val/test của `cls5` tính lại bằng `load_boxes` với cùng seed 42; đã đối chiếu khớp với `cls5/split.csv`.
- Loại thêm 11 ảnh trùng hệt nhau ngay trong (b) (giữ một bản mỗi nhóm).
- Chia theo ảnh, seed 42: 70% train / 15% val / 15% test.

| Lớp | train | val | test | Tổng | Tỉ lệ |
|---|---|---|---|---|---|
| Incisor | 2.626 | 568 | 571 | 3.765 | 27,6% |
| Canine | 1.315 | 281 | 283 | 1.879 | 13,8% |
| Premolar | 2.464 | 542 | 546 | 3.552 | 26,1% |
| Molar | 3.079 | 666 | 687 | 4.432 | 32,5% |
| **Tổng crop** | **9.484** | **2.057** | **2.087** | **13.628** | |
| Số ảnh | 334 | 72 | 72 | 478 | |

Xem preview bằng mắt:

- `crops_16.png`: nhãn khớp hình. Incisor và Canine hẹp, một chân; Molar to, nhiều chân. Răng hàm trên có thân răng ở dưới crop, hàm dưới ở trên crop.
- `boxes_*.png`: số FDI tăng dần từ giữa ra hai bên. Bên trái ảnh là bên phải bệnh nhân (chữ R).
- Giới hạn: nhiều khung đè nhau (ví dụ 16 lấn sang 15 và 17), nên crop thường dính một phần răng bên cạnh. Có răng bọc kim loại (vùng trắng sáng).

### Lượt A. DenseNet-121 train từ đầu trên `cls5`

Lệnh: `--model densenet121 --task cls5 --epochs 50 --batch-size 32 --lr 1e-3 --weight-decay 1e-4 --patience 10 --amp --seed 42`, Colab L4, 13,6 giây/epoch, tổng khoảng 11,5 phút. Kết quả ở `MyDrive/TV4_densenet/outputs/cls5_densenet121_scratch/`.

- Overfit test 32 crop thật: loss 1,6712 → 0,00011, acc 100%.
- Chạy đủ 50 epoch, early stopping không dừng sớm. Best ở epoch 49: **val Macro-F1 0,6548**, val acc 0,6462.
- Epoch 50: train Macro-F1 0,830, val 0,645, chênh 0,18.
- Từ epoch 34 đến 49, val loss tăng (0,857 → 0,949) nhưng val Macro-F1 vẫn tăng (0,612 → 0,655). Hai chỉ số đo hai thứ khác nhau:
  - Macro-F1 chỉ xét `argmax` (đoán đúng hay sai).
  - Cross-entropy xét xác suất gán cho lớp đúng, $-\log p_{\text{đúng}}$. Một crop đoán sai mà càng tự tin thì loss càng lớn, không có giới hạn trên.
- Kiểm chứng: chạy lại `best.pt` trên máy local cho ra val loss 0,9494 và Macro-F1 0,6548, khớp với log. 39/718 crop có $p_{\text{đúng}} < 0{,}05$ (loss mỗi crop ≥ 3,0) chiếm 48% tổng val loss. Crop sai gánh 85,5% tổng loss.
- Kết luận: sau epoch 34, mô hình đoán đúng thêm vài crop nhưng ngày càng tự tin quá mức với các crop nó đoán sai. Đây là overfit về độ tự tin (calibration), chưa phải overfit làm giảm Macro-F1. Chọn `best.pt` theo val Macro-F1 (luật chung của nhóm) là đúng.
- Nên tự cảnh giác: chênh lệch nhỏ giữa các epoch cuối (0,6465 so với 0,6548) chỉ ứng với vài crop. Periapical Lesion chỉ có 24 crop, nên 1 crop đổi kết quả là F1 lớp đó đổi khoảng 0,03. Điểm val cũng lạc quan hơn thực tế vì đã dùng val để chọn epoch; số cuối cùng phải lấy từ tập test.
- 20 epoch đầu val dao động mạnh (ví dụ epoch 18 → 19: 0,505 → 0,353), do LR `1e-3` còn cao.

Confusion matrix trên val (hàng = nhãn thật, cột = dự đoán), F1 tự tính từ ma trận:

| Thật \ Dự đoán | Caries | Deep Caries | Periapical | Impacted | Normal | F1 |
|---|---|---|---|---|---|---|
| Caries (335) | **201** | 31 | 5 | 6 | 92 | 0,659 |
| Deep Caries (80) | 22 | **46** | 1 | 3 | 8 | 0,541 |
| Periapical Lesion (24) | 2 | 3 | **16** | 0 | 3 | 0,627 |
| Impacted (90) | 0 | 1 | 0 | **82** | 7 | 0,877 |
| Normal (189) | 50 | 9 | 5 | 6 | **119** | 0,570 |

- Impacted dễ nhất (răng mọc lệch khác hẳn về hình dạng).
- Nhầm nhiều nhất là Caries ↔ Normal (92 + 50 crop), rồi Caries ↔ Deep Caries (31 + 22).

### Lượt D. DenseNet-121 fine-tune từ ImageNet trên `cls5`

Lệnh giống lượt A, chỉ khác `--pretrained --lr 1e-4`. `train.py --pretrained` ép `in_channels = 3`: ảnh xám lặp thành 3 kênh, chuẩn hóa mean/std ImageNet, rồi gọi `_load_imagenet_weights(model, 3)` trong `models/densenet.py` (nạp 725/727 tensor, `classifier` mới). Nhánh 1 kênh (cộng `conv0`) không được dùng. Notebook: `MyDrive/TV4_densenet/tv4_densenet_cls5_imagenet.ipynb`. Kết quả: `.../outputs/cls5_densenet121_imagenet/`.

- Overfit test: loss 1,7340 → 0,00259, acc 100%.
- 14,9 giây/epoch. Early stopping dừng ở epoch 25 (best ở epoch 15, rồi 10 epoch không tăng), tổng khoảng 6 phút.
- Best ở epoch 15: **val Macro-F1 0,7196**, val acc 0,7214. Chạy lại `best.pt` trên máy local (FP32) ra 0,7189: lệch 1 crop Caries so với Colab (AMP FP16), chấp nhận được.

| | A từ đầu | D ImageNet | D − A |
|---|---|---|---|
| val Macro-F1 | 0,655 | **0,720** | +0,065 |
| val acc | 0,646 | 0,721 | +0,075 |
| Best epoch | 49 | 15 | |
| Epoch đầu tiên val F1 ≥ 0,6 | 34 | **2** | |
| F1 Caries | 0,659 | 0,738 | +0,079 |
| F1 Deep Caries | 0,541 | 0,616 | +0,075 |
| F1 Periapical Lesion | 0,627 | 0,692 | +0,065 |
| F1 Impacted | 0,877 | 0,892 | +0,015 |
| F1 Normal | 0,569 | 0,659 | +0,089 |

Confusion matrix D trên val (hàng = thật, cột = dự đoán):

| Thật \ Dự đoán | Caries | Deep Caries | Periapical | Impacted | Normal |
|---|---|---|---|---|---|
| Caries (335) | **237** | 15 | 3 | 6 | 74 |
| Deep Caries (80) | 25 | **45** | 3 | 0 | 7 |
| Periapical Lesion (24) | 3 | 2 | **18** | 0 | 1 |
| Impacted (90) | 1 | 2 | 0 | **83** | 4 |
| Normal (189) | 41 | 2 | 4 | 7 | **135** |

Nhận xét:

- Dự đoán "từ đầu < ImageNet" đúng. Lớp nào cũng tăng. Impacted tăng ít nhất vì lượt A đã làm tốt lớp này.
- Hội tụ rất nhanh: val F1 vượt 0,6 ngay epoch 2, lượt A mất 34 epoch.
- Overfit mạnh và sớm: train Macro-F1 lên 0,99, train loss 0,03. Val loss thấp nhất 0,733 ở epoch 6 rồi tăng lên khoảng 1,2–1,3. Val F1 dao động trong khoảng 0,66–0,72 từ epoch 10.
- Caries ↔ Normal vẫn là cặp nhầm nhiều nhất (74 + 41 = 115 crop, lượt A là 142).
- Hai lượt khác nhau 3 thứ cùng lúc: khởi tạo, LR (`1e-3` so với `1e-4`), số kênh và cách chuẩn hóa. Khi viết báo cáo phải nói rõ phần tăng này đến từ cả gói "fine-tune từ ImageNet", không chỉ từ trọng số.
- Chênh 0,065 lớn hơn nhiều so với mức dao động giữa các epoch của D (khoảng ±0,02), nên có thể tin là D tốt hơn A trên val. Số cuối vẫn phải lấy từ tập test.

### Lượt B. DenseNet-121 train từ đầu trên `tooth4` (pretrain T3)

Lệnh giống lượt A, chỉ đổi `--task tooth4 --data-dir /content/data/tooth4`. Giữ 1 kênh, chuẩn hóa 0,5 / 0,5 để lượt C nhận đúng loại input. Notebook: `MyDrive/TV4_densenet/tv4_densenet_tooth4_scratch.ipynb`. Kết quả: `.../outputs/tooth4_densenet121_scratch/` (`best.pt` là điểm xuất phát của lượt C).

- Overfit test 32 crop thật: loss 1,5258 → 0,00008, acc 100%.
- 33 giây/epoch. Early stopping dừng ở epoch 42 (best ở epoch 32), tổng khoảng 23 phút.
- Best ở epoch 32: **val Macro-F1 0,9479**, val acc 0,9553. Val F1 vượt 0,9 từ epoch 12.
- Chấm `best.pt` một lần trên test của `tooth4` (2.087 crop): **Macro-F1 0,9368**, acc 0,9463. Gần với val, nên mô hình học được bài T3 thật.
- Ở best epoch, train Macro-F1 0,974 so với val 0,948, chênh khoảng 0,03 (lượt A chênh 0,18). Data nhiều gấp khoảng 2,4 lần và bài dễ hơn.
- Val loss thấp nhất 0,203 ở epoch 19 rồi tăng lên khoảng 0,27, trong khi val F1 vẫn tăng tới epoch 32: cùng hiện tượng tự tin quá mức như lượt A.

Confusion matrix trên test của `tooth4` (hàng = thật, cột = dự đoán):

| Thật \ Dự đoán | Incisor | Canine | Premolar | Molar | F1 |
|---|---|---|---|---|---|
| Incisor (571) | **559** | 9 | 3 | 0 | 0,972 |
| Canine (283) | 15 | **242** | 24 | 2 | 0,885 |
| Premolar (546) | 5 | 13 | **505** | 23 | 0,922 |
| Molar (687) | 0 | 0 | 18 | **669** | 0,969 |

- Chỉ nhầm giữa hai nhóm đứng cạnh nhau trên cung hàm (cửa ↔ nanh ↔ tiền hàm ↔ hàm). Cửa ↔ hàm: 0 crop. Răng cạnh nhau giống nhau, và khung đè nhau nên crop dính răng bên cạnh.
- Canine yếu nhất (F1 0,885): nằm giữa cửa và tiền hàm, lại ít mẫu nhất (13,8%).
- B chỉ cho thấy backbone học được hình dạng răng (chân, thân, kích thước). Có giúp nhận ra bệnh (vùng tối của sâu răng, quanh chóp) hay không thì phải xem lượt C.

### Lượt C. DenseNet-121 fine-tune từ T3 (`best.pt` của lượt B) trên `cls5`

Lệnh giống lượt A, chỉ khác `--init-from .../tooth4_densenet121_scratch/best.pt --lr 1e-4`. Input 1 kênh, chuẩn hóa 0,5 / 0,5 như A và B. Notebook: `MyDrive/TV4_densenet/tv4_densenet_cls5_from_tooth4.ipynb`. Kết quả: `.../outputs/cls5_densenet121_from_tooth4/`.

- `--init-from` nạp 725/727 tensor. Bỏ `classifier.weight` $(4, 1024)$ và `classifier.bias` $(4,)$ vì khác shape với mô hình 5 lớp. Đã kiểm tra `conv0` và `norm5.running_mean` giống hệt B.
- Overfit test 100 bước **FAILED**: loss 1,96 → 0,163 (ngưỡng < 0,05), dù acc đã 100%. Chạy lại 300 bước thì PASSED: 1,96 → 0,012. Không phải lỗi, chỉ học chậm. Đo trên 32 crop train `cls5` trước khi train, chế độ `train()`:

  | Backbone | Norm feature | Tách lớp bệnh (phương sai giữa lớp / trong lớp) |
  |---|---|---|
  | Ngẫu nhiên | 12,4 | 0,385 |
  | B (T3) | 11,8 | 0,112 |
  | ImageNet | 24,5 | 0,163 |

  Feature ImageNet lớn gấp khoảng 2 lần nên với cùng LR, logit đổi nhanh hơn. Feature B tách lớp bệnh kém nhất (chỉ 32 crop, có lớp chỉ 1–2 crop, nên chỉ là dấu hiệu).
- 13,8 giây/epoch. Early stopping dừng ở epoch 48 (best ở epoch 38), tổng khoảng 11 phút.
- Best ở epoch 38: **val Macro-F1 0,6367**, val acc 0,6560.
- t-SNE feature val `cls5` của backbone B **trước khi fine-tune**: chia thành nhiều cụm rõ, nhưng mỗi cụm trộn đều Caries, Normal, Deep Caries (nhiều khả năng là các cụm nhóm răng). Chỉ Impacted gom về một vùng (răng mọc lệch phần lớn là răng hàm số 8). Backbone ngẫu nhiên: một dải trộn lẫn.

| | A từ đầu | C từ T3 | D ImageNet | C − A | C − D |
|---|---|---|---|---|---|
| val Macro-F1 | 0,655 | 0,637 | **0,720** | −0,018 | −0,083 |
| val acc | 0,646 | 0,656 | 0,721 | +0,010 | −0,065 |
| Best epoch | 49 | 38 | 15 | | |
| Epoch đầu tiên val F1 ≥ 0,6 | 34 | 27 | 2 | | |
| F1 Caries | 0,659 | 0,683 | 0,738 | +0,024 | −0,055 |
| F1 Deep Caries | 0,541 | 0,508 | 0,616 | −0,033 | −0,108 |
| F1 Periapical Lesion | 0,627 | 0,515 | 0,692 | −0,112 | −0,177 |
| F1 Impacted | 0,877 | 0,877 | 0,892 | 0,000 | −0,015 |
| F1 Normal | 0,569 | 0,600 | 0,659 | +0,031 | −0,059 |

Confusion matrix C trên val (hàng = thật, cột = dự đoán):

| Thật \ Dự đoán | Caries | Deep Caries | Periapical | Impacted | Normal |
|---|---|---|---|---|---|
| Caries (335) | **209** | 35 | 13 | 6 | 72 |
| Deep Caries (80) | 19 | **46** | 4 | 4 | 7 |
| Periapical Lesion (24) | 2 | 3 | **17** | 0 | 2 |
| Impacted (90) | 1 | 4 | 0 | **82** | 3 |
| Normal (189) | 46 | 13 | 8 | 5 | **117** |

Nhận xét:

- Dự đoán "từ đầu < T3 < ImageNet" sai ở T3: thực tế **T3 ≈ từ đầu < ImageNet**. C − A = −0,018 nằm trong mức dao động của A giữa các epoch cuối (0,6465–0,6548), nên coi là ngang nhau.
- Periapical Lesion giảm mạnh (0,627 → 0,515) dù đoán đúng 17/24 (A đúng 16/24): F1 giảm vì có thêm 13 crop Caries và 8 crop Normal bị đoán nhầm thành Periapical. Lớp chỉ có 24 crop nên F1 lớp này rất nhạy.
- Giải thích có thể: T3 giải được bằng **hình dạng tổng thể** (chân, thân, kích thước), còn bệnh nằm ở **chi tiết cục bộ** (vùng tối nhỏ trên men, quanh chóp). Feature của B nhóm theo loại răng, không theo bệnh (t-SNE). Feature ImageNet tổng quát hơn (cạnh, vân, đốm ở nhiều cỡ) và học từ 1,2 triệu ảnh so với 13,6 nghìn crop. Khớp với Yosinski 2014: lớp càng sâu càng đặc thù cho bài pretrain.
- Đường cong: C ổn định nhất (val không nhảy như A, val loss không vọt lên như D, thấp nhất 0,879 ở epoch 14) và overfit ít nhất (train F1 0,77, val 0,64). Nhưng C **underfit**: train F1 chỉ 0,77 (A khoảng 0,83, D 0,97), train loss đứng ở khoảng 0,43 khi LR cosine đã gần 0.
- C khác A hai thứ cùng lúc: khởi tạo và LR (`1e-4` so với `1e-3`). Chưa thể kết luận "T3 không giúp" cho tới khi chạy C với LR `1e-3` (giống hệt A, chỉ khác khởi tạo).

### Lượt C2. Giống lượt C nhưng LR `1e-3`

Lệnh giống hệt lượt A, chỉ thêm `--init-from .../tooth4_densenet121_scratch/best.pt`. C2 khác A **đúng một thứ**: khởi tạo. Notebook: `MyDrive/TV4_densenet/tv4_densenet_cls5_from_tooth4_lr1e-3.ipynb`. Kết quả: `.../outputs/cls5_densenet121_from_tooth4_lr1e-3/`.

- Overfit test: loss 1,9627 → 0,00017 (bước 20 đã 0,062). Lượt C FAILED ở 100 bước đúng là do LR nhỏ.
- 14 giây/epoch. Early stopping dừng ở epoch 44 (best ở epoch 34), tổng khoảng 10 phút.
- Best ở epoch 34: **val Macro-F1 0,6605**, val acc 0,6727.

| | A từ đầu | C (T3, `1e-4`) | C2 (T3, `1e-3`) | D ImageNet | C2 − A |
|---|---|---|---|---|---|
| val Macro-F1 | 0,655 | 0,637 | 0,661 | **0,720** | +0,006 |
| val acc | 0,646 | 0,656 | 0,673 | 0,721 | +0,026 |
| Best epoch | 49 | 38 | 34 | 15 | |
| Epoch đầu tiên val F1 ≥ 0,6 | 34 | 27 | 15 | 2 | |
| Train F1 ở best epoch | 0,822 | 0,768 | 0,938 | 0,965 | |
| F1 Caries | 0,659 | 0,683 | 0,714 | 0,738 | +0,055 |
| F1 Deep Caries | 0,541 | 0,508 | 0,506 | 0,616 | −0,036 |
| F1 Periapical Lesion | 0,627 | 0,515 | 0,625 | 0,692 | −0,002 |
| F1 Impacted | 0,877 | 0,877 | 0,889 | 0,892 | +0,012 |
| F1 Normal | 0,569 | 0,600 | 0,569 | 0,659 | 0,000 |

Confusion matrix C2 trên val (hàng = thật, cột = dự đoán):

| Thật \ Dự đoán | Caries | Deep Caries | Periapical | Impacted | Normal |
|---|---|---|---|---|---|
| Caries (335) | **246** | 34 | 4 | 4 | 47 |
| Deep Caries (80) | 29 | **45** | 1 | 2 | 3 |
| Periapical Lesion (24) | 4 | 5 | **15** | 0 | 0 |
| Impacted (90) | 0 | 5 | 0 | **80** | 5 |
| Normal (189) | 75 | 9 | 4 | 4 | **97** |

Nhận xét:

- **Pretrain T3 không làm tăng Macro-F1.** C2 − A = +0,006, trong khi val F1 của C2 trong 15 epoch cuối dao động 0,614–0,660. Thứ tự: từ đầu ≈ T3 < ImageNet. Dự đoán "từ đầu < T3 < ImageNet" đúng ở ImageNet, sai ở T3.
- T3 giúp **hội tụ nhanh hơn**: val F1 vượt 0,6 ở epoch 15 (A: epoch 34). Backbone đã biết hình dạng răng, nhưng điểm cuối vẫn ngang A.
- LR quyết định underfit hay overfit: C (`1e-4`) underfit (train F1 0,77); C2 (`1e-3`) overfit mạnh (train 0,94, val 0,66, chênh 0,28; val loss thấp nhất 0,794 ở epoch 13 rồi tăng lên khoảng 1,65). Không mức LR nào vượt A rõ, nên kết luận không phụ thuộc vào việc chọn LR.
- C2 đoán Caries tốt hơn (246/335) nhưng đẩy nhiều Normal sang Caries hơn (75 crop, A là 50). Tổng nhầm Caries ↔ Normal: A 142, C2 122, D 115.
- Giới hạn: mỗi lượt 1 seed (42). Chênh khoảng 0,02 giữa A, C, C2 không phân biệt được với nhiễu; chỉ khoảng cách của D (+0,06) đủ lớn. Mọi số trên là val, đã dùng để chọn epoch.
- Mô hình đem chấm test: A, C2 (chọn C2 thay C vì val cao hơn), D. Mỗi mô hình chấm test đúng một lần.

## Phải hiểu

### C1. Setup
- Branch là gì? Vì sao mỗi người một nhánh rồi gộp qua Pull Request?
  - Trả lời:
- Vì sao không commit data và checkpoint lên GitHub?
  - Trả lời:

### C2. Nền tảng CNN
- Công thức kích thước output conv $\frac{W - K + 2P}{S} + 1$: từng ký hiệu nghĩa là gì?
  - Trả lời:
- Số tham số một lớp conv $K \times K \times C_{in} \times C_{out}$ (+ $C_{out}$ bias); vì sao conv ít tham số hơn fully connected?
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

### TV4.1. DenseNet và Transfer learning
- ResNet **cộng** shortcut ($x + F(x)$), DenseNet **nối** (concat) feature. Khác nhau thế nào, mỗi cách lợi gì?
  - Trả lời:
- Growth rate $k$ là gì? Tính số kênh ra sau dense block 1 (đầu vào 64 kênh, 6 layer, $k = 32$).
  - Trả lời:
- Bottleneck 1×1 trong dense layer ($4k$ kênh) dùng để làm gì?
  - Trả lời:
- Transition layer làm gì? Vì sao cần nó?
  - Trả lời:
- Vì sao DenseNet ít tham số hơn ResNet mà vẫn rất sâu?
  - Trả lời:
- Vì sao DenseNet tốn bộ nhớ GPU khi train?
  - Trả lời:
- Transfer learning là gì? Lớp đầu và lớp cuối của CNN học loại feature khác nhau thế nào?
  - Trả lời:
- Fine-tune toàn bộ khác feature extraction (đóng băng backbone) ra sao? Vì sao fine-tune dùng learning rate nhỏ hơn?
  - Trả lời:
- ImageNet là ảnh màu tự nhiên, data mình là X-quang xám. Dự đoán: pretrain ImageNet có giúp không? So với pretrain T3 thì sao?
  - Dự đoán (ghi trước khi train, tuần 2 đối chiếu): từ đầu < pretrain T3 < pretrain ImageNet.

### TV4.2. `models/densenet.py`
- Trọng số pretrained là gì? Vì sao chỉ nạp được khi tên và shape khớp?
  - Trả lời:
- Vì sao không nạp được trọng số ResNet vào DenseNet?
  - Trả lời:
- Tự tính số tham số của dense layer đầu tiên trong block 1 (input 64 kênh, $k = 32$), kể cả BN.
  - Trả lời:
- Vì sao cộng trọng số `conv0` theo chiều kênh thì vẫn giữ được ý nghĩa pretrain với ảnh xám?
  - Trả lời:
- BN ở `train()` và `eval()` khác nhau thế nào? Vì sao test khớp output phải để `eval()`?
  - Trả lời:

### TV4.3. Data T3 `tooth4`
- Vì sao gom 4 nhóm thay vì 8 số răng (hoặc 32 răng)?
  - Trả lời:
- Vì sao ảnh trùng tập test bài chính phải bị loại khỏi pretrain?
  - Trả lời:
- Bài T3 và bài 5 lớp chia sẻ những feature gì?
  - Trả lời:

### TV4.4. Chạy thử T3
- Khi fine-tune từ T3 sang 5 lớp thì lớp nào giữ, lớp nào thay?
  - Trả lời:

## Cần ôn
-
