# Thành viên 4: DenseNet-121 và transfer learning

> Câu trả lời mục "Phải hiểu" phải **tự viết bằng lời của mình** (CHECKLIST, quy tắc 3).

## Các tên dùng trong ghi chú

| Tên | Nghĩa |
|---|---|
| **Bài chính** (`cls5`) | Phân loại một răng (crop cắt từ ảnh X-quang panoramic) vào 5 lớp: Caries, Deep Caries, Periapical Lesion, Impacted, Normal. Data do Thành viên 1 làm. |
| **Bài phụ nhóm răng** (`tooth4`, trong PLAN gọi là T3) | Phân loại một răng vào 4 nhóm: răng cửa (Incisor), răng nanh (Canine), răng tiền hàm (Premolar), răng hàm (Molar). Data do Thành viên 4 làm, nhãn có sẵn trong DENTEX. Chỉ dùng để pretrain cho bài chính. |
| **Tập (b), tập (c)** | Hai phần của bộ DENTEX. Tập (b): khung của mọi răng kèm số răng, không ghi bệnh. Tập (c): khung của răng bệnh kèm số răng và tên bệnh. |
| **Checkpoint nhóm răng** | `best.pt` của lượt pretrain trên bài phụ nhóm răng, dùng làm điểm xuất phát khi fine-tune sang bài chính. |

## Việc của Thành viên 4

| Việc | Trạng thái |
|---|---|
| Tạo nhánh `tv4`, file ghi chú này | Xong |
| Đọc paper DenseNet, transfer learning (Yosinski 2014), CheXNet | Xong |
| Viết DenseNet-121 (`models/densenet.py`) | Xong |
| Làm data bài phụ nhóm răng (`prepare_data.py --task tooth` → `tooth4.zip`) | Xong. Còn tạo Pull Request cho Thành viên 1 review |
| 4 lượt train (train từ đầu, pretrain nhóm răng, fine-tune từ checkpoint nhóm răng, fine-tune từ ImageNet) và chấm test | Xong |
| Báo cáo: mục Transfer learning, Nhận xét và kết luận; làm slide | Chưa làm |

Không cần vẽ khung răng bằng tay: răng Normal của bài chính đã lấy từ khung của tập (b) (Thành viên 1 làm).

## Cần báo nhóm

- Thành viên 4 đổi từ "ResNet-18 pretrained gọi thư viện" sang **DenseNet-121 tự viết**, so sánh 3 cách khởi tạo cho bài chính: ngẫu nhiên (train từ đầu), từ checkpoint nhóm răng, từ ImageNet. Bản fine-tune từ ImageNet vẫn giữ vai trò mô hình đối chiếu như PLAN.
- Data bài phụ nhóm răng loại 145 ảnh của tập (b) trùng với ảnh val/test của bài chính, để không rò rỉ.

## Kết quả cuối cùng: tập test của bài chính

1.752 crop từ 294 ảnh. Mỗi mô hình chấm đúng một lần, bằng `best.pt` đã chọn theo val. Notebook: `notebooks/tv4/tv4_test_eval_A_C2_D.ipynb`. Kết quả: `outputs/test_eval/`.

| | Train từ đầu | Fine-tune từ checkpoint nhóm răng | Fine-tune từ ImageNet |
|---|---|---|---|
| **test Macro-F1** | 0,620 | 0,635 | **0,681** |
| test acc | 0,660 | 0,679 | 0,721 |
| F1 Caries | 0,689 | 0,715 | 0,758 |
| F1 Deep Caries | 0,429 | 0,442 | 0,502 |
| F1 Periapical Lesion | 0,475 | 0,530 | 0,588 |
| F1 Impacted | 0,899 | 0,868 | 0,910 |
| F1 Normal | 0,609 | 0,620 | 0,648 |
| val Macro-F1 (để so) | 0,655 | 0,661 | 0,720 |

Kết luận:

- **Fine-tune từ ImageNet tốt nhất rõ ràng**: hơn train từ đầu 0,061 Macro-F1, lớp nào cũng tăng.
- **Pretrain trên bài phụ nhóm răng gần như không giúp**: chỉ hơn train từ đầu 0,015, quá nhỏ để khẳng định (mỗi cách chỉ chạy 1 seed). Nó chỉ giúp hội tụ nhanh hơn (val Macro-F1 vượt 0,6 ở epoch 15, train từ đầu mất 34 epoch).
- Dự đoán ban đầu "từ đầu < nhóm răng < ImageNet" đúng về thứ tự, nhưng khoảng cách giữa train từ đầu và pretrain nhóm răng rất nhỏ.
- Lý do có thể: bài phụ nhóm răng giải được bằng **hình dạng tổng thể** của răng (chân, thân, kích thước), còn bệnh nằm ở **chi tiết nhỏ** (vùng tối trên men răng, quanh chóp chân răng). Feature ImageNet tổng quát hơn và học từ 1,2 triệu ảnh, so với 13,6 nghìn crop răng. Khớp với Yosinski 2014: lớp càng sâu càng đặc thù cho bài pretrain.
- Cả 3 mô hình đều yếu nhất ở Deep Caries và Periapical Lesion. Điểm test thấp hơn val khoảng 0,02–0,04, bình thường vì val đã dùng để chọn epoch.

## Chi tiết

### 1. DenseNet-121 (`models/densenet.py`)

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

### 2. Data bài phụ nhóm răng (`tooth4`)

`prepare_data.py --task tooth` (hàm `load_tooth_boxes`). Notebook: `notebooks/tv4/tv4_tooth4_prepare.ipynb`. Kết quả trên Drive chung: `HK7-ML-CK/DENTEX_crops/tooth4.zip` (155 MB) và `tooth4_preview/`.

- Nguồn: mọi khung răng của tập (b) (634 ảnh, 18.095 khung). Nhãn lấy từ số răng: răng 1–2 → Incisor, 3 → Canine, 4–5 → Premolar, 6–8 → Molar. Bỏ 6 khung nhỏ hơn 30 px. Cắt giống bài chính: nới khung 15%, đệm đen thành hình vuông, resize 224.
- Loại 145 ảnh của tập (b) trùng với ảnh mà bài chính dùng để chọn hoặc chấm mô hình:
  - 103 ảnh trùng val/test chính thức của DENTEX (nằm trong test của bài chính).
  - 42 ảnh trùng val của bài chính. Lượt fine-tune từ checkpoint nhóm răng chọn `best.pt` bằng val này, nên lúc pretrain mô hình không được thấy các ảnh đó.
- Loại thêm 11 ảnh giống hệt nhau ngay trong tập (b) (giữ một bản).
- Chia theo ảnh, seed 42: 70% train / 15% val / 15% test.

| Lớp | train | val | test | Tổng | Tỉ lệ |
|---|---|---|---|---|---|
| Incisor (răng cửa) | 2.626 | 568 | 571 | 3.765 | 27,6% |
| Canine (răng nanh) | 1.315 | 281 | 283 | 1.879 | 13,8% |
| Premolar (răng tiền hàm) | 2.464 | 542 | 546 | 3.552 | 26,1% |
| Molar (răng hàm) | 3.079 | 666 | 687 | 4.432 | 32,5% |
| **Tổng crop** | **9.484** | **2.057** | **2.087** | **13.628** | |
| Số ảnh | 334 | 72 | 72 | 478 | |

Xem preview bằng mắt: nhãn khớp hình (răng cửa, nanh hẹp, một chân; răng hàm to, nhiều chân). Giới hạn: nhiều khung đè nhau nên crop thường dính một phần răng bên cạnh; có răng bọc kim loại (vùng trắng sáng).

### 3. Lượt 1: Train từ đầu trên bài chính

Lệnh: `--model densenet121 --task cls5 --epochs 50 --batch-size 32 --lr 1e-3 --weight-decay 1e-4 --patience 10 --amp --seed 42`. Colab L4, 13,6 giây/epoch, khoảng 11,5 phút. Notebook: `notebooks/tv4/tv4_densenet_cls5_scratch.ipynb`. Kết quả: `outputs/cls5_densenet121_scratch/`.

- Overfit test 32 crop thật: loss 1,6712 → 0,00011, acc 100%.
- Chạy đủ 50 epoch. Best ở epoch 49: **val Macro-F1 0,6548**, val acc 0,6462. Epoch 50: train Macro-F1 0,830, val 0,645, chênh 0,18.
- Từ epoch 34 đến 49, val loss tăng (0,857 → 0,949) nhưng val Macro-F1 vẫn tăng (0,612 → 0,655):
  - Macro-F1 chỉ xét `argmax` (đoán đúng hay sai).
  - Cross-entropy xét xác suất gán cho lớp đúng, $-\log p_{\text{đúng}}$. Một crop đoán sai mà càng tự tin thì loss càng lớn, không có giới hạn trên.
  - Kiểm chứng: 39/718 crop có $p_{\text{đúng}} < 0{,}05$ chiếm 48% tổng val loss.
  - Kết luận: mô hình đoán đúng thêm vài crop nhưng ngày càng tự tin quá mức với các crop đoán sai (overfit về độ tự tin, calibration). Chọn `best.pt` theo val Macro-F1 là đúng.
- 20 epoch đầu val dao động mạnh (ví dụ epoch 18 → 19: 0,505 → 0,353), do LR `1e-3` còn cao.

Confusion matrix trên val (hàng = nhãn thật, cột = dự đoán):

| Thật \ Dự đoán | Caries | Deep Caries | Periapical | Impacted | Normal | F1 |
|---|---|---|---|---|---|---|
| Caries (335) | **201** | 31 | 5 | 6 | 92 | 0,659 |
| Deep Caries (80) | 22 | **46** | 1 | 3 | 8 | 0,541 |
| Periapical Lesion (24) | 2 | 3 | **16** | 0 | 3 | 0,627 |
| Impacted (90) | 0 | 1 | 0 | **82** | 7 | 0,877 |
| Normal (189) | 50 | 9 | 5 | 6 | **119** | 0,570 |

Impacted dễ nhất (răng mọc lệch khác hẳn về hình dạng). Nhầm nhiều nhất là Caries ↔ Normal, rồi Caries ↔ Deep Caries.

### 4. Lượt 2: Pretrain trên bài phụ nhóm răng

Lệnh giống lượt train từ đầu, chỉ đổi `--task tooth4 --data-dir /content/data/tooth4`. Giữ 1 kênh và cách chuẩn hóa 0,5 / 0,5 để lúc fine-tune sang bài chính mô hình nhận đúng loại input. Notebook: `notebooks/tv4/tv4_densenet_tooth4_scratch.ipynb`. Kết quả: `outputs/tooth4_densenet121_scratch/` (`best.pt` ở đây chính là checkpoint nhóm răng).

- `train.py` tự ra 4 lớp: `--task tooth4` chọn danh sách 4 tên lớp, đếm nhãn trong `split.csv` ra 4, nên `classifier` là `Linear(1024 → 4)` (6.951.684 tham số).
- 33 giây/epoch. Early stopping dừng ở epoch 42, khoảng 23 phút.
- Best ở epoch 32: **val Macro-F1 0,948**. Chấm một lần trên test của bài phụ (2.087 crop): **Macro-F1 0,937**, acc 0,946.
- Chỉ nhầm giữa hai nhóm đứng cạnh nhau trên cung hàm (cửa ↔ nanh ↔ tiền hàm ↔ hàm); răng cửa và răng hàm không bao giờ bị nhầm với nhau. Răng nanh khó nhất (F1 0,885): nằm giữa răng cửa và tiền hàm, lại ít mẫu nhất.

### 5. Lượt 3: Fine-tune từ checkpoint nhóm răng sang bài chính

Lệnh giống hệt lượt train từ đầu (kể cả LR `1e-3`), chỉ thêm `--init-from outputs/tooth4_densenet121_scratch/best.pt`. Như vậy lượt này khác train từ đầu đúng một thứ: trọng số ban đầu. Notebook: `notebooks/tv4/tv4_densenet_cls5_from_tooth4_lr1e-3.ipynb`. Kết quả: `outputs/cls5_densenet121_from_tooth4_lr1e-3/`.

- `--init-from` nạp 725/727 tensor: giữ toàn bộ backbone, bỏ `classifier` 4 lớp (khác shape với `classifier` 5 lớp mới).
- 14 giây/epoch. Early stopping dừng ở epoch 44, khoảng 10 phút.
- Best ở epoch 34: **val Macro-F1 0,6605**, val acc 0,6727. Train Macro-F1 lúc đó 0,938: overfit mạnh.
- Đã thử trước LR `1e-4` (val Macro-F1 0,637, mô hình học chưa đủ: train Macro-F1 chỉ 0,77). Chọn LR `1e-3` vì val cao hơn và giống lượt train từ đầu. Chi tiết lần thử: commit `17f2327`, notebook `notebooks/tv4/tv4_densenet_cls5_from_tooth4.ipynb`, kết quả `outputs/cls5_densenet121_from_tooth4/`.

### 6. Lượt 4: Fine-tune từ ImageNet sang bài chính

Lệnh giống lượt train từ đầu, chỉ khác `--pretrained --lr 1e-4`. `--pretrained` lặp ảnh xám thành 3 kênh, chuẩn hóa theo mean/std của ImageNet, nạp 725/727 tensor ImageNet (`classifier` mới). Notebook: `notebooks/tv4/tv4_densenet_cls5_imagenet.ipynb`. Kết quả: `outputs/cls5_densenet121_imagenet/`.

- Overfit test: loss 1,7340 → 0,00259, acc 100%.
- 14,9 giây/epoch. Early stopping dừng ở epoch 25, khoảng 6 phút.
- Best ở epoch 15: **val Macro-F1 0,7196**, val acc 0,7214. Hội tụ rất nhanh: val Macro-F1 vượt 0,6 ngay epoch 2.
- Overfit mạnh và sớm: train Macro-F1 lên 0,99. Val loss thấp nhất ở epoch 6 rồi tăng lên khoảng 1,2–1,3.
- Lượt này khác train từ đầu nhiều thứ cùng lúc: trọng số ban đầu, LR (`1e-4`), số kênh và cách chuẩn hóa. Khi viết báo cáo phải nói phần tăng điểm đến từ cả gói "fine-tune từ ImageNet", không chỉ từ trọng số.

Bản gốc của mọi notebook và kết quả nằm trên Drive cá nhân: `MyDrive/TV4_densenet/`.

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
