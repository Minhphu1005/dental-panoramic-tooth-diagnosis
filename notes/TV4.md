# TV4: DenseNet-121 + Transfer learning (T3 / ImageNet)

> Câu trả lời mục "Phải hiểu" phải **tự viết bằng lời của mình** (CHECKLIST, quy tắc 3).

## Việc của TV4

| Việc | Trạng thái |
|---|---|
| Nhánh `tv4`, commit đầu (`notes/TV4.md`) | Xong |
| Merge `tv1` vào `tv4` để dùng lại `prepare_data.py` | Xong |
| Đọc paper DenseNet, Transfer learning, CheXNet | Xong |
| `models/densenet.py` (DenseNet-121, tên layer giống torchvision) | Xong |
| Data T3 `tooth4/` (`prepare_data.py --task tooth`, PR cho TV1) | Chưa làm |
| Chạy thử T3 | Chưa làm |
| 4 lượt train: từ đầu / pretrain T3 / fine-tune từ T3 / fine-tune từ ImageNet | A (từ đầu) xong: val Macro-F1 0,6548. Còn B, C, D |
| Mục báo cáo Transfer learning + Nhận xét, kết luận + slide | Chưa làm |

Không cần vẽ khung tay (C3): răng Normal đã lấy từ khung tập (b) trùng ảnh với tập (c) (TV1 làm trong `cls5`).

## Cần báo nhóm

- TV4 đổi từ "ResNet-18 pretrained gọi thư viện" sang **DenseNet-121 tự viết**, so sánh 3 cách khởi tạo: train từ đầu, pretrain T3 (`tooth4`), pretrain ImageNet. Bản pretrain ImageNet vẫn giữ vai trò mô hình đối chiếu như PLAN.
- `tooth4` do TV4 làm. Loại 103 ảnh (b) trùng val/test chính thức của (c) theo `eda/overlap_pairs.csv` của TV1.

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
  - Dự đoán (ghi trước khi train, tuần 2 đối chiếu):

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
