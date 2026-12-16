# TV4: DenseNet-121 + Transfer learning (T3 / ImageNet)

> Câu trả lời mục "Phải hiểu" phải **tự viết bằng lời của mình** (CHECKLIST, quy tắc 3).

## Việc của TV4

| Việc | Trạng thái |
|---|---|
| Nhánh `tv4`, commit đầu (`notes/TV4.md`) | Xong |
| Merge `tv1` vào `tv4` để dùng lại `prepare_data.py` | Xong |
| Đọc paper DenseNet, Transfer learning, CheXNet | Chưa làm |
| `models/densenet.py` (DenseNet-121, tên layer giống torchvision) | Chưa làm |
| Data T3 `tooth4/` (`prepare_data.py --task tooth`, PR cho TV1) | Chưa làm |
| Chạy thử T3 | Chưa làm |
| 4 lượt train: từ đầu / pretrain T3 / fine-tune từ T3 / fine-tune từ ImageNet | Chưa làm |
| Mục báo cáo Transfer learning + Nhận xét, kết luận + slide | Chưa làm |

Không cần vẽ khung tay (C3): răng Normal đã lấy từ khung tập (b) trùng ảnh với tập (c) (TV1 làm trong `cls5`).

## Cần báo nhóm

- TV4 đổi từ "ResNet-18 pretrained gọi thư viện" sang **DenseNet-121 tự viết**, so sánh 3 cách khởi tạo: train từ đầu, pretrain T3 (`tooth4`), pretrain ImageNet. Bản pretrain ImageNet vẫn giữ vai trò mô hình đối chiếu như PLAN.
- `tooth4` do TV4 làm. Loại 103 ảnh (b) trùng val/test chính thức của (c) theo `eda/overlap_pairs.csv` của TV1.

## Kết quả

Chưa có.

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
