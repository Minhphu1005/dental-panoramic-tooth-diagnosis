# Bản thảo Báo cáo — Phần TV2 (Phương pháp & Kết quả ResNet-18)

> Tài liệu này dùng để ghép vào báo cáo chung trên Google Docs (theo phân công mục 4 trong `PLAN.md`: TV2 phụ trách **Phương pháp: CNN, ResNet-18, cách train** và **Kết quả & Ablation ResNet-18**). Toàn bộ số liệu chính thức bên dưới đều chạy bằng **`train.py` chuẩn của nhóm** trên bộ **`cls5` nguyên bản** (`3.932` train / `718` val / `1.752` test), chưa đánh giá tập test.

---

## Phần A. Phương pháp (CNN, Kiến trúc ResNet-18 & Quy trình huấn luyện chuẩn)

### A.1. Tổng quan mạng nơ-ron tích chập (CNN) cho bài toán phân loại ảnh răng

Bài toán được xây dựng dưới dạng **phân loại ảnh đơn răng 5 lớp** (*Image Classification*): đầu vào là ảnh X-quang xám 1 kênh kích thước `224 × 224` đã được cắt quanh từng chiếc răng (nới khung 15% để giữ trọn vùng chóp chân răng và đệm vuông giữ nguyên tỉ lệ hình học), đầu ra là phân phối xác suất trên 5 lớp: **Caries**, **Deep Caries**, **Periapical Lesion**, **Impacted** và **Normal** (Không mắc 4 bệnh).

Nhờ cơ chế kết nối cục bộ và chia sẻ trọng số, mạng CNN giảm mạnh số tham số so với mạng kết nối đầy đủ (MLP) và trích xuất đặc trưng theo cấu trúc phân cấp: các tầng nông học biên cạnh men răng và ranh giới hố sâu, các tầng sâu tổng hợp hình thái thân răng, buồng tủy và vùng thấu quang quanh chóp.

### A.2. Kiến trúc ResNet-18 tự cài đặt từ đầu (`models/resnet.py`)

Nhóm tự cài đặt kiến trúc **ResNet-18** (He et al., CVPR 2016) từ đầu bằng PyTorch, khởi tạo ngẫu nhiên theo phân phối Kaiming He và huấn luyện hoàn toàn từ đầu (*from scratch*), không sử dụng trọng số pretrained.

**Cơ chế cốt lõi — Khối phần dư (`BasicBlock`):**
Khi tăng độ sâu mạng CNN thuần túy, mạng gặp hiện tượng thoái hóa (*degradation*): sai số ngay trên tập huấn luyện cũng tăng do khó tối ưu ánh xạ đồng nhất. ResNet giải quyết bằng cách để mỗi khối học hàm phần dư $F(x) = H(x) - x$ và cộng nhánh tắt (*skip connection*):
$$y = \text{ReLU}(F(x) + x)$$
Nhờ nhánh tắt, đạo hàm khi lan truyền ngược luôn có số hạng $+1$ đi thẳng về các tầng đầu, hạn chế triệt tiêu gradient. Khi kích thước không gian giảm một nửa (`stride = 2`) và số kênh tăng gấp đôi ở đầu Stage 2, 3, 4, nhánh tắt dùng phép chiếu tuyến tính `Conv 1×1 (stride=2) + BatchNorm` để đồng bộ kích thước tensor trước khi cộng.

**Bảng phân rã kiến trúc và số lượng tham số (`1 × 224 × 224 → 5 lớp`):**

| Thành phần | Cấu trúc lớp | Kích thước đầu ra | Số tham số | Tỉ lệ |
|---|---|---|---:|---:|
| **Stem** | `Conv 7×7 (1→64, s=2, p=3, no bias) + BN + ReLU + MaxPool 3×3 (s=2)` | `64 × 56 × 56` | `3.264` | `0,03%` |
| **Stage 1 (`layer1`)** | `2 × BasicBlock(64 → 64, s=1)` | `64 × 56 × 56` | `147.968` | `1,32%` |
| **Stage 2 (`layer2`)** | `2 × BasicBlock(64 → 128, s=2)` *(shortcut `1×1 s=2`)* | `128 × 28 × 28` | `525.568` | `4,70%` |
| **Stage 3 (`layer3`)** | `2 × BasicBlock(128 → 256, s=2)` *(shortcut `1×1 s=2`)* | `256 × 14 × 14` | `2.099.712` | `18,79%` |
| **Stage 4 (`layer4`)** | `2 × BasicBlock(256 → 512, s=2)` *(shortcut `1×1 s=2`)* | `512 × 7 × 7` | `8.393.728` | `75,13%` |
| **Head** | `AdaptiveAvgPool2d(1×1) → Linear(512 → 5)` | `5` | `2.565` | `0,02%` |
| **Tổng cộng** | | | **`11.172.805`** | **`100%`** |

### A.3. Quy trình huấn luyện chuẩn dùng chung cho cả nhóm (`train.py`)

Để so sánh công bằng giữa các kiến trúc (`LeNet-5`, `ResNet-18`, `MobileNetV2`, `DenseNet-121`), cả 4 thành viên sử dụng chung một kịch bản huấn luyện `train.py` trên cùng bộ `cls5` (`3.932` train / `718` val / `1.752` test, chia theo ảnh panoramic và kiểm tra tự động `0` rò rỉ dữ liệu):

- **Chuẩn hóa đầu vào:** Ảnh xám `1 × 224 × 224`, chuẩn hóa `mean = 0.5, std = 0.5` (riêng mô hình pretrained ImageNet lặp thành 3 kênh và chuẩn hóa theo mean/std ImageNet).
- **Augmentation (chỉ áp dụng cho tập `train`):** Lật ngang ngẫu nhiên (`p = 0.5`), xoay ngẫu nhiên trong khoảng `±10°`, thay đổi sáng/tương phản `ColorJitter(brightness=0.15, contrast=0.15)`. Tập `val` và `test` giữ nguyên ảnh gốc.
- **Hàm mất mát:** `CrossEntropyLoss` kèm **trọng số lớp nghịch đảo tần suất** $w_c = N / (K \cdot n_c)$ tính trên tập train và chuẩn hóa trung bình về `1.0` (`[0.209, 0.838, 2.838, 0.740, 0.376]`) nhằm xử lý độ lệch lớp `13,6 lần` giữa `Caries` (`1.819`) và `Periapical Lesion` (`134`).
- **Tối ưu hóa & Lịch tốc độ học:** `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), `batch_size = 32`, `CosineAnnealingLR` (`eta_min = 1e-6`), tối đa `50` epoch, cố định `seed = 42`, bật Mixed Precision (`--amp`) trên GPU.
- **Chọn mô hình & Early Stopping:** Đánh giá sau mỗi epoch bằng **Macro-F1 trên tập `val`** (không dùng Accuracy để tránh thiên vị lớp đa số); lưu `best.pt` khi `Val Macro-F1` cải thiện, dừng sớm sau `10` epoch không cải thiện (`patience = 10`), lưu `last.pt` mỗi epoch hỗ trợ `--resume`.

---

## Phần B. Kết quả thực nghiệm & Ablation của `ResNet-18` (trên tập `Val` `718` crop)

### B.1. Kết quả chính thức & 2 thí nghiệm Ablation của TV2

Tất cả các lượt chạy dưới đây dùng đúng `train.py`, cùng tập `cls5` nguyên bản (`3.932` train / `718` val), cùng `seed = 42`, **chưa đánh giá trên tập `test`**:

| Cấu hình | Số tham số | Best Epoch | Val Acc | **Val Macro-F1** | So với chuẩn |
|---|---:|---:|---:|---:|---|
| **`ResNet-18` chuẩn** (có `skip`, có `class_weight`) | `11.172.805` | 40 | `65,46%` | **`0,6405`** | Mốc gốc |
| **Ablation 1:** Không `class_weight` (`--no-class-weight`) | `11.172.805` | 22 | `67,13%` | **`0,6600`** | `+0,0195` *(trong biên nhiễu `±0,03`, chưa kết luận được)* |
| **Ablation 2:** Bỏ skip connection (`resnet18_noskip`) | `10.998.981` | 33 | `55,15%` | **`0,5405`** | **`-0,1000` (lớn hơn nhiễu nhiều lần)** |

*(Không báo cáo cột `Val Loss` vì bản có và không có `class_weight` dùng hai công thức loss khác nhau nên không so sánh được; chỉ so Accuracy và Macro-F1.)*

### B.2. Phân tích kết quả

1. **So sánh ngang với các kiến trúc khác trong nhóm trên `Val` (`718` crop):**
   - `ResNet-18` chuẩn (`0,6405`) vượt xa mạng nông `LeNet-5` (`0,519`) và đạt mức tương đương với `MobileNetV2` (`0,649`) và `DenseNet-121` train từ đầu (`0,655`) — độ chênh `< 0,015` nằm hoàn toàn trong biên dao động `±0,03` của tập validation.
   - Trên từng lớp của `ResNet-18` chuẩn (`Val`), lớp có đặc trưng hình thái rõ như `Impacted` đạt Recall `93,3%` (`84/90`), lớp hiếm `Periapical Lesion` đạt Recall `75,0%` (`18/24`), trong khi các ca nhầm lẫn chủ yếu rơi vào ranh giới mờ `Caries ↔ Normal` và `Caries ↔ Deep Caries` (`Deep Caries` Recall `52,5%`, `Normal` Recall `52,9%`).
2. **Ý nghĩa Ablation 2 — Bỏ skip connection (`resnet18_noskip`):**
   - Tắt nhánh tắt làm `Val Macro-F1` tụt thẳng **`-0,1000`** (`0,6405 → 0,5405`, vượt xa biên nhiễu `±0,03`) và mô hình cũng học chậm hơn ngay trên tập train: cùng ở epoch 33, `train_acc` là `76,6%` (có skip) so với `59,6%` (không skip). Kết quả phù hợp với hiện tượng **degradation** của mạng 18 tầng khi không có kết nối phần dư (một lần chạy, một seed).
3. **Ý nghĩa Ablation 1 — Bỏ `class_weight` (`--no-class-weight`):**
   - Khi tắt trọng số lớp, `Val Macro-F1` đạt `0,6600` (nhỉnh hơn `+0,0195`) nhưng chênh lệch này nằm trong biên dao động `±0,03` của một seed trên 718 mẫu val, nên **chưa đủ cơ sở kết luận** trọng số lớp có lợi hay có hại. Trọng số nghịch đảo thô `13,6×` (`2,838` vs `0,209`) là một giả thuyết giải thích khả dĩ nhưng chưa được kiểm chứng; hướng kiểm tra tiếp theo là chạy nhiều seed hoặc thử trọng số làm mượt (ví dụ căn bậc hai).
4. **Đánh giá cuối trên tập `Test` (`1.752` crop):**
   - Checkpoint `best.pt` của `ResNet-18` chuẩn (`output_resnet18_standard`) được giữ nguyên chưa chấm trên tập `test`, chờ nhóm thống nhất quy ước nhãn `kanal` rồi chạy `evaluate.py` **đúng 1 lần duy nhất** cùng các mô hình khác để lập bảng kết quả cuối cùng.

---

### Phụ lục tham khảo *(tách riêng, không đưa vào bảng so sánh 4 kiến trúc)*

Ngoài cấu hình chuẩn `train.py`, TV2 có thực hiện thêm một thử nghiệm mở rộng độc lập (`resnet18_standalone_colab.ipynb`) kết hợp tiền xử lý xóa viền đen + CLAHE nhẹ, `FocalCrossEntropyLoss`, `WeightedRandomSampler`, `Dropout(0.35)`, `Mixup` và `ModelEMA` cập nhật lại `BatchNorm` trên ảnh sạch, giúp đường cong học tập mượt hơn và nâng `Val Macro-F1` lên `~0,672`. Do thay đổi pipeline và đã đánh giá tập test qua nhiều vòng thử nghiệm, kết quả phụ lục này chỉ dùng để minh họa tác động của kỹ thuật huấn luyện, không dùng để so sánh kiến trúc với các mô hình khác.
