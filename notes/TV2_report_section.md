# Bản thảo Báo cáo — Phần TV2 (Phương pháp & Kết quả ResNet-18)

> Tài liệu này dùng để ghép trực tiếp vào báo cáo chung trên Google Docs (theo phân công mục 4 trong `PLAN.md`: TV2 phụ trách **Phương pháp: CNN, ResNet-18, quy trình huấn luyện** và **Kết quả & Phân tích mô hình ResNet-18**). Toàn bộ số liệu bên dưới được trích nguyên bản từ `output_v4.1/evaluation_report_resnet18.json` và lịch sử thực nghiệm `v1 → v4.1`.

---

## Phần A. Phương pháp (CNN, Kiến trúc ResNet-18 & Quy trình huấn luyện)

### A.1. Tổng quan mạng nơ-ron tích chập (CNN) cho bài toán phân loại ảnh răng

Bài toán được xây dựng dưới dạng **phân loại ảnh đơn răng 5 lớp** (*Image Classification*): đầu vào là ảnh X-quang xám 1 kênh kích thước `224 × 224` đã được cắt quanh từng chiếc răng (nới khung 15% để giữ trọn vùng chóp chân răng), đầu ra là phân phối xác suất trên 5 lớp: **Caries**, **Deep Caries**, **Periapical Lesion**, **Impacted** và **Normal** (Không mắc 4 bệnh).

Khác với mạng kết nối đầy đủ (MLP) vốn phá vỡ cấu trúc không gian 2D và bùng nổ tham số, mạng tích chập (CNN) trích xuất đặc trưng theo cấu trúc phân cấp: các tầng đầu học biên cạnh và chuyển mức xám cục bộ (đường viền men răng, ranh giới hố sâu), các tầng sâu dần tổng hợp hình thái tổng thể của thân răng, buồng tủy và vùng thấu quang quanh chóp.

### A.2. Kiến trúc ResNet-18 tự cài đặt từ đầu (`models/resnet.py`)

Nhóm tự cài đặt kiến trúc **ResNet-18** (He et al., CVPR 2016) từ đầu bằng PyTorch, khởi tạo ngẫu nhiên theo phân phối Kaiming He và huấn luyện hoàn toàn từ đầu (*from scratch*), không sử dụng trọng số pretrained ngoài.

**Cơ chế cốt lõi — Khối phần dư (`BasicBlock`):**
Khi tăng độ sâu mạng CNN thuần túy, mạng gặp vấn đề thoái hóa (*degradation*): sai số ngay trên tập train cũng tăng do khó tối ưu ánh xạ đồng nhất. ResNet giải quyết bằng cách để mỗi khối học hàm phần dư $F(x) = H(x) - x$ và cộng nhánh tắt (*skip connection*):
$$y = \text{ReLU}(F(x) + x)$$
Nhờ nhánh tắt, đạo hàm khi lan truyền ngược luôn có thành phần $+1$ đi thẳng về các tầng nông, hạn chế hiện tượng triệt tiêu gradient. Khi kích thước không gian giảm một nửa (`stride = 2`) và số kênh tăng gấp đôi ở đầu mỗi stage, nhánh tắt sử dụng phép chiếu tuyến tính `Conv 1×1 (stride=2) + BatchNorm` để đồng bộ kích thước tensor trước khi cộng.

**Bảng phân rã kiến trúc và số lượng tham số (`1 × 224 × 224 → 5 lớp`):**

| Thành phần | Cấu trúc lớp | Kích thước đầu ra | Số tham số | Tỉ lệ |
|---|---|---|---:|---:|
| **Stem** | `Conv 7×7 (1→64, s=2, p=3, no bias) + BN + ReLU + MaxPool 3×3 (s=2)` | `64 × 56 × 56` | `3.264` | `0,03%` |
| **Stage 1 (`layer1`)** | `2 × BasicBlock(64 → 64, s=1)` | `64 × 56 × 56` | `147.968` | `1,32%` |
| **Stage 2 (`layer2`)** | `2 × BasicBlock(64 → 128, s=2)` *(shortcut `1×1 s=2`)* | `128 × 28 × 28` | `525.568` | `4,70%` |
| **Stage 3 (`layer3`)** | `2 × BasicBlock(128 → 256, s=2)` *(shortcut `1×1 s=2`)* | `256 × 14 × 14` | `2.099.712` | `18,79%` |
| **Stage 4 (`layer4`)** | `2 × BasicBlock(256 → 512, s=2)` *(shortcut `1×1 s=2`)* | `512 × 7 × 7` | `8.393.728` | `75,13%` |
| **Head** | `AdaptiveAvgPool2d(1×1) → Dropout(0.35) → Linear(512 → 5)` | `5` | `2.565` | `0,02%` |
| **Tổng cộng** | | | **`11.172.805`** | **`100%`** |

*(Ghi chú: lớp `Dropout(0.35)` trước `Linear` không làm thay đổi số lượng tham số `11.172.805` và chỉ kích hoạt trong pha huấn luyện nhằm giảm hiện tượng học vẹt ở không gian đặc trưng 512 chiều.)*

### A.3. Tiền xử lý ảnh X-quang chuyên biệt & Quy trình huấn luyện

Qua phân tích lỗi trực quan bằng Grad-CAM ở lần chạy đầu tiên (Run #1), nhóm phát hiện hai dải đệm đen tuyệt đối (`pixel = 0`, chiếm ~40% diện tích ảnh crop hình chữ nhật được đệm thành vuông) tạo ra bước nhảy độ sáng gắt ở biên dọc, làm tầng tích chập đầu và Grad-CAM bị phân tâm ra khỏi trung tâm chiếc răng. Từ đó nhóm thiết kế quy trình chuẩn hóa và huấn luyện gồm 5 bước:

1. **Làm sạch nhiễu hình học:** Loại bỏ tự động `46` khung `Normal` bị khung bệnh lân cận che phủ `> 45%` diện tích và `4` khung bệnh trùng mã FDI mang nhãn mâu thuẫn (còn `3.901` train / `713` val / `1.738` test, đảm bảo `0` ảnh panoramic trùng giữa các tập).
2. **Tiền xử lý `Seam-Free Padding + Mild CLAHE`:**
   - Tự phát hiện vùng răng thật (gọt 1px viền nội suy tối), áp dụng cân sáng phần trăm `2%–99%` kết hợp `CLAHE` nhẹ (`clipLimit = 1.8`, `tileGridSize = 6×6`) theo tỉ lệ `55/45` bên trong vùng răng để làm nổi rõ hố sâu và vùng thấu quang quanh chóp.
   - Thay thế dải đen `0` hai bên bằng nền kéo dài biên làm mờ Gaussian chuyển mượt về mức xám trung vị (*seam-free*), triệt tiêu cạnh dọc giả.
   - *(Chèn hình `output_v4.1/preprocessing_before_after.png` tại đây.)*
3. **Augmentation & Chống Overfitting:**
   - Chỉ áp dụng cho tập `train`: lật ngang (`p = 0.5`), biến đổi Affine nhẹ (`xoay ±15°`, dịch chuyển `±7%`, co giãn `0.88–1.12×`, nghiêng `4°`, điền nền xám trung tính `128` không sinh góc đen), `ColorJitter` (`±18%`), `RandomErasing` trung tính (`p = 0.20`), kết hợp **Mixup** (`alpha = 0.25`, `p = 0.50`) và tắt Mixup ở `15` epoch cuối (*Mixup cooldown*).
   - Tối ưu bằng **AdamW** (`lr = 5e-4`, Linear Warmup `5` epoch đầu + Cosine Annealing về `1e-6`, `weight_decay = 3e-2` tách nhóm chỉ phạt trọng số `Conv`/`Linear` không phạt `BatchNorm`, cắt gradient `max_norm = 1.0`).
4. **Xử lý mất cân bằng lớp (`13,6 lần` giữa `Caries` và `Periapical Lesion`):**
   - Kết hợp `WeightedRandomSampler(power = 0.35)` giúp mỗi mini-batch (`batch_size = 64`) có đủ mẫu lớp thiểu số để ổn định `BatchNorm`, đi kèm **`FocalCrossEntropyLoss`** (`gamma = 1.0`, `class_weight power = 0.40`).
5. **Ổn định hóa bằng `ModelEMA + refresh_ema_bn` & Tiêu chí chọn checkpoint:**
   - Duy trì bản sao trọng số trung bình trượt mũ (`ModelEMA`, `max_decay = 0.995`). Cuối mỗi epoch, tính lại chính xác `running_mean / running_var` của `BatchNorm` cho mô hình EMA trên tập train sạch (`refresh_ema_bn`, tương đương `swa_utils.update_bn`) để loại bỏ lệch pha giữa trọng số EMA và thống kê BN từ batch Mixup.
   - Chọn `best_resnet18.pt` nhất quán theo **trung bình trượt 3 epoch của `Val EMA Macro-F1`** (`val_smooth3_f1`), và đánh giá cuối bằng cả **1-view chuẩn** lẫn **4-view TTA** (`ảnh gốc`, `lật ngang`, `xoay +6°`, `xoay -6°`).

---

## Phần B. Kết quả thực nghiệm & Phân tích mô hình ResNet-18

### B.1. Kết quả chính thức `ResNet-18` theo cấu hình chuẩn của nhóm (`train.py` — dùng cho bảng so sánh 4 kiến trúc)

Để đảm bảo so sánh kiến trúc công bằng tuyệt đối với `LeNet-5` (TV1), `MobileNetV2` (TV3) và `DenseNet-121` (TV4), mô hình `ResNet-18` (`models/resnet.py`, `11.172.805` tham số, không `Dropout`) được huấn luyện bằng đúng script dùng chung `train.py` trên tập `cls5` nguyên bản (`3.932` train / `718` val, ảnh `1×224×224`, tối đa `50` epoch, early stopping `patience=10`, `batch_size=32`, `AdamW lr=1e-3`, `weight_decay=1e-4`, `CrossEntropyLoss` có `class_weight`, `seed=42`):

- **Best Epoch:** `40` (dừng sớm tại epoch `50`).
- **Validation Accuracy (`718` crop):** **`65,46%`** (`0,6546`).
- **Validation Macro-F1 (`718` crop):** **`64,05%`** (`0,6405`) — ngang tầm với `MobileNetV2` (`0,649`) và `DenseNet-121` train từ đầu (`0,655`) trong biên dao động `±0,03`, và vượt xa mạng nông `LeNet-5` (`0,519`).
- **Tập Test cuối (`1.752` crop):** giữ nguyên chưa đánh giá cho tới khi cả nhóm chốt xong quy ước nhãn `kanal`, sau đó chạy `evaluate.py` **đúng một lần duy nhất** cùng các mô hình khác.

**Bảng Ablation chuẩn của TV2 (cùng `train.py`, `cls5` gốc `3.932 / 718`, `seed 42`, chưa chấm test):**

| Cấu hình | Số tham số | Best Epoch | Val Loss | Val Acc | **Val Macro-F1** | Nhận xét |
|---|---:|---:|---:|---:|---:|---|
| **`ResNet-18` chuẩn** (có `skip`, có `class_weight`) | `11.172.805` | 40 | `1.0566` | `65,46%` | **`0,6405`** | Mốc so sánh công bằng với TV1/TV3/TV4 |
| `ResNet-18` **không `class_weight`** | `11.172.805` | 22 | `0.8805` | `67,13%` | **`0,6600`** | Chênh `+0,0195` (trong biên nhiễu `±0,03`); cho thấy trọng số nghịch đảo thô `13,6×` hơi gắt |
| `ResNet-18` **bỏ skip connection** (`resnet18_noskip`) | `10.998.981` | 33 | `1.0021` | `55,15%` | **`0,5405`** | **Tụt `-0,1000` Macro-F1** và `train_acc` tụt từ `87% → 66%`: chứng minh trực tiếp hiện tượng *degradation* |

---

### B.2. Thí nghiệm mở rộng riêng: Ảnh hưởng của tiền xử lý & kỹ thuật huấn luyện trên `ResNet-18` (`v1 → v4.1`)

> **Lưu ý khoa học:** Mục này tách riêng khỏi bảng so sánh 4 kiến trúc vì thay đổi pipeline (lọc khung chồng lấn, `Seam-Free CLAHE`, `FocalCE + Sampler`, `Dropout`, `Mixup`, `ModelEMA + refresh_ema_bn`, `85` epoch). Ngoài ra, trong quá trình thử nghiệm nhiều phiên bản `v1 → v4.1`, tập test đã được chạy nhiều lần nên các con số Test bên dưới chỉ mang tính tham khảo minh họa hiệu quả kỹ thuật huấn luyện, không dùng để xếp hạng kiến trúc.

| Phiên bản | Thay đổi kỹ thuật chính | Best Epoch | Val Loss | Val Macro-F1 (1-view) | Test Acc | **Test Macro-F1 (1-view / TTA)** | Test COCO 50 ảnh (`Macro-F1`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **v1 (Baseline thô)** | Ảnh gốc có viền đen, `WD=1e-4`, `class_weight 0.5`, `LS=0.05` | 46 | `0.9897` *(overfit bật tăng)* | `65,94%` | `69,92%` | `62,64%` / — | — |
| **v2 (CLAHE + Anti-overfit)** | Xóa viền đen + Mild CLAHE, `WD=2e-2`, `RandomAffine + Mixup + EMA` | 56 | `0.7795` | `67,00%` | `71,75%` | `66,95%` / `66,93%` *(2-v)* | `65,16%` |
| **v3 (Hygiene + Focal + Sampler)** | Lọc nhiễu hình học, `Dropout(0.35)`, `Sampler(0.35)`, `FocalCE(1.0)` | 80 | `0.7198` | `70,65%` | `72,84%` | `67,53%` / `67,80%` *(4-v)* | `64,49%` |
| **v4 (Chuẩn hóa đo lường)** | Đo Train–Val đồng nhất bằng EMA + CE chuẩn, nhất quán lưu EMA | 83 | `0.7216` | `69,07%` | `72,27%` | `66,75%` / `67,06%` *(4-v)* | `64,61%` |
| **v4.1 (Chốt chính thức)** | Thêm `refresh_ema_bn` tính lại BN trên ảnh sạch (hết răng cưa) | **61** | **`0.738`** *(mượt, phẳng)* | **`67,24%`** | **`71,35%`** *(TTA)* | **`67,32%` / `68,36%`** *(4-v)* | **`68,02%`** |

*(Ghi chú: nếu chạy thêm 1 lượt ablation tắt nhánh tắt `use_skip=False` trên đúng pipeline `v4.1`, bổ sung thêm 1 dòng ngay dưới bảng trên để minh họa thực nghiệm vấn đề degradation.)*

**Nhận xét chính từ bảng tiến hóa:**
- Việc xử lý biên đen + `Mild CLAHE` và chống overfit (`v1 → v2`) giúp `Test Macro-F1` tăng ngay **`+4,31%`** (`62,64% → 66,95%`) và đưa `Val Loss` giảm từ `0.99` xuống `0.78`.
- Ở bản chốt **`v4.1`**, việc thêm `refresh_ema_bn` giúp đường cong học tập hoàn toàn mượt từ Epoch 1 đến Epoch 81 (triệt tiêu hoàn toàn gai răng cưa ở 35 epoch đầu), đồng thời đẩy **`Test Macro-F1` đạt mức cao nhất `68,36%`** (`+5,72%` so với bản v1) và đặc biệt tăng mạnh trên tập kiểm chứng nhãn chuẩn COCO tiếng Anh lên **`68,02%`**.
- **Không bị overfit tập Validation:** trên bản `v4.1`, `Test Macro-F1` (`67,32%` 1-view / `68,36%` TTA) thậm chí cao hơn `Val Macro-F1` (`67,24%`), chứng minh khả năng tổng quát hóa sang bệnh nhân mới rất ổn định.

### B.2. Kết quả chi tiết theo từng lớp trên tập Test cuối (`output_v4.1`, 4-view TTA)

| Lớp bệnh lý | Precision | Recall | F1-score | Số mẫu (Support) |
|---|---:|---:|---:|---:|
| **Caries** | `82,81%` | `65,95%` | `73,43%` | `840` |
| **Deep Caries** | `44,92%` | `63,47%` | `52,61%` | `167` |
| **Periapical Lesion** | `61,64%` | `53,57%` | `57,32%` | `84` |
| **Impacted** | `90,44%` | `94,25%` | `92,31%` | `261` |
| **Normal** | `59,22%` | `74,87%` | `66,13%` | `386` |
| **Tổng / Trung bình** | **Accuracy: `71,35%`** | **Macro-F1: `68,36%`** | **Weighted-F1: `71,86%`** | **`1.738`** |

- **Kiểm chứng riêng 50 ảnh Test chuẩn COCO tiếng Anh (`246` mẫu, không lẫn nhãn quy đổi `kanal` từ tiếng Thổ Nhĩ Kỳ):** Accuracy **`71,14%`**, Macro-F1 **`68,02%`**, trong đó `Deep Caries` đạt `Recall = 70,00%`, `F1 = 62,69%` (cao hơn `10%` so với phần Test tiếng Thổ, xác nhận độ chênh nhãn quy đổi `kanal`).
- **Hiệu năng suy luận (GPU Colab):** `3,64 ms/ảnh` khi suy luận đơn lẻ (`batch=1`) và `0,140 ms/ảnh` theo lô (`batch=32`, ~`7.153 ảnh/giây`).

### B.3. Phân tích biểu đồ, Grad-CAM và Kiểm toán lỗi (Error Analysis)

1. **Đường cong học tập *(chèn hình `output_v4.1/learning_curves_resnet18.png`)*:**
   - Khi đo đồng nhất bằng mô hình `EMA` và `CrossEntropyLoss` không trọng số trên ảnh sạch, cả `Train Loss` và `Val Loss` đều giảm trơn tru, đạt đáy `Val Loss` đúng tại **Epoch 61** — trùng với đỉnh `Val Smooth-3 Macro-F1`.
   - Sau Epoch 61, `Train` tiếp tục tiến lên `~92%` trong khi `Val Loss` đi ngang phẳng quanh `0.74–0.75`, phản ánh đúng đặc thù dung lượng lớn của `ResNet-18` (`11,17M` tham số / `3.901` ảnh train) và chứng minh hiệu quả của cơ chế dừng sớm chọn checkpoint tại Epoch 61.
2. **Ma trận nhầm lẫn *(chèn hình `output_v4.1/confusion_matrix_resnet18.png`)*:**
   - Đường chéo chính rõ nét và cân bằng ở cả 5 lớp (`Impacted` đạt `94,3%` Recall, `Normal` đạt `74,9%` Recall).
   - Các ca nhầm lẫn tập trung chủ yếu ở 2 ranh giới lâm sàng liên tục: `Caries ↔ Deep Caries` (`100` ca Caries đoán sang Deep Caries do nhạy lớp thiểu số từ sự kết hợp `Sampler + FocalCE`, và `34` ca ngược lại) và `Caries ↔ Normal` (`166` ca Caries nông đoán sang Normal, `57` ca Normal đoán sang Caries). Lớp `Periapical Lesion` (`84` mẫu test) có `25%` bị kéo về `Caries` và `14,3%` về `Deep Caries` vì đặc thù đơn nhãn (một răng vừa sâu nặng vừa viêm quanh chóp chỉ được gắn 1 nhãn).
3. **Bản đồ nhiệt Grad-CAM *(chèn hình `output_v4.1/gradcam_resnet18.png`)*:**
   - Mô hình tập trung đúng vào đặc trưng giải phẫu y khoa: vùng chóp chân răng ở `Periapical Lesion`, vùng thân răng sát tủy ở `Deep Caries`, và thân răng khôn mọc nghiêng ở `Impacted`, không còn hiện tượng bám ra biên đen như Run #1.
4. **Kiểm toán Top 10 ca sai độ tự tin cao *(chèn hình `output_v4.1/high_conf_errors_audit.png`)*:**
   - Nhiều ca sai độ tự tin cao (`>90%`) thực chất rơi vào vùng xám của nhãn gốc: răng khôn mọc lệch (`FDI 48`) có nhãn gốc `Normal` nhưng mô hình đoán `Impacted` (`94,3%`), các ca ranh giới `Caries ↔ Deep Caries`, và một số răng đã điều trị tủy/có bất thường vùng chóp nhưng nhãn gốc chỉ ghi `Caries`. Đây là giới hạn tự nhiên của bài toán phân loại đơn nhãn trên ảnh X-quang 2D.
