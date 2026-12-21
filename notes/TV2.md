# TV2: Repo, `train.py`, ResNet-18 (train từ đầu)

> Ghi chú công việc, kết quả thực nghiệm chính thức (theo đúng `train.py` và `cls5` nguyên bản của nhóm) và câu trả lời các mục **"Phải hiểu"** trong `CHECKLIST.md` để ôn vấn đáp.

## 1. Trạng thái công việc của TV2

| Việc | Trạng thái |
|---|---|
| Dựng khung repo dùng chung (`.gitignore`, `README.md`, `requirements.txt`, `models/__init__.py`, `colab_run.ipynb`) | Xong (`main`) |
| `train.py` dùng chung (đọc `split.csv`, kiểm tra chống rò rỉ, class weight, augmentation, AdamW, Cosine LR, early stopping theo Macro-F1, `--resume`, `--init-from`, `--overfit-test`) | Xong (`main`, cả 4 thành viên đang dùng chung) |
| `models/resnet.py` (`BasicBlock`, `ResNet18`, ảnh 1 kênh, 5 lớp, `use_skip`, đúng `11.172.805` tham số) | Xong (`tv2` → `main`) |
| Train `ResNet-18` chuẩn nhóm bằng `train.py` (`cls5` gốc, seed 42, 50 ep) | Xong (`Val Macro-F1 = 0,6405`, `Val Acc = 0,6546` @ ep 40; **chưa chấm test**) |
| Ablation 1: không `class_weight` (`--no-class-weight`) | Xong (`Val Macro-F1 = 0,6600`, `Val Acc = 0,6713` @ ep 22; **chưa chấm test**) |
| Ablation 2: bỏ skip connection (`resnet18_noskip`) | Xong (`Val Macro-F1 = 0,5405`, `Val Acc = 0,5515` @ ep 33; **tụt `-0,1000`**) |
| Test cuối trên `1.752` crop (chạy **đúng 1 lần** bằng `evaluate.py` của TV3) | Chờ nhóm chốt nhãn `kanal` rồi chạy cùng TV1 & TV3 |
| Bản thảo chương Báo cáo (Phương pháp + Kết quả & Ablation ResNet-18) | Xong (`notes/TV2_report_section.md`) |

---

## 2. Kết quả chính thức trên tập `Val` (`718` crop, chưa đụng tập `Test`)

**Cấu hình chuẩn đồng bộ 100% với TV1, TV3, TV4:**
- Script: `train.py` trên `main` (`python train.py --model resnet18 --task cls5 --epochs 50 --batch-size 32 --lr 1e-3 --weight-decay 1e-4 --patience 10 --amp --seed 42`).
- Dữ liệu: `cls5.zip` nguyên bản của TV1 (`3.932` train / `718` val / `1.752` test; ảnh xám `1×224×224`; chia theo ảnh panoramic gốc, `0` ảnh trùng giữa các tập).
- Tiền xử lý & Augmentation: chuẩn hóa `mean=0.5, std=0.5`; tập train áp lật ngang (`p=0.5`), xoay `±10°`, `ColorJitter(0.15, 0.15)`; val giữ nguyên không augment.

### Bảng kết quả `ResNet-18` và 2 Ablation của TV2

| Cấu hình | Số tham số | Best Epoch | Val Acc | **Val Macro-F1** | Chênh so với chuẩn |
|---|---:|---:|---:|---:|---|
| **`ResNet-18` chuẩn** (`skip=True`, có `class_weight`) | `11.172.805` | 40 | `65,46%` | **`0,6405`** | Mốc gốc |
| **Ablation 1:** không `class_weight` (`--no-class-weight`) | `11.172.805` | 22 | `67,13%` | **`0,6600`** | `+0,0195` *(trong biên nhiễu `±0,03`, chưa kết luận được)* |
| **Ablation 2:** bỏ skip connection (`resnet18_noskip`) | `10.998.981` | 33 | `55,15%` | **`0,5405`** | **`-0,1000` (lớn hơn nhiễu nhiều lần)** |

> Không đưa cột `Val Loss` vào bảng: trong `train.py`, `val_loss` được tính bằng cùng hàm loss với lúc train, nên bản có `class_weight` và bản `--no-class-weight` dùng **hai công thức loss khác nhau**, số không so sánh được. Chỉ so Accuracy và Macro-F1.

**Chi tiết từng lớp trên `Val` (`718` crop) của `ResNet-18` chuẩn (`best_val_confusion_matrix`):**
- `Caries` (`335` mẫu): đoán đúng `226` (`Recall 67,5%`)
- `Deep Caries` (`80` mẫu): đoán đúng `42` (`Recall 52,5%`)
- `Periapical Lesion` (`24` mẫu): đoán đúng `18` (`Recall 75,0%`)
- `Impacted` (`90` mẫu): đoán đúng `84` (`Recall 93,3%`)
- `Normal` (`189` mẫu): đoán đúng `100` (`Recall 52,9%`)

**Đối chiếu công bằng trên `Val` với các thành viên còn lại (cùng `train.py` & `cls5`):**
- `LeNet-5` (TV1): `0,519` | **`ResNet-18` (TV2): `0,641`** | `MobileNetV2` (TV3): `0,649` | `DenseNet-121` từ đầu (TV4): `0,655` | `DenseNet-121` pretrained ImageNet (TV4): `0,720`.
- *Nhận xét:* 3 kiến trúc CNN hiện đại train từ đầu (`ResNet-18`, `MobileNetV2`, `DenseNet-121`) đạt điểm sát nhau trong biên dao động `±0,03` và vượt xa mạng nông `LeNet-5`.

*(Ghi chú phụ lục: TV2 trước đó có chạy riêng một notebook thử nghiệm mở rộng `resnet18_standalone_colab.ipynb` thêm CLAHE, Focal Loss, Mixup, EMA; do thay đổi pipeline và đã chấm test nhiều lần nên tách hoàn toàn ra khỏi bảng so sánh chính và không dùng số liệu đó để xếp hạng mô hình.)*

---

## 3. Trả lời mục "Phải hiểu" (Ôn vấn đáp theo `CHECKLIST.md`)

### C1. Git & Quy trình làm việc nhóm
- **Branch là gì? Vì sao mỗi người một nhánh rồi gộp qua Pull Request?**
  - Branch là nhánh phát triển độc lập tách từ `main` để mỗi người code phần mình không làm hỏng code chung. Gộp qua Pull Request giúp chủ file review thay đổi và tránh xung đột trước khi hợp nhất vào `main`.
- **Vì sao không commit data và checkpoint lên GitHub?**
  - Git tối ưu cho mã nguồn văn bản nhỏ, không dùng để lưu file nhị phân nặng (`*.pt`, `*.zip`, hàng nghìn ảnh PNG) vì làm phình lịch sử repo, clone chậm và vượt giới hạn dung lượng GitHub.

### C2. Nền tảng CNN & Tính tay ví dụ
- **Ví dụ tính tay:** Input `224×224×1`, `Conv 7×7`, `64` filter, `stride = 2`, `padding = 3`:
  - Kích thước output: $\lfloor (224 - 7 + 2 \times 3) / 2 \rfloor + 1 = \lfloor 223 / 2 \rfloor + 1 = 111 + 1 = \mathbf{112}$ → **`112 × 112 × 64`**.
  - Số trọng số: $7 \times 7 \times 1 \times 64 = \mathbf{3.136}$ (cộng thêm `64` bias nếu `bias=True` = `3.200`; trong `ResNet-18`, `conv1` để `bias=False` vì theo sau là `BatchNorm2d` đã có tham số dịch $\beta$).
- **Công thức kích thước output của Conv:** $\lfloor (W - K + 2P) / S \rfloor + 1$ ($W$: cạnh vào, $K$: kích thước kernel, $P$: padding, $S$: stride).
- **Vì sao Conv ít tham số hơn Fully Connected nhiều?**
  - Nhờ **kết nối cục bộ** (chỉ nhìn cửa sổ $K \times K$) và **chia sẻ trọng số** (cùng một kernel trượt trên toàn bộ ảnh).
- **Pooling & ReLU dùng để làm gì? Bỏ ReLU thì sao?**
  - **Pooling** giảm kích thước không gian feature map và tăng tính bất biến với dịch chuyển nhỏ.
  - **ReLU** ($\max(0, x)$) tạo tính phi tuyến. Nếu bỏ hàm kích hoạt, chồng nhiều lớp tuyến tính lại vẫn chỉ tương đương **một phép biến đổi tuyến tính duy nhất**, không học được ranh giới phân loại phi tuyến.
- **Softmax + Cross-Entropy:**
  - Mô hình xuất ra vector **logits** $z \in \mathbb{R}^K$. Softmax chuyển logits thành phân phối xác suất tổng bằng 1. Cross-Entropy đo sai lệch $-\log p_{y_{\text{true}}}$ (đoán sai càng tự tin thì loss càng lớn).
- **4 bước của một vòng train:** `forward` (tính logits) → `loss` (tính sai số) → `backward` (tính gradient) → `step` (cập nhật trọng số). Phải gọi `optimizer.zero_grad()` trước mỗi bước; nếu quên, PyTorch sẽ **cộng dồn** gradient các batch làm bước cập nhật sai hướng.
- **Overfitting & Train / Val / Test:**
  - Overfitting là mô hình học thuộc dữ liệu train nhưng kém trên dữ liệu mới.
  - **Train** để cập nhật trọng số; **Val** để chọn siêu tham số, early stopping, chọn `best.pt`; **Test** chỉ dùng **một lần cuối** để đo năng lực tổng quát hóa khách quan.

### C3. Dữ liệu & Lớp `Normal`
- **Vì sao chỉ lấy răng `Normal` trong ảnh tập `(c)` (ghép với tập `(b)`) chứ không lấy từ tập `(b)` bất kỳ?**
  - Tập `(b)` không có nhãn bệnh nên không biết răng nào khỏe. Chỉ trên các ảnh trùng giữa `(b)` và `(c)` (ghép bằng mã băm MD5), răng có khung ở `(b)` mà không trùng khung bệnh ở `(c)` mới được xem là `Normal`.
- **Giả định & giới hạn lớp `Normal`:** Giả định *"không có khung trong tập `(c)` = không mắc 4 bệnh"*; giới hạn là răng vẫn có thể có miếng trám, đã điều trị tủy hoặc sâu nhẹ bị bỏ sót.
- **Vì sao phải chọn `Normal` theo đúng tỉ lệ nhóm răng của răng bệnh?**
  - Vì sâu răng tập trung chủ yếu ở răng hàm (~70%). Nếu `Normal` lấy nhiều răng cửa/nanh (hẹp, nhiều viền đen), mô hình sẽ học vẹt hình dạng khung/viền đen thay vì học tổn thương.

### TV2.1. Repo & Colab
- **Vì sao copy và giải nén `cls5.zip` từ Drive vào `/content/` trước khi train?**
  - Đọc hàng nghìn ảnh nhỏ trực tiếp qua mount mạng Google Drive rất chậm (nghẽn I/O), làm GPU phải chờ. Copy vào SSD cục bộ `/content/` giúp tốc độ đọc file nhanh hơn rất nhiều.

### TV2.2. Kiến trúc `ResNet-18` (`models/resnet.py`)
- **Degradation problem là gì? Vì sao học phần dư $F(x) = H(x) - x$ dễ hơn học thẳng $H(x)$?**
  - Khi mạng CNN sâu lên mà không có skip connection, ngay cả **train error cũng xấu đi** do khó tối ưu ánh xạ đồng nhất. Điều này được chứng minh trực tiếp trong **Ablation 2 (`resnet18_noskip`)**: bỏ skip connection làm `Val Macro-F1` tụt hẳn `-0,1000` (`0,6405 → 0,5405`) và mô hình cũng học chậm hơn ngay trên tập train: cùng ở epoch 33, `train_acc` là `76,6%` (có skip) so với `59,6%` (không skip).
  - Với $y = F(x) + x$, khi một khối không cần biến đổi nhiều, mạng chỉ cần đẩy $F(x) \to 0$. Lúc lan truyền ngược, $\frac{\partial y}{\partial x} = 1 + \frac{\partial F}{\partial x}$ luôn có số hạng $+1$ giúp gradient truyền thẳng về các tầng nông.
- **Khi nào nhánh shortcut cần `Conv 1×1 stride 2 + BatchNorm`?**
  - Ở khối đầu tiên của Stage 2, 3, 4 khi kích thước không gian giảm một nửa (`stride=2`) và số kênh tăng gấp đôi (`64→128→256→512`), phải chiếu $x$ qua `Conv 1×1 stride 2` để khớp kích thước tensor trước khi cộng với $F(x)$.
- **BatchNorm làm gì? Khác nhau thế nào giữa `train()` và `eval()`?**
  - Chuẩn hóa đầu ra từng kênh về mean 0, var 1 rồi giãn/dịch bằng tham số học được $\gamma, \beta$.
  - Ở `train()`: dùng mean/var của **mini-batch hiện tại** và cập nhật `running_mean / running_var`.
  - Ở `eval()`: dùng `running_mean / running_var` cố định đã tích lũy, không phụ thuộc batch size.
- **Global Average Pooling (GAP) thay cho FC lớn có lợi gì?**
  - Rút gọn feature map `512×7×7` về vector `512` chiều, nên lớp `fc` cuối chỉ còn `512×5 + 5 = 2.565` tham số thay vì hàng chục triệu tham số → giảm mạnh overfitting.

### TV2.3 & TV2.4. `train.py` & `--resume`
- **Class weight tính thế nào, vì sao cần (và bài học từ Ablation 1)?**
  - Trong `train.py`: $w_c = N / (K \cdot n_c)$ chuẩn hóa trung bình về `1.0` (`Caries: 0,209`, `Deep Caries: 0,838`, `Periapical Lesion: 2,838`, `Impacted: 0,740`, `Normal: 0,376`) để phạt nặng hơn khi đoán sai lớp hiếm (`Periapical Lesion` ít hơn `Caries` `13,6 lần`).
  - Trong Ablation 1 (`--no-class-weight`), `Val Macro-F1` đạt `0,6600` (nhỉnh hơn `+0,0195`), nhưng chênh lệch này nằm trong biên nhiễu `±0,03` của 1 seed trên 718 mẫu val, nên **chưa đủ cơ sở kết luận** class weight có lợi hay có hại. Trọng số thô `13,6×` (`2,838` vs `0,209`) là một giả thuyết có thể giải thích, nhưng chưa được kiểm chứng (cần nhiều seed hoặc thử trọng số làm mượt).
- **Vì sao Augmentation chỉ áp cho train, không áp cho val/test?**
  - Train cần tăng đa dạng dữ liệu để chống học vẹt; Val/Test phải giữ nguyên ảnh thật cố định để đánh giá công bằng và tái lập.
- **Vì sao đánh giá phải dùng `torch.no_grad()`?**
  - Tắt lưu đồ thị tính đạo hàm, giảm mạnh bộ nhớ GPU và tăng tốc suy luận.
- **Vì sao chọn checkpoint theo `Macro-F1` thay vì `Accuracy`?**
  - Trên dữ liệu lệch lớp (`Caries` chiếm 46%), mô hình bỏ qua lớp hiếm `Periapical Lesion` vẫn có Accuracy cao, còn `Macro-F1` lấy trung bình đều 5 lớp nên phản ánh công bằng cả lớp hiếm.
- **Checkpoint `--resume` cần lưu những gì?**
  - Phải lưu `model_state_dict`, `optimizer_state_dict` (trạng thái moment của AdamW), `scheduler_state_dict` (lịch Cosine LR), `scaler_state_dict`, `epoch`, `best_val_f1`, `patience_counter` để khi nối lại trên Colab không bị reset LR hay mất momentum.
