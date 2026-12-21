# TV2: Repo, `train.py`, ResNet-18 (train từ đầu)

> Ghi chú tổng hợp công việc, kết quả thực nghiệm và câu trả lời các mục **"Phải hiểu"** theo `CHECKLIST.md` để ôn vấn đáp (khuyến nghị bạn đọc lại và diễn đạt bằng lời của mình trước buổi bảo vệ).

## 1. Trạng thái công việc của TV2

| Việc | Trạng thái |
|---|---|
| Dựng khung repo dùng chung (`.gitignore`, `README.md`, `requirements.txt`, `models/__init__.py`, `colab_run.ipynb`) | Xong (`main`) |
| `train.py` dùng chung (class weight, augmentation, AdamW, Cosine LR, early stopping theo Macro-F1, `--resume`, `--init-from`, `--overfit-test`) | Xong (`main`, qua test overfit 32 mẫu & test chống rò rỉ) |
| `models/resnet.py` (`BasicBlock`, `ResNet18`, ảnh 1 kênh, 5 lớp, `use_skip`, `dropout`) | Xong (`tv2` → `main`, đúng `11.172.805` tham số) |
| **Train `ResNet-18` chuẩn nhóm bằng `train.py` (`cls5` gốc, seed 42, 50 ep)** | **Xong (`Val Macro-F1 = 0,6405`, `Val Acc = 0,6546` @ ep 40; chưa chấm test)** |
| **Ablation TV2 (cùng `train.py`, seed 42, chưa chấm test)** | **Xong (`no-class-weight`: `0,6600`; `resnet18_noskip`: `0,5405` — tụt `-0,1000`!)** |
| Thí nghiệm mở rộng cải tiến pipeline (`resnet18_standalone_colab.ipynb` v4.1) | Xong (tách mục riêng tham khảo, không gộp bảng so sánh 4 kiến trúc) |
| Test cuối trên 1.752 crop (chạy **đúng 1 lần** bằng `evaluate.py` của TV3) | Chờ cả nhóm chốt nhãn `kanal` rồi chạy cùng lúc với TV1 & TV3 |
| Bản thảo chương Báo cáo (Phương pháp + Kết quả ResNet-18) | Xong (`notes/TV2_report_section.md`) |

---

## 2. Kết quả chính thức `ResNet-18` chuẩn nhóm (`train.py` — dùng cho bảng so sánh 4 mô hình)

- **Cấu hình đồng bộ 100% với TV1, TV3, TV4:** `python train.py --model resnet18 --task cls5 --epochs 50 --batch-size 32 --lr 1e-3 --weight-decay 1e-4 --patience 10 --amp --seed 42` trên đúng bộ `cls5.zip` nguyên bản (`3.932` train / `718` val, ảnh `1×224×224`, CE + class weight, augmentation chuẩn).
- **Kiến trúc:** `ResNet-18` tự cài đặt từ đầu trong `models/resnet.py`, `11.172.805` tham số (`dropout=0.0`).
- **Kết quả trên tập `Val` (`718` crop, chưa đụng tập `Test`):**
  - **Best Epoch:** `40` (dừng sớm ở epoch `50` sau `10` epoch không tăng `Val Macro-F1`).
  - **Val Accuracy:** **`65,46%`** (`0,6546`)
  - **Val Macro-F1:** **`64,05%`** (`0,6405`)
  - **Val Confusion Matrix (`[Caries, Deep Caries, Periapical Lesion, Impacted, Normal]`):**
    - `Caries (335)`: `226` đúng (`Recall 67,5%`)
    - `Deep Caries (80)`: `42` đúng (`Recall 52,5%`)
    - `Periapical Lesion (24)`: `18` đúng (`Recall 75,0%`)
    - `Impacted (90)`: `84` đúng (`Recall 93,3%`)
    - `Normal (189)`: `100` đúng (`Recall 52,9%`)
- **Đối chiếu ngang trên `Val` với 3 thành viên còn lại (cùng `train.py` & `cls5`):**
  - `LeNet-5` (TV1): `0,519` | **`ResNet-18` (TV2): `0,641`** | `MobileNetV2` (TV3): `0,649` | `DenseNet-121` từ đầu (TV4): `0,655` *(3 kiến trúc CNN hiện đại train từ đầu chênh nhau `< 0,015`, nằm trong biên dao động `±0,03` nên tương đương nhau; vượt trội rõ rệt so với `LeNet-5` nông).*

### Kết quả 2 thí nghiệm Ablation của TV2 (cùng `train.py`, `cls5` gốc, `seed 42`, chưa chấm test)

| Cấu hình | Tham số | Best Epoch | Val Acc | **Val Macro-F1** | Chênh so với chuẩn |
|---|---:|---:|---:|---:|---|
| `ResNet-18` chuẩn (có `skip`, có `class_weight`) | `11.172.805` | 40 | `65,46%` | **`0,6405`** | Mốc gốc |
| `ResNet-18` **không `class_weight`** (`--no-class-weight`) | `11.172.805` | 22 | `67,13%` | **`0,6600`** | `+0,0195` *(trong biên `±0,03`)* |
| `ResNet-18` **bỏ skip connection** (`resnet18_noskip`) | `10.998.981` | 33 | `55,15%` | **`0,5405`** | **`-0,1000` (tụt rõ rệt!)** |

- **Nhận xét Ablation 1 (`--no-class-weight`):** trọng số nghịch đảo thô trong `train.py` chênh `13,6 lần` (`2,838` vs `0,209`) hơi gắt nên làm loss dao động mạnh hơn; tắt `class_weight` đạt `0,6600` (nhỉnh hơn `0,0195`, nằm trong biên nhiễu `±0,03` của 1 seed trên 718 mẫu val). Gợi ý nếu dùng `class_weight` nên làm mượt thay vì lấy nghịch đảo thô.
- **Nhận xét Ablation 2 (`resnet18_noskip`):** bỏ skip connection làm tụt thẳng **`-0,1000` Val Macro-F1** (vượt xa biên `±0,03`) và ngay cả trên tập train `train_acc` cũng chỉ lên được `66%` (so với `85–87%` khi có skip) — chứng minh thực nghiệm rất rõ hiện tượng **degradation** của mạng CNN sâu khi thiếu kết nối phần dư.

### Thí nghiệm mở rộng riêng (tối ưu pipeline `v4.1` — mục tham khảo, không gộp bảng chính)
- Khi thử nghiệm thêm bộ lọc nhiễu hình học + `Seam-Free CLAHE` + `FocalCE` + `WeightedRandomSampler` + `Dropout(0.35)` + `Mixup` + `ModelEMA + refresh_ema_bn` (`85` epoch, `resnet18_standalone_colab.ipynb`): `Val Macro-F1` đạt `0,6724` (đồ thị mượt, hết răng cưa). Ghi rõ: bản mở rộng này đã chạy thử nghiệm trên test qua nhiều vòng (`v1 → v4.1`) nên chỉ dùng làm phân tích kỹ thuật huấn luyện, không đặt chung bảng so sánh kiến trúc.

---

## 3. Trả lời mục "Phải hiểu" (Ôn vấn đáp theo `CHECKLIST.md`)

### C1. Git & Quy trình làm việc nhóm
- **Branch là gì? Vì sao mỗi người một nhánh rồi gộp qua Pull Request?**
  - Branch là một nhánh phát triển độc lập tách ra từ `main`, cho phép mỗi thành viên chỉnh sửa code của mình mà không làm hỏng bản đang chạy ổn định của người khác. Gộp qua Pull Request giúp chủ file review thay đổi, kiểm tra conflict trước khi hợp nhất vào `main`.
- **Vì sao không commit data và checkpoint lên GitHub?**
  - Git được thiết kế cho file mã nguồn văn bản nhỏ, không phải cho file nhị phân lớn hàng trăm MB (`*.pt`, `*.zip`, hàng nghìn ảnh PNG). Commit file nặng làm phình lịch sử repo vĩnh viễn, clone/pull rất chậm và vượt giới hạn dung lượng của GitHub (100 MB/file).

### C2. Nền tảng CNN & Tính tay ví dụ
- **Ví dụ tính tay:** Input `224×224×1`, `Conv 7×7`, `64` filter, `stride = 2`, `padding = 3`:
  - Kích thước output: $\lfloor (224 - 7 + 2 \times 3) / 2 \rfloor + 1 = \lfloor 223 / 2 \rfloor + 1 = 111 + 1 = \mathbf{112}$ → **`112 × 112 × 64`**.
  - Số tham số trọng số: $7 \times 7 \times 1 \times 64 = \mathbf{3.136}$ (nếu có bias thì cộng thêm `64` = `3.200`; trong `ResNet-18` dùng `bias=False` vì đứng ngay sau là `BatchNorm2d` đã có tham số dịch chuyển $\beta$).
- **Công thức kích thước output của Conv:** $\lfloor (W - K + 2P) / S \rfloor + 1$, trong đó $W$ là cạnh ảnh vào, $K$ là kích thước kernel, $P$ là padding (đệm viền), $S$ là stride (bước trượt).
- **Vì sao Conv ít tham số hơn Fully Connected rất nhiều?**
  - Nhờ hai tính chất: **kết nối cục bộ** (mỗi nơ-ron chỉ nhìn một vùng nhỏ $K \times K$ thay vì toàn bộ ảnh) và **chia sẻ trọng số** (cùng một bộ lọc trượt khắp toàn bộ bức ảnh).
- **Pooling & ReLU dùng để làm gì? Bỏ ReLU thì sao?**
  - **Pooling** giảm kích thước không gian feature map, giảm tính toán và tăng nhẹ tính bất biến trước dịch chuyển nhỏ.
  - **ReLU** ($\max(0, x)$) tạo tính phi tuyến và giúp gradient không bị triệt tiêu ở miền dương. Nếu bỏ toàn bộ hàm kích hoạt phi tuyến, chồng nhiều lớp tuyến tính lại về mặt toán học vẫn chỉ tương đương **một phép nhân ma trận tuyến tính duy nhất**, mạng không học được ranh giới phân loại phức tạp.
- **Softmax + Cross-Entropy:**
  - Mạng xuất ra vector **logits** thô $z \in \mathbb{R}^K$. Softmax chuẩn hóa logits thành phân phối xác suất cộng bằng 1. Cross-Entropy đo mức độ sai lệch giữa phân phối dự đoán và nhãn thật: $-\log p_{y_{\text{true}}}$ (đoán đúng càng tự tin thì loss càng gần 0; đoán sai mà tự tin thì bị phạt rất nặng).
- **4 bước của một vòng train:**
  1. `forward`: đưa batch ảnh qua mạng để tính `logits`.
  2. `loss`: so sánh `logits` với nhãn thật bằng hàm mất mát.
  3. `backward`: lan truyền ngược tính đạo hàm (gradient) của loss theo từng tham số.
  4. `step`: optimizer (AdamW) cập nhật trọng số theo chiều giảm loss.
  - *(Nhớ gọi `optimizer.zero_grad()` trước `backward`; nếu quên, PyTorch sẽ **cộng dồn** gradient của batch mới vào batch cũ làm bước cập nhật sai hướng và phình to.)*
- **Overfitting & Vai trò Train / Val / Test:**
  - Overfitting là hiện tượng mô hình học thuộc nhiễu/chi tiết riêng của tập train nên kết quả train rất cao nhưng kém trên dữ liệu mới.
  - **Train** dùng để cập nhật trọng số; **Val** dùng để chọn siêu tham số, early stopping và chọn `best.pt`; **Test** chỉ dùng **một lần cuối** để đo năng lực tổng quát hóa khách quan (nếu chỉnh mô hình theo Test thì Test biến thành Val thứ hai và con số báo cáo bị lạc quan giả tạo).

### C3. Dữ liệu & Lớp `Normal`
- **Vì sao chỉ lấy răng `Normal` trong ảnh tập `(c)` (qua ghép ảnh trùng với tập `(b)`) chứ không lấy bừa từ tập `(b)`?**
  - Tập `(b)` chỉ có khung và số răng, không có nhãn bệnh nên không biết răng nào khỏe hay bệnh. Chỉ trên các ảnh trùng giữa `(b)` và `(c)` (ghép bằng mã băm MD5/CRC32 vì tên file bị đánh số lại), ta mới biết khung nào ở `(b)` không trùng khung bệnh ở `(c)` để rút làm `Normal`.
- **Giả định và giới hạn của lớp `Normal`:**
  - Giả định: *"răng không được bác sĩ khoanh khung bệnh trong tập `(c)` = không mắc 4 bệnh đang xét"*.
  - Giới hạn: răng vẫn có thể có miếng trám, đã điều trị tủy hoặc sâu men sớm bị bác sĩ bỏ sót khi gán nhãn (được chứng minh trực quan trong bảng Error Audit của `v4.1`).
- **Vì sao phải chọn `Normal` theo đúng tỉ lệ nhóm răng của răng bệnh?**
  - Vì sâu răng chủ yếu xảy ra ở răng hàm (~70%). Nếu `Normal` chứa nhiều răng cửa/nanh (hẹp, nhiều viền đen), mô hình sẽ học vẹt mẹo "ảnh hẹp = Normal" thay vì học đặc trưng bệnh lý.

### TV2.1. Repo & Colab
- **Vì sao copy và giải nén `cls5.zip` từ Google Drive vào `/content/` (và nạp vào RAM) trước khi train?**
  - Đọc hàng nghìn file ảnh nhỏ trực tiếp qua mount mạng Google Drive bị nghẽn I/O rất chậm, làm GPU phải chờ CPU. Giải nén sang SSD `/content/` và nạp 6.352 ảnh xám `224×224` vào RAM (~310 MB) giúp GPU chạy tối đa công suất (~3 giây/epoch trên Colab GPU).

### TV2.2. Kiến trúc `ResNet-18` (`models/resnet.py`)
- **Degradation problem là gì? Vì sao học phần dư $F(x) = H(x) - x$ dễ hơn học thẳng $H(x)$?**
  - Khi chồng mạng CNN ngày càng sâu (không có skip connection), ngay cả **train error cũng tăng lên** (không phải do overfit mà do mạng rất khó tối ưu hóa để xấp xỉ ánh xạ đồng nhất $H(x) = x$).
  - Khi dùng nhánh tắt $y = F(x) + x$, nếu một tầng dư thừa không cần biến đổi nhiều, mạng chỉ cần đẩy trọng số của $F(x) \to 0$ (rất dễ với khởi tạo nhỏ và weight decay). Đồng thời khi lan truyền ngược, đạo hàm $\frac{\partial y}{\partial x} = 1 + \frac{\partial F}{\partial x}$ luôn có số hạng $+1$ tạo "đường cao tốc" giúp gradient chảy thẳng về các tầng đầu mà không bị triệt tiêu.
- **Khi nào nhánh shortcut cần `Conv 1×1 stride 2 + BatchNorm`?**
  - Ở khối đầu tiên của các Stage 2, 3, 4 (khi kích thước không gian giảm một nửa do `stride=2` và số kênh tăng gấp đôi `64→128→256→512`). Lúc này kích thước tensor $x$ không khớp với $F(x)$ nên không thể cộng trực tiếp, phải chiếu $x$ qua `Conv 1×1 stride 2` để khớp cả chiều dài, chiều rộng và số kênh.
- **BatchNorm làm gì? Khác nhau thế nào giữa `model.train()` và `model.eval()`?**
  - BatchNorm chuẩn hóa đầu ra mỗi kênh về trung bình 0, phương sai 1 rồi nhân giãn $\gamma$ và cộng dịch $\beta$ học được, giúp ổn định phân phối kích hoạt và cho phép học nhanh hơn.
  - Ở `train()`: dùng mean/var của **chính mini-batch hiện tại** và cập nhật trung bình trượt `running_mean / running_var`.
  - Ở `eval()`: dùng `running_mean / running_var` đã tích lũy (cố định, không phụ thuộc batch size lúc suy luận).
  - **Liên hệ thực tế trong dự án (`refresh_ema_bn` ở bản `v4.1`):** Khi dùng `ModelEMA` kết hợp `Mixup`, nếu copy thẳng `running_mean/var` từ model online sang EMA thì thống kê BN bị lệch pha và bị co phương sai do ảnh trộn Mixup, gây gai răng cưa mạnh ở Epoch 1–35. Chạy `refresh_ema_bn` (tính lại `running_mean/var` chuẩn trên tập train sạch cho mô hình EMA) đã triệt tiêu hoàn toàn hiện tượng răng cưa và đưa Test Macro-F1 lên mức cao nhất `68,36%`.
- **Global Average Pooling (GAP) thay cho FC lớn có lợi gì?**
  - Thay vì làm phẳng feature map `7×7×512 = 25.088` nối vào FC (tốn hàng chục triệu tham số dễ overfit), GAP lấy trung bình từng kênh còn đúng vector `512` chiều → lớp `fc` cuối chỉ còn `512 × 5 + 5 = 2.565` tham số, giảm mạnh overfitting và bớt phụ thuộc vị trí tuyệt đối của vật thể.

### TV2.3 & TV2.4. Quy trình `train.py` & Resume
- **Class weight & Focal Loss giải quyết vấn đề gì?**
  - Tập train lệch lớp nặng (`Caries 1.818` gấp `13,6 lần` `Periapical Lesion 134`). Nếu dùng Cross-Entropy thường, mô hình sẽ thiên vị lớp đông nhất. Kết hợp `WeightedRandomSampler` nhẹ (`power=0.35`) và `FocalCrossEntropyLoss` (`gamma=1.0`, `class_weight power=0.40`) giúp mỗi batch có đủ mẫu lớp hiếm và tập trung đạo hàm vào các ranh giới khó (`Normal ↔ Caries`, `Caries ↔ Deep Caries`).
- **Vì sao Augmentation chỉ áp cho Train, không áp cho Val/Test?**
  - Augmentation tạo biến thể nhân tạo giúp mạng tăng khả năng tổng quát hóa; còn Val/Test phải giữ nguyên ảnh thật cố định để phép đo công bằng và tái lập được giữa các mô hình.
- **Vì sao đánh giá phải bọc `torch.no_grad()`?**
  - Tắt việc xây đồ thị tính toán gradient của PyTorch, giảm khoảng một nửa bộ nhớ VRAM và tăng tốc suy luận.
- **Vì sao chọn checkpoint theo `Macro-F1` thay vì `Accuracy`?**
  - Với dữ liệu lệch lớp (như `Caries` chiếm gần một nửa tập), một mô hình bỏ rơi hoàn toàn lớp hiếm `Periapical Lesion` vẫn có Accuracy cao, nhưng `Macro-F1` (trung bình cộng F1 của cả 5 lớp với trọng số ngang nhau) sẽ lập tức phạt nặng.
- **Checkpoint `--resume` phải lưu những gì?**
  - Phải lưu đủ: `model_state_dict`, `optimizer_state_dict` (các moment $m_t, v_t$ của AdamW), `scheduler_state_dict` (để giữ đúng lịch Cosine LR), `epoch`, `best_val_f1`, `patience_counter` (và `ema_model_state_dict`). Nếu chỉ lưu trọng số model thì khi resume, AdamW bị mất trạng thái momentum và LR nhảy lại từ đầu làm hỏng quá trình hội tụ.
