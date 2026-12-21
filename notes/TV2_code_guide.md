# TV2: Hướng dẫn đọc hiểu code (dành cho người chưa đọc code)

> File này đi kèm `notes/TV2.md`. `TV2.md` là **đáp án lý thuyết**, còn file này là **bản đồ đọc code**: đọc cái gì, theo thứ tự nào, mỗi đoạn làm gì, và thầy có thể chỉ vào đâu để hỏi.
> Mục tiêu: nếu thầy mở `models/resnet.py` hoặc `train.py` ra rồi chỉ vào một đoạn, bạn nói được **đoạn đó làm gì và vì sao**.

---

## 0. Ba file cần đọc và thứ tự

| Thứ tự | File | Độ dài | Mức ưu tiên |
|---|---|---|---|
| 1 | `models/resnet.py` | ~200 dòng | **Đọc kỹ hết.** Đây là phần "của bạn" nhất, thầy sẽ hỏi nhiều nhất |
| 2 | `train.py`, hàm `run_one_epoch` và `main()` | ~100 + ~250 dòng | **Đọc kỹ.** Là vòng lặp train thật |
| 3 | `train.py`, các hàm còn lại | còn lại | Chỉ cần biết hàm đó **tồn tại để làm gì** (bảng ở mục 3) |

Bạn không cần đọc notebook `resnet18_standalone_colab.ipynb` (đó là thí nghiệm phụ).

---

## 1. `models/resnet.py` — đọc từng phần

### 1.1. `BasicBlock` (khối cơ bản, lặp lại 8 lần trong ResNet-18)

Ý tưởng: ảnh đi vào khối, qua 2 lớp conv, rồi **cộng lại với chính ảnh ban đầu**.

```
x ──► conv1(3x3) ─► bn1 ─► ReLU ─► conv2(3x3) ─► bn2 ──┐
│                                                      (+) ─► ReLU ─► out
└───────────────────── identity (đường tắt) ───────────┘
```

Đọc hàm `forward` theo đúng thứ tự:

| Dòng code | Ý nghĩa |
|---|---|
| `identity = x` | Giữ một bản sao đầu vào để dùng cho đường tắt |
| `out = self.conv1(x)` → `bn1` → `relu` | Nhánh chính, lớp 1 |
| `out = self.conv2(out)` → `bn2` | Nhánh chính, lớp 2 (chưa ReLU, vì còn phải cộng) |
| `if self.use_skip:` | Cờ để bật/tắt đường tắt. Dùng cho ablation `resnet18_noskip` |
| `identity = self.downsample(x)` (nếu có) | Nếu kích thước đổi thì phải biến đổi `identity` cho khớp |
| `out = out + identity` | **Đây là skip connection**, dòng quan trọng nhất file |
| `out = self.relu(out)` | ReLU đặt **sau** phép cộng |

Vì sao `bias=False` ở các `Conv2d`? Vì ngay sau mỗi conv là `BatchNorm`, BatchNorm đã có tham số dịch (β) nên bias của conv thừa.

### 1.2. `downsample` — khi nào có, để làm gì

Phép cộng `out + identity` chỉ làm được khi **hai tensor cùng kích thước**. Ở đầu stage 2, 3, 4 thì nhánh chính đổi kích thước (giảm một nửa chiều dài/rộng, gấp đôi số kênh), còn `identity` thì chưa. Vì vậy phải cho `identity` đi qua `Conv 1×1 stride 2 + BatchNorm` để khớp.

Mình đã chạy kiểm tra: ResNet-18 có đúng **3** khối `downsample`: `layer2.0`, `layer3.0`, `layer4.0` (stage 1 không cần vì kích thước không đổi).

Điều này cho bạn một con số để nói khi vấn đáp: bản `resnet18_noskip` có `10.998.981` tham số, ít hơn bản chuẩn `173.824`. Đó chính là tham số của 3 nhánh `downsample`.

### 1.3. `ResNet18` — cách lắp các khối

Theo dõi **kích thước tensor** khi một ảnh `1×224×224` đi qua mạng (đã chạy thật để lấy số):

| Bước | Kích thước đầu ra | Giải thích |
|---|---|---|
| Ảnh vào | `1 × 224 × 224` | 1 kênh xám |
| `conv1` (7×7, stride 2) | `64 × 112 × 112` | Giảm một nửa kích thước, tăng lên 64 kênh |
| `bn1` + `relu` + `maxpool` | `64 × 56 × 56` | maxpool giảm thêm một nửa |
| `layer1` (2 khối, 64 kênh) | `64 × 56 × 56` | Không đổi kích thước |
| `layer2` (2 khối, 128 kênh) | `128 × 28 × 28` | Khối đầu có `stride=2` + `downsample` |
| `layer3` (2 khối, 256 kênh) | `256 × 14 × 14` | Như trên |
| `layer4` (2 khối, 512 kênh) | `512 × 7 × 7` | Như trên |
| `avgpool` | `512 × 1 × 1` | Trung bình mỗi kênh `7×7` thành 1 số |
| `flatten` → `fc` | `5` | 5 điểm số (logits) cho 5 lớp |

Quy luật cần nhớ: **kích thước giảm dần (224→112→56→28→14→7), số kênh tăng dần (1→64→128→256→512)**. Mạng "nén" thông tin không gian lại và "mở rộng" thành nhiều loại đặc trưng.

Các hàm trong class:

- `_make_layer(planes, num_blocks, stride)`: tạo một stage gồm `num_blocks` khối. Khối đầu nhận `stride` (có thể là 2) và có `downsample` nếu cần; khối sau luôn `stride=1`, không `downsample`. Gọi 4 lần với `[2,2,2,2]` khối → 8 khối × 2 conv + conv đầu + fc = **18 lớp có trọng số**, từ đó có tên "18".
- `_init_weights`: khởi tạo trọng số ngẫu nhiên kiểu **Kaiming** cho conv (phù hợp ReLU), BatchNorm đặt γ=1, β=0. Đây là "train từ đầu": không dùng trọng số huấn luyện sẵn.
- `forward`: chỉ là nối các bước ở bảng trên.
- `AdaptiveAvgPool2d((1,1))`: ép mọi kích thước về `1×1`, nên mạng không phụ thuộc kích thước ảnh vào và `fc` chỉ cần `512×5+5 = 2.565` tham số.
- `dropout`: mặc định `0.0` nên là `nn.Identity()` (không làm gì). Bản chuẩn của nhóm **không dùng dropout**.

### 1.4. `@register_model("resnet18")`

Đây là "đăng ký tên" để `train.py` gọi bằng `--model resnet18`. `resnet18_noskip` cũng đăng ký tương tự nhưng truyền `use_skip=False`. Không có phép màu nào ở đây, chỉ là một cái từ điển ánh xạ tên → hàm tạo mô hình.

---

## 2. `train.py` — luồng chạy từ lúc gõ lệnh đến lúc có `best.pt`

Lệnh bạn đã chạy:

```
python train.py --model resnet18 --task cls5 --epochs 50 --batch-size 32 --lr 1e-3
                --weight-decay 1e-4 --patience 10 --amp --seed 42
```

Hàm `main()` làm lần lượt (đọc theo đúng thứ tự này):

1. **Đọc tham số dòng lệnh** (`parse_args`). Mỗi `--xxx` ở trên là một tham số ở đây.
2. **`seed_everything(42)`**: cố định mọi nguồn ngẫu nhiên (Python, NumPy, PyTorch) để chạy lại ra kết quả như cũ.
3. **Chọn thiết bị**: `cuda` nếu có GPU, ngược lại `cpu`. `--amp` chỉ có tác dụng khi có GPU (tính toán nửa độ chính xác để nhanh hơn).
4. **Đọc dữ liệu** (`load_split_metadata`): đọc `split.csv`, chia ảnh vào `train/val/test`, và **kiểm tra không có ảnh panoramic nào xuất hiện ở hai tập** (nếu có thì báo lỗi dừng chương trình). Đây là cơ chế chống rò rỉ dữ liệu.
5. **Tạo bộ biến đổi ảnh** (`build_image_transform`): train có thêm lật/xoay/đổi sáng, val và test thì không.
6. **Tạo mô hình** (`build_model`) và in số tham số (`11,172,805`).
7. **Tính class weight** (`compute_class_weights`) rồi đưa vào hàm loss.
8. **Tạo optimizer `AdamW` và scheduler `CosineAnnealingLR`.**
9. **Vòng lặp epoch** (phần quan trọng nhất, mục 2.2).
10. **Ghi `summary.json`** và in dòng `[done]`.

### 2.1. `run_one_epoch` — vòng lặp học thật sự

Hàm này dùng cho **cả train lẫn val**. Có `optimizer` thì là train, không có thì là đánh giá.

| Dòng | Ý nghĩa |
|---|---|
| `model.train(mode=is_train)` | Train → bật chế độ train (BatchNorm dùng thống kê của batch). Val → chế độ eval (BatchNorm dùng thống kê đã tích lũy) |
| `torch.enable_grad()` / `torch.no_grad()` | Train cần tính gradient. Val thì tắt đi cho nhẹ và nhanh |
| `for images, targets in loader` | Lấy từng mini-batch 32 ảnh |
| `optimizer.zero_grad()` | Xóa gradient của batch trước (nếu quên, gradient bị cộng dồn) |
| `logits = model(images)` | **Forward**: ra 5 điểm số cho mỗi ảnh |
| `loss = criterion(logits, targets)` | **Loss**: so với nhãn thật |
| `loss.backward()` | **Backward**: tính gradient của loss theo từng trọng số |
| `optimizer.step()` | **Step**: cập nhật trọng số |
| `scaler.scale(loss).backward()` ... | Cùng 3 bước trên nhưng bọc thêm cho AMP. Hiểu là "phiên bản nửa độ chính xác của backward/step" là đủ |
| `preds = logits.argmax(dim=1)` | Lớp có điểm cao nhất là dự đoán |
| `np.add.at(cm, (y_true, y_pred), 1)` | Cộng 1 vào ô `[nhãn thật, nhãn đoán]` của **ma trận nhầm lẫn** |

Cuối hàm: từ ma trận nhầm lẫn tính Accuracy, Precision, Recall, F1, Macro-F1 (`compute_metrics_from_cm`).

**Lưu ý quan trọng (thầy có thể hỏi):** hàm loss `criterion` được dùng cho **cả train và val**, nên `val_loss` trong log là loss **có class weight**. Vì vậy chỉ so sánh `val_loss` giữa hai lần chạy khi chúng dùng **cùng loại loss**. So `val_loss` của bản có class weight với bản `--no-class-weight` là so hai thước đo khác nhau (xem mục 5).

### 2.2. Phần cuối mỗi epoch trong `main()`

```
scheduler.step()                    # giảm learning rate theo đường cosine
improved = val_f1 > best_val_f1     # val Macro-F1 có tốt hơn kỷ lục không?
if improved:  lưu best.pt, patience_counter = 0
else:         patience_counter += 1
torch.save(..., "last.pt")          # luôn lưu để --resume
if patience_counter >= patience:    # 10 epoch liền không tiến bộ -> dừng
    break
```

Đó là cách `best.pt` ra đời: **epoch có Val Macro-F1 cao nhất**, không phải epoch cuối. Vì thế bản chuẩn dừng ở epoch 50 nhưng `best.pt` là của epoch 40.

### 2.3. `--resume` (nối lại khi Colab bị ngắt)

Khi có `--resume last.pt`, chương trình nạp lại **bốn thứ**: trọng số mô hình, trạng thái optimizer, trạng thái scheduler, và các biến theo dõi (`epoch`, `best_val_f1`, `patience_counter`). Thiếu optimizer thì AdamW mất "đà" đang tích lũy; thiếu scheduler thì learning rate bị đặt lại từ đầu.

---

## 3. Bản đồ các hàm còn lại của `train.py`

| Hàm / lớp | Làm gì | Cần hiểu đến đâu |
|---|---|---|
| `seed_everything` | Cố định ngẫu nhiên | Biết mục đích |
| `build_image_transform` | Chuỗi biến đổi ảnh. Train: lật ngang, xoay ±10°, đổi sáng/tương phản, rồi chuẩn hóa `mean=0.5, std=0.5` | Biết train có augmentation, val/test thì không |
| `load_split_metadata` | Đọc CSV, gán nhãn, **kiểm tra rò rỉ** theo `source_image` | Biết ý tưởng chống rò rỉ |
| `SplitCSVDataset` | Mở ảnh theo đường dẫn, đổi sang xám, áp biến đổi, trả `(ảnh, nhãn)` | Biết nó là cầu nối giữa CSV và PyTorch |
| `SyntheticToothDataset` | Dữ liệu giả để test chương trình khi chưa có ảnh thật | Có thể bỏ qua |
| `compute_class_weights` | Trọng số lớp (mục 4) | **Phải hiểu** |
| `compute_metrics_from_cm` | Tính metric từ ma trận nhầm lẫn (mục 4) | **Phải hiểu** |
| `load_pretrained_backbone` | Nạp trọng số cũ cho `--init-from` (bỏ qua lớp nào không khớp kích thước, ví dụ lớp `fc` cuối) | TV4 dùng, bạn chỉ cần biết tồn tại |
| `run_one_epoch` | Vòng học (mục 2.1) | **Phải hiểu** |
| `run_overfit_sanity_test` | Cho mô hình học thuộc 32 ảnh. Nếu loss không về gần 0 thì code có lỗi | Biết đây là bài kiểm tra "mô hình có học được không" |
| `_write_history_csv` | Ghi `history.csv` | Có thể bỏ qua |

---

## 4. Hai phép tính nên tự làm được bằng tay

### 4.1. Class weight (số thật của lần chạy chuẩn)

Số ảnh train mỗi lớp: Caries 1819, Deep Caries 454, Periapical 134, Impacted 514, Normal 1011 (tổng 3932, K = 5 lớp).

- Bước 1: `w = N / (K × n_c)`. Ví dụ Periapical: `3932 / (5 × 134) = 5,87`; Caries: `3932 / (5 × 1819) = 0,43`.
- Bước 2: chia cho trung bình của 5 trọng số (khoảng 2,07) để trung bình bằng 1.
- Kết quả khớp log: `[0.209, 0.838, 2.838, 0.740, 0.376]`.

Ý nghĩa: sai một ảnh Periapical bị phạt nặng gấp `2,838 / 0,209 ≈ 13,6` lần so với sai một ảnh Caries, để mô hình không "bỏ rơi" lớp hiếm.

### 4.2. Macro-F1 từ ma trận nhầm lẫn thật (val của bản chuẩn)

Hàng là nhãn thật, cột là nhãn đoán, thứ tự `[Caries, Deep, Peri, Impacted, Normal]`:

```
Caries    [226  27  10   4  68]   -> tổng 335
Deep      [ 28  42   3   4   3]   -> tổng  80
Peri      [  3   2  18   0   1]   -> tổng  24
Impacted  [  1   1   0  84   4]   -> tổng  90
Normal    [ 60  14   9   6 100]   -> tổng 189
```

Với mỗi lớp: Precision = đúng / tổng cột; Recall = đúng / tổng hàng; F1 = 2PR/(P+R).

| Lớp | Đúng | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Caries | 226 | 226/318 = 71,1% | 226/335 = 67,5% | 0,693 |
| Deep Caries | 42 | 42/86 = 48,8% | 42/80 = 52,5% | 0,506 |
| Periapical | 18 | 18/40 = 45,0% | 18/24 = 75,0% | 0,563 |
| Impacted | 84 | 84/98 = 85,7% | 84/90 = 93,3% | 0,894 |
| Normal | 100 | 100/176 = 56,8% | 100/189 = 52,9% | 0,548 |

**Macro-F1 = trung bình cộng 5 F1 = (0,693+0,506+0,563+0,894+0,548)/5 = 0,6405** (khớp đúng số trong log).
Accuracy = `(226+42+18+84+100)/718 = 470/718 = 65,46%`.

Điều đọc được từ bảng: lớp `Impacted` dễ nhất (F1 0,89), còn `Deep Caries`, `Periapical`, `Normal` khó (F1 khoảng 0,5–0,56). Lỗi nhầm nhiều nhất là `Caries ↔ Normal` (68 + 60 ca) và `Caries ↔ Deep Caries` (27 + 28 ca).

---

## 5. Giới hạn thật của kết quả (nên nói thẳng khi vấn đáp)

1. **Mỗi cấu hình chỉ chạy 1 seed.** Nhóm đã ghi nhận Val Macro-F1 dao động khoảng ±0,03 giữa các epoch và các lần chạy. Vì vậy:
   - `ResNet-18` 0,6405 so với `MobileNetV2` 0,649 và `DenseNet-121` 0,655: **không kết luận được ai hơn**.
   - Bản không class weight 0,6600 so với chuẩn 0,6405 (chênh +0,0195): **nằm trong nhiễu**, chưa đủ để nói class weight có hại hay có lợi.
   - Bản bỏ skip connection 0,5405 (chênh −0,10): **lớn hơn nhiễu nhiều lần**, đây mới là kết luận chắc.
2. **Không so `val_loss` giữa bản có và không có class weight** (mục 2.1): hai loss khác công thức nên số không so được. Chỉ so Macro-F1/Accuracy.
3. **Tập test chưa được dùng.** Mọi số ở trên là trên tập val. Số test sẽ có sau khi nhóm chốt nhãn `kanal`.
4. **Val Macro-F1 cũng là tiêu chí chọn `best.pt`**, nên con số val hơi lạc quan hơn năng lực thật. Đó là lý do cần tập test riêng.

---

## 6. Câu hỏi thầy có thể hỏi dựa trên code (tự trả lời rồi đối chiếu)

1. *Chỉ vào `out = out + identity`:* dòng này làm gì? Nếu bỏ thì sao? (Gợi ý: đây là skip connection; bỏ thì thành `resnet18_noskip`, Macro-F1 tụt 0,10 trong thí nghiệm của bạn.)
2. *Tại sao `identity = self.downsample(x)` chỉ xảy ra ở một số khối?* (Chỉ khi kích thước hoặc số kênh đổi; có đúng 3 khối.)
3. *Ảnh `224×224` qua mạng thì kích thước thay đổi thế nào, và vì sao cuối cùng là `7×7`?* (Bảng ở mục 1.3: chia 2 năm lần.)
4. *`bias=False` ở conv để làm gì?* (BatchNorm đã có β.)
5. *Vì sao `fc` chỉ có 2.565 tham số trong khi mạng có 11 triệu?* (Global average pooling; phần lớn tham số nằm ở `layer4`, khoảng 75%.)
6. *`model.train()` và `model.eval()` khác gì? Vì sao phải `torch.no_grad()` khi đánh giá?*
7. *`optimizer.zero_grad()` để làm gì? Quên thì sao?*
8. *Vì sao `best.pt` là epoch 40 mà không phải epoch 50?* (Lưu theo Val Macro-F1 cao nhất; early stopping.)
9. *Vì sao dùng Macro-F1 mà không dùng Accuracy?* (Dữ liệu lệch lớp; ví dụ Caries chiếm khoảng 46% tập train.)
10. *Chống rò rỉ dữ liệu được làm ở đâu?* (`load_split_metadata`: chia theo ảnh panoramic và báo lỗi nếu một `source_image` nằm ở hai tập.)
11. *Vì sao val không dùng augmentation?* (Đánh giá phải trên ảnh thật, cố định, để so sánh công bằng.)
12. *Nếu thầy hỏi bạn có tự viết hết code không?* Hãy trả lời trung thực về cách làm (có dùng AI hỗ trợ) và quan trọng hơn là chứng minh bạn **hiểu từng phần** bằng các câu trả lời ở trên.

---

## 7. Cách tự kiểm tra bản thân trong 15 phút

Mở Python (hoặc Colab) ở thư mục repo và chạy:

```python
import torch
from models import build_model
m = build_model('resnet18', num_classes=5, in_channels=1).eval()
x = torch.randn(1, 1, 224, 224)
x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
print('sau stem', x.shape)
for name in ['layer1', 'layer2', 'layer3', 'layer4']:
    x = getattr(m, name)(x)
    print(name, x.shape)
```

Nếu bạn dự đoán trước được 5 dòng in ra (`64×56×56`, `64×56×56`, `128×28×28`, `256×14×14`, `512×7×7`) và giải thích được vì sao, nghĩa là bạn đã nắm kiến trúc.
