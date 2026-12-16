# TV1: Data + LeNet-5

> Câu trả lời mục "Phải hiểu" phải **tự viết bằng lời của mình** (CHECKLIST, quy tắc 3).

## Tiến độ
- [x] TV1.1 Tải data và EDA
- [x] TV1.2 Gộp nhãn "không bệnh" (lấy khung có sẵn từ tập (b), không cần vẽ ở C3)
- [x] TV1.3 `prepare_data.py` → `cls5.zip` trên Drive, thư mục `DENTEX_crops/`
- [x] TV1.4 `models/lenet.py`: output `(8, 5)`, 61.281 tham số, qua test overfit
- [x] TV1.5 Train LeNet và chấm trên val bằng `evaluate.py`
- [ ] Đưa checkpoint và kết quả LeNet lên Drive
- [ ] Trả lời "Phải hiểu"

## Cần nhóm chốt
1. **"kanal" (chữa tuỷ) trong tập test tính là Deep Caries.** Tập test dùng hệ nhãn khác (tiếng Thổ), DENTEX không công bố bảng quy đổi. 137/167 răng Deep Caries của test đến từ quy ước này. Đổi quy ước chỉ làm thay đổi tập test.
2. **Răng có nhiều bệnh chỉ giữ một nhãn**, ưu tiên: Periapical Lesion > Impacted > Deep Caries > Caries.
3. **Lớp Normal có 1.600 răng, chọn theo tỉ lệ loại răng của răng bệnh** (PLAN ghi khoảng 1.200, trải đều các nhóm răng).

## TV1.1. Số liệu EDA

Nhãn train/val: COCO, `bbox = [x, y, w, h]`. `category_id_1` là góc phần tư, `_2` là số răng, `_3` là bệnh, đều bắt đầu từ 0.
Nhãn test: 250 file JSON kiểu labelme (polygon).

| Tập (c) | Ảnh | Khung | Caries | Deep Caries | Periapical Lesion | Impacted |
|---|---|---|---|---|---|---|
| train | 705 | 3.529 | 2.189 | 578 | 158 | 604 |
| val | 50 | 182 | 101 | 32 | 9 | 40 |
| test | 250 | 1.600 | 747 | 161 (kanal) | 75 | 221 |

- Khung còn lại của test: küretaj (nạo) 265, çekim (nhổ) 29, kırık (gãy) 11: bỏ. Sağlam (khoẻ) 91: tính là Normal.
- Lệch lớp ở train: Caries gấp 13,9 lần Periapical Lesion.
- Kích thước ảnh phổ biến nhất ở train: 2872×1504.
- Khung bệnh, trung vị: rộng 170, cao 287 pixel. Crop sau khi nới và đệm vuông khoảng 332 pixel, nên chọn input 224.
- 28 ảnh train không được dùng: 27 ảnh không có khung nào, 1 ảnh trùng tập test.

**Ảnh trùng giữa các tập** (so nội dung ảnh):

| Cặp | Số ảnh | Xử lý |
|---|---|---|
| (b) và (c)-train | 260 | Lấy khung răng Normal từ (b), **không cần làm C3** |
| (b) và (c)-val / test | 18 / 85 | **TV4 phải loại 103 ảnh này khỏi `tooth4`** (danh sách trong `eda/overlap_pairs.csv` trên Drive) |
| (c)-train và (c)-test | 1 (`train_332` = `test_181`) | Bỏ khỏi train |

## TV1.2 + TV1.3. Bộ dữ liệu `cls5`

### Cập nhật 15/12: chọn lại răng Normal
- **Vấn đề:** bản đầu có một nửa Normal là răng cửa và răng nanh (hẹp), còn răng bệnh chủ yếu là răng hàm (rộng). Mô hình dễ đoán "hẹp là khoẻ".
- **Đã sửa:** chọn lại Normal theo đúng tỉ lệ loại răng của răng bệnh. Răng bệnh, cách cắt và cách chia tập giữ nguyên.
- **Cần làm:** dùng `cls5.zip` mới trên Drive (110.133.946 byte). Ai đã train trên bản cũ (103.380.347 byte) thì train lại. Không phải sửa `colab_run.ipynb`.
- Ảnh vẫn có răng hẹp, đó là bình thường.

| Răng Normal | Cửa | Nanh | Tiền hàm | Hàm |
|---|---|---|---|---|
| Bản cũ | 400 | 400 | 400 | 400 |
| Bản mới | 81 | 38 | 296 | 1.185 |

### Số liệu

Số răng mỗi lớp ở mỗi tập:

| Lớp | train | val | test | Tổng |
|---|---|---|---|---|
| Caries | 1.819 | 335 | 840 | 2.994 |
| Deep Caries | 454 | 80 | 167 | 701 |
| Periapical Lesion | 134 | 24 | 84 | 242 |
| Impacted | 514 | 90 | 261 | 865 |
| Normal | 1.011 | 189 | 400 | 1.600 |
| **Tổng** | 3.932 | 718 | 1.752 | 6.402 |
| Số ảnh panoramic | 575 | 102 | 294 | 971 |

- Cắt theo khung, nới tổng 15% (7,5% mỗi bên), đệm đen thành vuông, 224×224, ảnh xám PNG.
- Cột `source_set` trong `split.csv` cho biết ảnh thuộc tập nào của DENTEX. Trong test, phần `val` dùng cùng hệ nhãn với train, phần `test` dùng hệ nhãn khác, nên có thể báo cáo điểm riêng.

Đã kiểm tra: không ảnh gốc nào nằm ở hai tập (so cả tên và nội dung); chạy lại ra đúng kết quả cũ; nhãn và khung khớp file gốc; không răng Normal nào trùng răng có khung bệnh.

**Giới hạn (ghi vào báo cáo)**
- Normal = "không có khung bệnh trong tập (c)", không phải răng khoẻ hoàn toàn: có răng đã trám, bọc mão hoặc chữa tuỷ.
- Normal vẫn hơi hẹp hơn răng bệnh, còn Impacted toàn là răng hàm. Mô hình vẫn có thể đoán một phần theo loại răng, nên báo cáo thêm kết quả theo từng nhóm răng (cột `group`).

## Quyết định xử lý dataset (đọc trước khi dùng `cls5`)

Trạng thái: **Plan** = theo PLAN/CHECKLIST. **TV1** = TV1 tự chọn, nhóm có thể đổi. **Chờ chốt** = cần cả nhóm đồng ý.

| # | Quyết định | Vì sao | Ảnh hưởng | Trạng thái |
|---|---|---|---|---|
| 1 | Train chính thức → train/val 85/15; val + test chính thức → test | Giữ test độc lập, chỉ chạy một lần | 575 / 102 / 294 ảnh | Plan |
| 2 | Chia theo ảnh panoramic. Thử 2.000 cách chia, chọn cách có tỉ lệ lớp cân nhất (seed 42) | Răng cùng ảnh mà nằm ở hai tập là rò rỉ dữ liệu | Val chiếm 14,9–15,8% ở mọi lớp | Plan; cách chọn do TV1 |
| 3 | Bỏ `train_332` khỏi train | Trùng hệt `test_181` | 1 ảnh | TV1 |
| 4 | Nhãn test: çürük → Caries, gömülü → Impacted, lezyon → Periapical Lesion, sağlam → Normal | Nghĩa của từ tương ứng trực tiếp | Không có bảng quy đổi chính thức từ DENTEX | TV1 |
| 5 | Nhãn test: **kanal (chữa tuỷ) → Deep Caries** | Sâu tới tuỷ thường phải chữa tuỷ. Đây là suy luận, chưa có nguồn xác nhận | 137/167 răng Deep Caries của test. Không ảnh hưởng train/val | **Chờ chốt** |
| 6 | Bỏ nhãn test küretaj (nạo), çekim (nhổ), kırık (gãy) | Không ứng với lớp nào | Bỏ 305 khung; các răng này cũng không được lấy làm Normal | TV1 |
| 7 | Mỗi răng một nhãn, ưu tiên Periapical Lesion > Impacted > Deep Caries > Caries | Bài toán là một nhãn mỗi răng; giữ lớp hiếm và bệnh nặng hơn | Gộp 106 khung | **Chờ chốt** |
| 8 | Hai khung có IoU > 0,5 là cùng một răng, không so bằng số răng | DENTEX ghi sai số ở vài răng | Dùng khi gộp ở mục 7 | TV1 |
| 9 | Normal lấy từ khung của ảnh (b) trùng hệt ảnh (c), thay cho việc tự vẽ (C3) | PLAN cho phép; khỏi vẽ tay | Có 8.045 răng để chọn | Plan |
| 10 | Chỉ nhận Normal khi số răng không có trong nhãn (c) **và** IoU với mọi khung (c) ≤ 0,3 | Tránh lấy nhầm răng bệnh bị ghi sai số | Không răng Normal nào trùng răng có khung bệnh | TV1 |
| 11 | Normal chọn theo tỉ lệ 4 nhóm răng của răng bệnh, tính riêng từng tập | Để mô hình không đoán theo loại răng. Khác PLAN (trải đều) | 1.600 răng (PLAN ước khoảng 1.200) | **Chờ chốt** |
| 12 | Bỏ ảnh (c) không có khung nào | Không rõ là ảnh khoẻ hay chưa gán nhãn | 27 ảnh train, 4 ảnh val chính thức | TV1 |
| 13 | Nới khung tổng 15% (7,5% mỗi bên) | Lấy thêm xương quanh chóp răng; CHECKLIST cho 10–20% | Đổi bằng `--margin` | TV1 |
| 14 | Đệm đen thành vuông rồi resize 224, ảnh xám | Răng không bị méo | Phần đệm làm lộ tỉ lệ khung | Plan |
| 15 | Không tăng tương phản (CLAHE) ở bản chính | Để dành cho ablation của TV1 | Bật bằng `--clahe` | TV1 |

### Cách dùng
- Dùng chung `DENTEX_crops/cls5.zip` trên Drive. Không tự cắt hoặc chia lại, để các mô hình so sánh công bằng.
- Không chọn mô hình hay chỉnh tham số theo điểm test.
- Lệch lớp: train có 1.819 Caries nhưng chỉ 134 Periapical Lesion. `train.py` đã bật class weight sẵn.
- Khi báo cáo điểm test, nên tách theo cột `source_set`: `val` (248 răng) cùng hệ nhãn với train, `test` (1.504 răng) dùng nhãn quy đổi ở mục 4–6. Hai phần chênh nhau nhiều thì có thể do khác hệ nhãn, không hẳn do mô hình.

Các cột của `split.csv`:

| Cột | Ý nghĩa |
|---|---|
| `path`, `label`, `split`, `source_image` | Theo quy ước trong README |
| `source_set` | Tập gốc của DENTEX: train / val / test |
| `fdi`, `group` | Số răng theo FDI và nhóm răng. Chỉ để tham khảo vì DENTEX có vài răng ghi sai số |
| `x`, `y`, `w`, `h` | Khung gốc trên ảnh panoramic, trước khi nới |

### Muốn đổi quyết định
Quy tắc ở mục 5, 7, 8, 11 nằm ở đầu `prepare_data.py` (`TEST_LABEL_MAP`, `PRIORITY`, `SAME_TOOTH_IOU`, `NORMAL_PER_GROUP`). Sửa rồi chạy lại để tạo zip mới:

```bash
python prepare_data.py --eda-dir /content/drive/MyDrive/HK7-ML-CK/eda --out-dir /content/drive/MyDrive/HK7-ML-CK/DENTEX_crops
```

Lệnh này ghi đè `cls5.zip`, nên báo nhóm trước khi chạy. Thêm `--even-normal` thì tạo bản cũ với tên `cls5_even.zip`, chỉ để so sánh. Đổi mục 7, 8 hoặc 11 làm train/val thay đổi, các mô hình đã train phải train lại. Đổi mục 5 chỉ ảnh hưởng test.

## TV1.4. LeNet-5

| Lớp | Cách tính | Tham số |
|---|---|---|
| Conv1 5×5, 1 → 6 | 5·5·1·6 + 6 | 156 |
| Conv2 5×5, 6 → 16 | 5·5·6·16 + 16 | 2.416 |
| FC1 400 → 120 | 400·120 + 120 | 48.120 |
| FC2 120 → 84 | 120·84 + 84 | 10.164 |
| FC3 84 → 5 | 84·5 + 5 | 425 |
| **Tổng** | | **61.281** (khớp với PyTorch) |

Các thay đổi so với bản gốc được ghi ở đầu `models/lenet.py`.

## TV1.5. Kết quả LeNet đầu tiên (val)

```bash
python train.py --model lenet --task cls5 --data-dir data/cls5 --output-dir outputs/cls5_lenet --epochs 50 --patience 10 --amp
python evaluate.py --ckpt outputs/cls5_lenet/best.pt --data-dir data/cls5 --split val
```

Train trên `cls5` mới. Dừng sớm ở epoch 32, tốt nhất ở epoch 22. **Accuracy 0,552, Macro-F1 0,519.** Chưa chạy test.

| Lớp | Precision | Recall | F1 |
|---|---|---|---|
| Caries | 0,679 | 0,510 | 0,583 |
| Deep Caries | 0,464 | 0,325 | 0,382 |
| Periapical Lesion | 0,186 | 0,667 | 0,291 |
| Impacted | 0,800 | 0,889 | 0,842 |
| Normal | 0,460 | 0,545 | 0,499 |

Confusion matrix (hàng: nhãn đúng, cột: dự đoán):

| | Caries | Deep | Periapical | Impacted | Normal |
|---|---|---|---|---|---|
| Caries | 171 | 17 | 40 | 7 | 100 |
| Deep Caries | 24 | 26 | 11 | 5 | 14 |
| Periapical Lesion | 4 | 4 | 16 | 0 | 0 |
| Impacted | 1 | 2 | 0 | 80 | 7 |
| Normal | 52 | 7 | 19 | 8 | 103 |

So với bản cũ (Macro-F1 0,573 trên val cũ): điểm thấp hơn nhưng đáng tin hơn. Hai tập val có răng Normal khác nhau nên không so thẳng được. Chấm cùng trên val cũ, LeNet cũ chỉ nhận đúng 8,5% răng hàm khoẻ, LeNet mới 62%.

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

### C3. Răng không bệnh
- Vì sao chỉ lấy răng trong ảnh tập (c)?
  - Trả lời:
- Vì sao không tự chẩn đoán bệnh? Giả định và giới hạn của lớp Normal?
  - Trả lời:
- Vì sao chọn trải đều các nhóm răng?
  - Trả lời:

### TV1.1. EDA
- COCO lưu `bbox` thế nào? Khác gì `[x1, y1, x2, y2]`?
  - Trả lời:
- Lớp nào nhiều nhất, ít nhất, chênh bao nhiêu lần? Ảnh hưởng gì tới train và đánh giá?
  - Trả lời:
- Kích thước khung trung bình gợi ý kích thước input bao nhiêu?
  - Trả lời:

### TV1.2. Gộp nhãn
- Gộp hai nguồn nhãn thì phải kiểm tra những gì?
  - Trả lời:

### TV1.3. `prepare_data.py`
- Rò rỉ dữ liệu là gì? Vì sao chia theo crop lại gây rò rỉ?
  - Trả lời:
- Vì sao cần nới rộng khung?
  - Trả lời:
- Vì sao đệm thành vuông rồi mới resize?
  - Trả lời:
- Stratified split là gì, vì sao cần?
  - Trả lời:

### TV1.4. LeNet-5
- LeNet gốc nhận input bao nhiêu? Cho ảnh 224 vào thì vấn đề nằm ở lớp nào, xử lý thế nào?
  - Trả lời:
- Phần lớn tham số nằm ở conv hay FC? Vì sao?
  - Trả lời:
- Dự đoán: LeNet tốt hay kém hơn ResNet trên data này? Vì sao?
  - Trả lời:

### TV1.5. Pipeline
- Lớp nào hay bị nhầm với lớp nào? Có hợp lý về mặt y khoa không?
  - Trả lời:

## Cần ôn
