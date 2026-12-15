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
3. **Lớp Normal có 1.600 răng** (plan ước khoảng 1.200).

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
- Một nửa răng Normal là răng cửa và răng nanh, còn Impacted toàn là răng hàm. Mô hình có thể đoán theo loại răng. Chỉ dùng tỉ lệ rộng/cao của khung đã đạt Macro-F1 0,32 trên val.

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

Dừng sớm ở epoch 29, tốt nhất ở epoch 19. Loss train giảm từ 1,39 xuống 0,84. **Accuracy 0,628, Macro-F1 0,573.** Chưa chạy test.

| Lớp | Precision | Recall | F1 |
|---|---|---|---|
| Caries | 0,704 | 0,633 | 0,667 |
| Deep Caries | 0,333 | 0,350 | 0,341 |
| Periapical Lesion | 0,271 | 0,542 | 0,361 |
| Impacted | 0,854 | 0,911 | 0,882 |
| Normal | 0,614 | 0,614 | 0,614 |

Confusion matrix (hàng: nhãn đúng, cột: dự đoán):

| | Caries | Deep | Periapical | Impacted | Normal |
|---|---|---|---|---|---|
| Caries | 212 | 30 | 25 | 8 | 60 |
| Deep Caries | 31 | 28 | 5 | 5 | 11 |
| Periapical Lesion | 4 | 5 | 13 | 0 | 2 |
| Impacted | 4 | 4 | 0 | 82 | 0 |
| Normal | 50 | 17 | 5 | 1 | 116 |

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
