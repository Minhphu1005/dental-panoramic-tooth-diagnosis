# PLAN v2: Đồ án cuối kỳ Học máy & Ứng dụng (DENTEX)

> Bản đã cập nhật theo các quyết định của nhóm. **[MỞ]** = chưa chốt.

## 0. Các quyết định đã chốt

| Mục | Quyết định |
|---|---|
| Đề tài | Phân loại bệnh lý răng trên ảnh X-quang toàn cảnh (DENTEX), so sánh các kiến trúc CNN |
| Framework | PyTorch. Tự dựng kiến trúc, tự viết vòng lặp train, khởi tạo ngẫu nhiên, train từ đầu (mức A) |
| Mô hình | **3 tự viết** (LeNet-5, ResNet-18, MobileNetV2) **+ 1 đối chiếu** (ResNet-18 pretrained ImageNet, gọi thư viện) |
| Bài chính | **5 lớp**: Caries, Deep Caries, Periapical Lesion, Impacted, **Không mắc 4 bệnh** |
| Bài phụ T3 | Phân loại **4 nhóm răng** (cửa / nanh / tiền hàm / hàm), dùng để **pretrain → fine-tune** sang bài chính |
| Thời gian | 3 tuần, full-time |
| Train | Google Colab; data + checkpoint để trên Google Drive chung |
| Code | GitHub, mỗi người một nhánh, gộp qua Pull Request |
| Checklist | `CHECKLIST.md` trong repo + `notes/TVx.md` (câu trả lời "phải hiểu" của từng người) |
| Báo cáo | Google Docs → xuất Word/PDF |
| Cách viết code | Tuỳ từng người: tự viết rồi AI review, hoặc AI viết rồi người đọc hiểu. Dù cách nào cũng phải qua mục "Phải hiểu" trong checklist |

## 1. Dữ liệu

- **Nguồn:** HuggingFace `ibrahimhamamci/DENTEX`, license CC BY-NC-SA 4.0 (phải trích dẫn arXiv 2305.19112).
- **Tập (c)**, có nhãn bệnh: 705 ảnh train + 50 val + 250 test (val/test đã có nhãn). Chỉ răng bệnh mới có khung.
- **Tập (b)**, có số răng: 634 ảnh. Dùng cho T3.
- **Lớp "Không mắc 4 bệnh":** lấy những răng **không có khung** trong ảnh tập (c), cả nhóm tự vẽ khung (không tự chẩn đoán bệnh). Khoảng 4 răng/ảnh, trải đều các nhóm răng, tổng khoảng 1.200 khung, **chia đều 4 người** (~300 khung/người, ~1 giờ). Dùng Roboflow hoặc CVAT, xuất COCO.
  - Nếu ảnh tập (b) trùng ảnh tập (c) thì đã có khung mọi răng, khỏi vẽ. Kiểm tra việc này ngay ngày 1.
  - Trong báo cáo ghi rõ giả định: "không có khung trong tập (c) = không mắc 4 bệnh". Răng có thể vẫn có miếng trám hoặc đã điều trị.
- **Chia tập:** chia **theo ảnh panoramic**, không theo từng crop, để tránh rò rỉ dữ liệu. Train chính thức → train/val ~85/15, stratified. Val + test chính thức (300 ảnh) → **test cuối, chỉ chạy một lần**.
- **[CẦN XÁC NHẬN khi tải]** cấu trúc JSON (đoán: kiểu COCO với `category_id_1/2/3`), kích thước ảnh, số khung mỗi lớp.

### Luồng data (1 người xử lý, cả nhóm dùng chung)

```
HuggingFace (11 GB) ──TV1 tải thẳng trên Colab──► prepare_data.py ──► Drive: DENTEX_crops/
                                                                       ├── cls5/   (TV1: bài chính 5 lớp)
                                                                       └── tooth4/ (TV4: T3)
Cả nhóm: Colab mount Drive → train.py → checkpoint + log lưu lại lên Drive
```
- Tải thẳng trên Colab, không cần tải 11 GB về máy cá nhân. Ảnh crop sau xử lý ước khoảng vài trăm MB.
- Khi train nên copy file zip crop từ Drive vào `/content` để đọc nhanh hơn.

## 2. Mô hình và quy tắc so sánh công bằng

| Mô hình | Ai | Ý tưởng chính cần hiểu |
|---|---|---|
| LeNet-5 (chỉnh lại theo kích thước input) | TV1 | Conv / pool / FC cơ bản; vì sao mạng nông chưa đủ |
| ResNet-18 | TV2 | Residual block, skip connection, BatchNorm |
| MobileNetV2 | TV3 | Depthwise separable conv, inverted residual, linear bottleneck |
| ResNet-18 pretrained ImageNet | TV4 | Transfer learning: ảnh xám → lặp thành 3 kênh, fine-tune |
| ResNet-18 pretrain T3 → fine-tune 5 lớp | TV4 | Pretrain trên chính dữ liệu răng so với pretrain trên ImageNet |

**Công bằng:** cùng cách chia tập, cùng kích thước input (đề xuất 224×224; chốt sau EDA dựa trên kích thước khung), cùng augmentation, cùng số epoch tối đa + early stopping theo **Macro-F1 trên val**, cùng seed.

**Đánh giá:** Accuracy, Macro-F1 (chỉ số chính), precision/recall từng lớp, confusion matrix, số tham số, thời gian suy luận mỗi ảnh, đường cong loss, Grad-CAM.

**Ablation:** mỗi người làm 1 thí nghiệm trên mô hình của mình, để ai cũng có phần phân tích riêng:
- TV1: có / không CLAHE, hoặc độ rộng ngữ cảnh khi cắt răng
- TV2: có / không class weight; bỏ skip connection
- TV3: width multiplier (1.0 vs 0.5); có / không augmentation
- TV4: từ đầu vs pretrain T3 vs pretrain ImageNet (đây chính là phần chính của TV4)

## 3. Cấu trúc repo (1 file/mô hình, mỗi người sở hữu file riêng để không bị conflict)

```
HK7-ML-CK/
├── prepare_data.py      # TV1 (TV4 thêm --task tooth qua PR)
├── models/
│   ├── lenet.py         # TV1
│   ├── resnet.py        # TV2
│   └── mobilenet.py     # TV3
├── train.py             # TV2: python train.py --model resnet18 --task cls5 [--init-from ckpt] [--pretrained]
├── evaluate.py          # TV3: metric, confusion matrix, Grad-CAM, đếm tham số
├── colab_run.ipynb      # notebook mẫu: mount Drive → clone repo → chạy lệnh
├── CHECKLIST.md
├── notes/TV1.md … TV4.md
├── .claude/skills/karpathy-guidelines/   # nguyên tắc code gọn cho Claude Code (đã cài)
├── PLAN.md  README.md  requirements.txt  .gitignore (bỏ data/, outputs/)
```
Thêm tính năng vào file của người khác (ví dụ TV4 cần `--init-from` trong `train.py`) thì tạo PR, chủ file review.

## 4. Chia việc

| | Phần dùng chung | Mô hình | Ablation | Phần báo cáo |
|---|---|---|---|---|
| **TV1** | Tải data, EDA, `prepare_data.py` (5 lớp), gộp nhãn "không bệnh", đưa lên Drive | LeNet-5 | CLAHE / ngữ cảnh khi cắt | Dataset & tiền xử lý |
| **TV2** | Tạo repo + `colab_run.ipynb`; `train.py` (vòng lặp, loss có class weight, optimizer, scheduler, early stopping, lưu/nạp checkpoint) | ResNet-18 | class weight / bỏ skip | Phương pháp: CNN, residual, cách train |
| **TV3** | Drive chung + project gán nhãn; `evaluate.py` (metric, confusion matrix, tham số / tốc độ, Grad-CAM) | MobileNetV2 | width / augmentation | Thực nghiệm & kết quả |
| **TV4** | Data T3 (`--task tooth`), ResNet pretrained, pretrain T3 → fine-tune | (dùng ResNet-18 của TV2) | so sánh 3 cách khởi tạo | Transfer learning, nhận xét tổng hợp, slide |

Cả nhóm: vẽ khung răng không bệnh (~1 giờ/người), dạy lại cho nhau, vấn đáp thử, viết báo cáo phần mình.

**Phụ thuộc:** data của TV1 (mục tiêu ngày 4) và `train.py` của TV2 (mục tiêu ngày 5) chặn mọi người. Trong lúc chờ, mỗi người code kiến trúc của mình và test bằng tensor ngẫu nhiên. TV4 cần ResNet-18 của TV2 chạy được trước ngày 8.

## 5. Lộ trình 21 ngày

**Việc cả nhóm cùng làm** (ngoài phần riêng ở bảng dưới):
- Ngày 1 (chiều): học chung nền tảng CNN (conv, pooling, loss, backprop, optimizer).
- Ngày 2–3: mỗi người vẽ khung răng không bệnh cho ~75 ảnh (~1 giờ) và đọc paper mô hình của mình.
- Ngày 7 và 14: **dạy lại** (mỗi người trình bày phần mình 10 phút) + **vấn đáp thử**.
- Ngày 21: vấn đáp thử toàn bộ, chốt nộp.

| Ngày | TV1 | TV2 | TV3 | TV4 |
|---|---|---|---|---|
| 1 | Tải DENTEX trên Colab, giải nén, đọc JSON; đếm số ảnh và số khung mỗi lớp; kiểm tra (b)/(c) có trùng ảnh | Tạo repo GitHub (thư mục, `.gitignore`, `README`, `requirements.txt`), mời cả nhóm; làm `colab_run.ipynb` mẫu (mount Drive, clone repo, chạy lệnh) | Tạo thư mục Drive chung + phân quyền; tạo project gán nhãn (Roboflow/CVAT); viết hướng dẫn vẽ khung (chọn răng nào, vẽ khung thế nào) | Xem nhãn tập (b) cùng TV1; tìm hiểu cách nạp ResNet-18 pretrained của torchvision; đọc về transfer learning |
| 2–3 | Vẽ khung (~75 ảnh); ngày 3 xuất và gộp nhãn của cả nhóm | Vẽ khung (~75 ảnh); đọc paper ResNet | Vẽ khung (~75 ảnh); đọc paper MobileNetV2 | Vẽ khung (~75 ảnh); đọc paper/bài về fine-tune |
| 3–4 | `prepare_data.py`: cắt răng, chia tập theo ảnh, resize → `cls5/` lên Drive (**mốc ngày 4**) | `models/resnet.py` (test shape bằng tensor ngẫu nhiên) | `models/mobilenet.py` (test shape) | Chạy thử ResNet-18 pretrained với ảnh xám (lặp thành 3 kênh) trên vài ảnh mẫu |
| 5 | `models/lenet.py` (test shape) | `train.py`: vòng lặp train, class weight, early stopping, lưu checkpoint (**mốc ngày 5**) | `evaluate.py`: metric, confusion matrix, đếm tham số và tốc độ (test với dự đoán giả) | Thêm `--task tooth` vào `prepare_data.py` (PR cho TV1) → `tooth4/` lên Drive |
| 6–7 | Chạy trọn pipeline với LeNet; sửa lỗi data nếu có | Hỗ trợ chạy pipeline; thêm `--resume`, `--init-from` vào `train.py` | Chạy `evaluate.py` trên kết quả LeNet đầu tiên; sửa lỗi | Kiểm tra `tooth4/`; chạy thử vài epoch T3 |
| 8–11 | Train + chỉnh LeNet; làm hình EDA cho báo cáo (phân bố lớp, ví dụ crop) | Train + chỉnh ResNet-18 (lr, weight decay, class weight) | Train + chỉnh MobileNetV2; viết Grad-CAM | Pretrain ResNet-18 trên T3 → fine-tune 5 lớp; train ResNet-18 pretrained ImageNet |
| 12–14 | Ablation: CLAHE / độ rộng ngữ cảnh khi cắt | Ablation: class weight / bỏ skip connection | Ablation: width multiplier / augmentation; chạy Grad-CAM cho cả 4 mô hình | So sánh 3 cách khởi tạo (từ đầu / T3 / ImageNet), viết phân tích |
| 15–16 | Chạy test cuối LeNet (**một lần**); rà lại để chắc không rò rỉ data | Chạy test cuối ResNet-18 | Chạy test cuối MobileNetV2; **tổng hợp bảng so sánh chung + biểu đồ** | Chạy test cuối 2 bản ResNet của mình |
| 17–20 | Báo cáo: Dataset & tiền xử lý + Mở đầu + Tài liệu tham khảo | Báo cáo: Phương pháp (CNN, residual, cách train) + định dạng, ghép file | Báo cáo: Thực nghiệm & kết quả | Báo cáo: Transfer learning + Nhận xét, kết luận; **làm slide** |

## 6. Rủi ro

| Rủi ro | Xử lý |
|---|---|
| Colab ngắt giữa chừng | Lưu checkpoint lên Drive mỗi epoch, có `--resume` |
| Mô hình sâu bị overfit vì data ít | Augmentation, weight decay, early stopping. Hiện tượng này cũng là điểm để nhận xét |
| Lệch lớp | Class weight + Macro-F1 + báo cáo từng lớp |
| Caries và Deep Caries dễ nhầm | Phân tích confusion matrix + Grad-CAM |
| Data hoặc `train.py` trễ → cả nhóm bị chặn | Mốc ngày 4 và 5; ai xong việc sớm thì hỗ trợ |

## 7. Còn mở

- **[MỞ]** Ai nhận TV1–TV4 (nhóm tự phân).
- **[MỞ]** Kích thước input cuối cùng: chốt sau EDA.
