# Web demo DENTEX

Trang demo so sánh 4 model phân loại bệnh răng của nhóm: LeNet-5 (TV1), ResNet-18 (TV2), MobileNetV2 (TV3), DenseNet-121 (TV4). Có thêm DenseNet-121 pretrain ImageNet để tham khảo.

## 4 tab

| Tab | Nội dung |
|---|---|
| Chẩn đoán | 3 cách chọn 1 răng của tập test: (1) chọn lớp rồi chọn số ảnh, (2) bấm vào răng trên ảnh X-quang mẫu, (3) tải file lên (kéo thả hoặc chọn file). Cả 5 model cùng dự đoán, kèm xác suất và Grad-CAM. |
| So sánh model | Macro-F1, Accuracy, số tham số, tốc độ; F1 từng lớp; độ chính xác so với kích thước; ma trận nhầm lẫn. Chuyển được giữa test và val. |
| Dataset | Số răng mỗi lớp, cách xử lý, sửa lỗi chọn Normal, crop mẫu. |
| Thử nghiệm | Ablation của từng thành viên, so với bản chính. |

## Chạy nhanh (Windows)

Bấm đúp `CHAY_WEB_DEMO.cmd` ở thư mục gốc dự án (hoặc `web/chay_web.cmd`). Cửa sổ đen sẽ nạp 5 model rồi tự mở trình duyệt ở http://localhost:8000. Đóng cửa sổ đó là tắt web. File tự cài thư viện còn thiếu, và tự chạy `build_assets.py` nếu chưa có `assets/`.

## `assets/` không có trên git

`web/assets/` (~110 MB: trọng số 5 model, ảnh mẫu, `metrics.json`) bị `web/.gitignore` chặn, vì checkpoint đã nằm trên Drive. Muốn chạy web trên máy khác thì cần một trong hai cách:

- Có đủ nguồn (thư mục `Models-…/Models` tải từ Drive, `dental-cls5-normal/cls5.zip`, ảnh gốc DENTEX trong `data/_rawtest/`) rồi chạy `python web/build_assets.py`;
- hoặc chép nguyên thư mục `web/assets/` từ máy đã build.

## Chạy trên máy

```bash
cd web
pip install -r requirements.txt
python build_assets.py               # 1 lần: gom trọng số, số liệu, ảnh mẫu vào assets/
python -m uvicorn app:app --port 8000
```

Mở http://localhost:8000. Chạy trên CPU, không cần GPU: mỗi răng mất khoảng 0,3–0,5 giây cho cả 5 model kèm Grad-CAM.

## Thư mục ảnh test theo lớp

```bash
python web/make_test_folders.py
```

Chép 1.752 ảnh tập test của dataset chuẩn ra `dental-cls5-normal/build/test_by_class/` (33 MB), mỗi lớp một thư mục: `1_Caries`, `2_Deep_Caries`, `3_Periapical_Lesion`, `4_Impacted`, `5_Normal`. Tên file có số thứ tự, vd `012_test_8_10.png`, **trùng với số trên web** ở cách chọn 1. Trong mỗi lớp, ảnh `val_*` (cùng hệ nhãn với train) xếp trước ảnh `test_*`. `danh_sach.csv` ghi lớp, số, tên gốc, số răng.

Tải lên một file lấy từ các thư mục này (hoặc từ `cls5_normal_matched/crops`) thì web tự nhận ra và hiện nhãn thật. Web nhận ra file bằng cách so từng byte với ảnh gốc, nên đổi tên file không đánh lừa được.

Đường dẫn dataset mặc định là `dental-cls5-normal/build/cls5_normal_matched/`, đổi được bằng biến môi trường `DENTEX_CROPS_DIR`. Web kiểm tra SHA-256 của `split.csv` (`e27639a3ea4c…`) để chắc chắn đang đọc bản chuẩn. Không có thư mục này (vd khi chạy Docker) thì web vẫn chạy, chỉ tắt cách chọn 1.

## Chạy bằng Docker

```bash
python web/build_assets.py
docker build -t dentex-demo web
docker run --rm -p 8000:8000 dentex-demo
```

## Nguồn dữ liệu

`build_assets.py` đọc:

- `Models-20261222T101745Z-1-001/Models/`: checkpoint và kết quả nhóm đã up lên Drive. Số liệu test/val lấy từ bảng chấm chung của TV3 (`results/final_test`, `results/compare_all_val`).
- `dental-cls5-normal/cls5.zip`: **bản dataset chuẩn**, giống hệt `cls5.zip` trên Drive (script tự kiểm tra hash `e8f521d0…`). Không dùng `data/cls5` hay `data/_drive/DENTEX_crops`: đó là bản cũ, Normal còn chia đều 4 nhóm răng.
- `data/_rawtest/`: ảnh toàn hàm gốc DENTEX. Ảnh mẫu là 12 ảnh của tập test (phần val chính thức của DENTEX, cùng hệ nhãn với train), các model chưa từng thấy.

Trọng số trong `assets/weights/` chỉ giữ `model_state_dict` (bỏ optimizer), nên 5 model chỉ còn khoảng 110 MB. Code model trong `model_code/models/` chép nguyên từ nhánh `main`.

## Đã kiểm tra

Dự đoán của web trên 78 răng mẫu trùng 78/78 với `predictions.csv` của bảng chấm test chung, xác suất lệch tối đa 0,0001, với cả 5 model.

## Lưu ý

- Model phân loại **từng răng đã cắt**, không đọc được ảnh toàn hàm. Ảnh tải lên phải là crop 1 răng.
- Chỉ phục vụ học tập, không dùng để chẩn đoán thật.
