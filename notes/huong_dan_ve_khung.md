# Hướng dẫn vẽ khung răng "normal"

> Bản nháp của TV3. **[Chèn ảnh]** = chỗ cần thêm ảnh chụp màn hình minh họa.

## Mục đích
Bộ DENTEX chỉ khoanh **răng bệnh**. Để mô hình học được lớp *Normal* (không mắc 4 bệnh), nhóm tự khoanh thêm một số **răng chưa có khung**. Mình **không chẩn đoán**: chỉ cần răng đó chưa có khung bệnh.

## Mỗi ảnh vẽ 4 khung, nhãn `normal`
Chọn trong những răng **chưa có khung `benh`**:
1. một răng cửa
2. một răng nanh hoặc tiền hàm
3. một răng hàm
4. một răng bất kỳ

Cố gắng lấy cả hàm trên lẫn hàm dưới, cả bên trái lẫn bên phải.

**[Chèn ảnh]** một ảnh toàn cảnh đã vẽ đủ 4 khung.

## Khung vẽ thế nào
- Bao **trọn cả thân lẫn chân răng**, từ mặt nhai tới chóp chân răng.
- Khung **ôm sát** răng, cỡ giống các khung `benh` có sẵn; không lấn sang răng bên cạnh quá nhiều.
- Mỗi khung chỉ chứa **một** răng.

**[Chèn ảnh]** khung đúng và khung sai (quá rộng, thiếu chân răng).

## Bỏ qua
- Răng đã có khung `benh`, hoặc khung `normal` chồng lên khung `benh`
- Chỗ răng mất, răng gãy chỉ còn chân
- Răng bị che, chồng lên nhau, hoặc nhìn không rõ chân răng
- Răng đang mọc dở hoặc răng sữa chưa rụng

Không đủ 4 răng hợp lệ thì vẽ ít hơn, không cố vẽ răng xấu.

## Thao tác trên CVAT
1. Mở job của mình (link TV3 gửi).
2. Chọn công cụ **Draw new rectangle**, nhãn `normal`.
3. Kéo chuột quanh răng; chỉnh 4 cạnh cho sát.
4. Đủ khung thì **Ctrl+S** để lưu, sang ảnh tiếp theo.
5. Xong cả job: bấm **Finish the job** (hoặc báo TV3).

Mỗi người khoảng 75 ảnh, khoảng 1 giờ.

## Thắc mắc
Không chắc một răng có nên vẽ không thì **bỏ qua** và ghi lại tên ảnh, gửi lên nhóm.
