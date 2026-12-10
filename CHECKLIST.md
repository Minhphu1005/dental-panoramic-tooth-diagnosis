# CHECKLIST: Tuần 1 (ngày 1–7)

> Tuần 2 và 3 sẽ soạn sau buổi vấn đáp thử #1 (ngày 7), dựa trên tiến độ thật.

## Cách dùng

Mỗi mục gồm 3 phần:
- **Làm:** việc cụ thể.
- **Done khi:** cách tự kiểm tra là xong, không cần hỏi ai.
- **Phải hiểu:** câu hỏi phải trả lời được **bằng lời của mình**, ghi vào `notes/TVx.md`. Thầy sẽ hỏi đúng kiểu này.

Quy tắc:
1. Chỉ tick `[x]` khi **đủ cả hai**: đạt "Done khi" **và** đã trả lời "Phải hiểu" trong notes.
2. Tự viết code hay để AI viết rồi đọc hiểu đều được. Nhưng nếu không giải thích được một dòng code thì chưa tính là xong.
3. Câu trả lời trong notes **không chép nguyên văn** từ AI hay tài liệu. Đọc xong, đóng lại, rồi tự viết.
4. Kẹt quá 1 tiếng thì hỏi nhóm hoặc hỏi Claude, đừng ngồi im.

---

## PHẦN CHUNG (cả 4 người)

### [ ] C1. Setup tài khoản và công cụ (ngày 1)
- **Làm:** nhận lời mời repo GitHub (TV2 gửi), clone về, tạo nhánh riêng `tv1`/`tv2`/`tv3`/`tv4`. Tạo shortcut thư mục Drive chung (TV3 chia sẻ) vào "My Drive". Mở `colab_run.ipynb` trên Colab, chạy thử cell mount Drive.
- **Done khi:** đẩy (push) được một commit nhỏ lên nhánh của mình (ví dụ tạo `notes/TVx.md`); Colab thấy được thư mục Drive chung.
- **Phải hiểu:**
  - Branch là gì? Vì sao mỗi người một nhánh rồi gộp qua Pull Request?
  - Vì sao không commit data và checkpoint lên GitHub?

### [ ] C2. Nền tảng CNN (ngày 1, buổi chiều. Học chung, mỗi người tự ghi notes)
- **Làm:** đọc [CS231n: Convolutional Networks](https://cs231n.github.io/convolutional-networks/) và [d2l.ai chương 7](https://d2l.ai/chapter_convolutional-neural-networks/index.html).
- **Done khi:** tự tính tay được ví dụ: input 224×224×1, conv 7×7, 64 filter, stride 2, padding 3 → kích thước output và số tham số (đáp án: 112×112×64; 3.136 trọng số, cộng 64 bias nếu có bias).
- **Phải hiểu:**
  - Công thức kích thước output của conv: `(W − K + 2P) / S + 1`. Từng ký hiệu nghĩa là gì?
  - Số tham số một lớp conv: `K × K × C_in × C_out (+ C_out bias)`. Vì sao conv ít tham số hơn fully connected nhiều?
  - Pooling dùng để làm gì? ReLU dùng để làm gì? Bỏ hàm kích hoạt đi thì chuyện gì xảy ra?
  - Softmax + cross-entropy: mô hình xuất ra gì, loss đo cái gì?
  - Một vòng train gồm 4 bước gì (forward → loss → backward → step)? Mỗi bước làm gì?
  - Overfitting là gì? Train / val / test khác nhau thế nào, vì sao test chỉ được dùng một lần?

### [ ] C3. Vẽ khung răng không bệnh (ngày 2–3)
- **Làm:** theo hướng dẫn của TV3, vẽ khung cho ~75 ảnh được phân công, mỗi ảnh khoảng 4 răng **chưa có khung**: 1 răng cửa, 1 răng nanh hoặc tiền hàm, 1 răng hàm, 1 răng bất kỳ. Khung bao trọn cả thân lẫn chân răng, giống kiểu khung có sẵn.
- **Done khi:** đủ 75 ảnh trên tool gán nhãn, mỗi ảnh có 4 khung lớp `normal`.
- **Phải hiểu:**
  - Vì sao chỉ lấy răng **trong ảnh tập (c)** chứ không lấy từ tập (b)?
  - Vì sao mình **không tự chẩn đoán** bệnh? Giả định của lớp này là gì, và giới hạn của nó là gì?
  - Vì sao chọn trải đều các nhóm răng mà không chọn ngẫu nhiên?

### [ ] C4. Đọc paper mô hình của mình (ngày 2–3)
- **Làm:** đọc paper và bài giảng của mô hình mình phụ trách (link ở phần từng TV). Ghi lại: bài toán paper giải quyết, ý tưởng chính, hình kiến trúc.
- **Done khi:** vẽ lại được sơ đồ kiến trúc trên giấy mà không nhìn tài liệu.
- **Phải hiểu:** xem mục "Phải hiểu" của mô hình mình ở phần riêng.

### [ ] C5. Dạy lại #1 + Vấn đáp thử #1 (ngày 7)
- **Làm:** mỗi người trình bày 10 phút phần mình (chủ đề ở cuối file). Sau đó vấn đáp thử: mở Claude Code trong repo, gõ *"vấn đáp thử tuần 1 cho TVx"*.
- **Done khi:** trả lời được ≥ 80% câu hỏi. Câu nào chưa được thì ghi vào `notes/TVx.md` mục "Cần ôn".
- **Phải hiểu:** phải trả lời được câu cơ bản về **phần của 3 người kia**, vì thầy hỏi chéo.

---

## TV1: Data + LeNet-5

### [ ] TV1.1. Tải data và EDA (ngày 1)
- **Làm:** trên Colab, tải `training_data.zip`, `validation_data.zip`, `test_data.zip`, `validation_triple.json` từ HuggingFace `ibrahimhamamci/DENTEX` rồi giải nén. Mở file JSON nhãn, xem cấu trúc. Thống kê: số ảnh mỗi tập, số khung mỗi lớp bệnh, kích thước ảnh, kích thước khung (rộng × cao).
- **Done khi:** có bảng số liệu trên trong `notes/TV1.md`. Xác nhận được: định dạng JSON (COCO?), ý nghĩa `category_id_1/2/3`, tập (b) và (c) có ảnh trùng nhau không (so tên file hoặc hash). **Báo cả nhóm kết quả kiểm tra trùng ảnh**, vì nó quyết định C3 có cần làm không.
- **Phải hiểu:**
  - Định dạng COCO lưu `bbox` thế nào (`[x, y, w, h]`)? Khác gì `[x1, y1, x2, y2]`?
  - Lớp nào nhiều nhất, ít nhất, chênh bao nhiêu lần? Lệch lớp như vậy ảnh hưởng gì tới việc train và tới cách đánh giá?
  - Kích thước khung trung bình là bao nhiêu? Con số đó gợi ý kích thước input nên là bao nhiêu?

### [ ] TV1.2. Gộp nhãn "không bệnh" (ngày 3)
- **Làm:** xuất nhãn của cả nhóm từ tool (COCO), gộp với nhãn bệnh của tập (c).
- **Done khi:** có một file nhãn chung; đếm được tổng số khung lớp `normal` (~1.200); vẽ thử khung lên 3 ảnh ngẫu nhiên, thấy khung khớp răng.
- **Phải hiểu:** khi gộp hai nguồn nhãn thì phải kiểm tra những gì (khung trùng nhau, sai tên ảnh, sai hệ tọa độ)?

### [ ] TV1.3. `prepare_data.py` → `cls5/` (ngày 3–4, mốc ngày 4)
- **Làm:** cắt từng răng theo khung, nới rộng 10–20%, đệm thành hình vuông, resize về kích thước nhóm chốt (mặc định 224), lưu ảnh xám PNG. Chia tập **theo ảnh panoramic**: train chính thức → train/val 85/15, stratified; val + test chính thức → test. Ghi một file `split.csv` (đường dẫn crop, nhãn, ảnh gốc, tập). Nén lại và đưa lên Drive `DENTEX_crops/cls5/`.
- **Done khi:**
  - Chạy lại script thì ra **đúng** kết quả cũ (cố định seed).
  - Kiểm tra bằng code: **không có ảnh gốc nào** xuất hiện ở hai tập khác nhau.
  - In ra số crop mỗi lớp ở mỗi tập; xem 20 crop ngẫu nhiên thấy đúng là răng.
- **Phải hiểu:**
  - **Rò rỉ dữ liệu** là gì? Vì sao chia theo crop lại gây rò rỉ? (Câu thầy rất hay hỏi.)
  - Vì sao cần nới rộng khung (tổn thương quanh chóp nằm ở đâu)?
  - Vì sao đệm thành vuông rồi mới resize mà không resize thẳng?
  - Stratified split là gì, vì sao cần?

### [ ] TV1.4. `models/lenet.py` (ngày 5)
- **Đọc:** [d2l.ai: LeNet](https://d2l.ai/chapter_convolutional-neural-networks/lenet.html), paper LeCun et al. 1998 *"Gradient-Based Learning Applied to Document Recognition"* (đọc phần mô tả LeNet-5).
- **Làm:** viết LeNet-5 theo đúng tinh thần gốc (conv 5×5 → pool → conv 5×5 → pool → 3 lớp FC), chỉnh lại cho input 1×224×224 và 5 lớp output. Ghi rõ trong code mình đã thay đổi gì so với bản gốc và vì sao.
- **Done khi:** `model(torch.randn(8, 1, 224, 224)).shape == (8, 5)`; số tham số tính tay (ghi trong notes) **khớp** với `sum(p.numel() for p in model.parameters())`.
- **Phải hiểu:**
  - LeNet gốc nhận input bao nhiêu? Cho ảnh 224 vào thì vấn đề nằm ở lớp nào (gợi ý: lớp FC đầu tiên phình to)? Bạn đã xử lý thế nào?
  - Phần lớn tham số của LeNet nằm ở conv hay FC? Vì sao?
  - Dự đoán: LeNet sẽ tốt hay kém hơn ResNet trên data này? Vì sao? (Ghi lại để tuần sau đối chiếu với kết quả thật.)

### [ ] TV1.5. Chạy trọn pipeline với LeNet (ngày 6–7)
- **Làm:** dùng `train.py` của TV2 train LeNet vài epoch trên `cls5/`, rồi chạy `evaluate.py` của TV3.
- **Done khi:** có checkpoint trên Drive, có đường cong loss, có confusion matrix trên val. Loss train giảm.
- **Phải hiểu:** đọc confusion matrix đầu tiên: lớp nào hay bị nhầm với lớp nào? Có hợp lý về mặt y khoa không?

---

## TV2: Repo + `train.py` + ResNet-18

### [ ] TV2.1. Tạo repo và notebook Colab (ngày 1)
- **Làm:** tạo repo GitHub đúng cấu trúc trong PLAN.md (mục 3). Thêm `.gitignore` (bỏ `data/`, `outputs/`, `*.pt`, `*.zip`), `requirements.txt`, `README.md` (cách chạy), copy `PLAN.md`, `CHECKLIST.md`, `.claude/`. Mời 3 người. Làm `colab_run.ipynb`: mount Drive → clone repo → `pip install -r requirements.txt` → copy và giải nén data vào `/content` → chạy `train.py`.
- **Done khi:** 3 người còn lại clone được, chạy được notebook tới bước mount Drive.
- **Phải hiểu:** vì sao copy data từ Drive vào `/content` trước khi train (tốc độ đọc file)?

### [ ] TV2.2. `models/resnet.py` (ngày 3–4)
- **Đọc:** paper He et al. 2015 *"Deep Residual Learning for Image Recognition"* ([arXiv 1512.03385](https://arxiv.org/abs/1512.03385)), [d2l.ai: ResNet](https://d2l.ai/chapter_convolutional-modern/resnet.html).
- **Làm:** viết `BasicBlock` và `ResNet18` (conv 7×7 stride 2 → maxpool → 4 stage × 2 block, số kênh 64/128/256/512 → global avg pool → FC), input 1 kênh, 5 lớp. Có tham số để **tắt skip connection** (dùng cho ablation tuần 2).
- **Done khi:** output shape `(8, 5)` với input `(8, 1, 224, 224)`; số tham số **= 11.172.805** (đúng nếu theo thiết kế chuẩn; chỉ trong test mới được so với `torchvision.models.resnet18`).
- **Phải hiểu:**
  - Vấn đề "mạng sâu hơn lại train kém hơn" (degradation) là gì? Skip connection giải quyết nó thế nào?
  - Vì sao học phần dư `F(x) = H(x) − x` lại dễ hơn học thẳng `H(x)`?
  - Khi số kênh hoặc kích thước thay đổi giữa các stage thì nhánh shortcut làm gì (conv 1×1 stride 2)?
  - BatchNorm làm gì? Ở chế độ `train()` và `eval()` nó khác nhau thế nào?
  - Global average pooling thay cho FC lớn có lợi gì?

### [ ] TV2.3. `train.py` (ngày 4–5, mốc ngày 5)
- **Làm:** một file, chạy được `python train.py --model resnet18 --task cls5`. Gồm: Dataset đọc `split.csv`, augmentation cho tập train (lật ngang, xoay ±10°, chỉnh sáng/tương phản), loss CrossEntropy có **class weight**, optimizer AdamW, LR scheduler (cosine), mỗi epoch đánh giá **Macro-F1 trên val**, lưu checkpoint tốt nhất và checkpoint cuối lên Drive, early stopping, cố định seed, log ra CSV.
- **Done khi:**
  - **Test overfit:** train trên 32 mẫu cố định trong ~100 bước thì loss giảm gần 0. Không làm được tức là có bug.
  - Chạy được với data giả (tensor ngẫu nhiên) trước khi có `cls5/`, rồi chạy được với `cls5/` thật.
- **Phải hiểu:**
  - Giải thích từng dòng của một vòng train: `zero_grad`, `forward`, `loss`, `backward`, `step`. Quên `zero_grad` thì sao?
  - Class weight tính thế nào, vì sao cần với data lệch lớp?
  - Vì sao augmentation chỉ áp cho train, không áp cho val/test?
  - `model.train()` và `model.eval()` khác nhau ở đâu (Dropout, BatchNorm)? Vì sao đánh giá phải dùng `torch.no_grad()`?
  - Vì sao chọn checkpoint theo **Macro-F1** mà không theo accuracy?
  - Early stopping chống được gì?

### [ ] TV2.4. Hỗ trợ pipeline (ngày 6–7)
- **Làm:** thêm `--resume` (train tiếp khi Colab ngắt) và `--init-from` (nạp trọng số để fine-tune, TV4 cần). Sửa lỗi khi TV1 chạy LeNet.
- **Done khi:** dừng train giữa chừng, chạy lại với `--resume` thì tiếp tục đúng epoch, đúng LR.
- **Phải hiểu:** checkpoint phải lưu những gì để resume cho đúng (model, optimizer, scheduler, epoch)? Vì sao không chỉ lưu model?

---

## TV3: Drive + gán nhãn + `evaluate.py` + MobileNetV2

### [ ] TV3.1. Drive chung + project gán nhãn (ngày 1)
- **Làm:** tạo thư mục Drive `HK7-ML-CK/` (gồm `DENTEX_crops/`, `checkpoints/`, `results/`), chia quyền sửa cho cả nhóm. Tạo project gán nhãn trên CVAT (app.cvat.ai) hoặc Roboflow. **Lưu ý:** Roboflow bản miễn phí để project công khai. Upload ảnh tập (c) (chỉ phần train chính thức), chia mỗi người ~75 ảnh. Viết hướng dẫn 1 trang có ảnh minh họa: chọn răng nào, vẽ khung bao tới đâu, bỏ qua răng nào (răng mất, răng bị che khuất).
- **Done khi:** 3 người còn lại vào được tool, thấy đúng phần ảnh của mình, đọc hướng dẫn xong vẽ thử 1 ảnh đúng.
- **Phải hiểu:** vì sao phải có **hướng dẫn chung** khi nhiều người cùng gán nhãn (độ nhất quán giữa người gán)?

### [ ] TV3.2. `models/mobilenet.py` (ngày 3–4)
- **Đọc:** paper Sandler et al. 2018 *"MobileNetV2: Inverted Residuals and Linear Bottlenecks"* ([arXiv 1801.04381](https://arxiv.org/abs/1801.04381)), đọc thêm phần depthwise separable conv của MobileNetV1 ([arXiv 1704.04861](https://arxiv.org/abs/1704.04861)).
- **Làm:** viết `InvertedResidual` (expand 1×1 → depthwise 3×3 → project 1×1 tuyến tính, skip khi stride 1 và số kênh vào = ra) và `MobileNetV2` theo bảng cấu hình trong paper (Table 2), có tham số `width_mult`. Input 1 kênh, 5 lớp.
- **Done khi:** output shape `(8, 5)`; với `width_mult=1.0` số tham số **= 2.229.701** (chỉ trong test mới so với `torchvision.models.mobilenet_v2`).
- **Phải hiểu:**
  - Depthwise separable conv là gì? Tự tính: conv thường 3×3, 64 → 128 kênh, tốn bao nhiêu tham số? Bản depthwise + pointwise tốn bao nhiêu? Giảm bao nhiêu lần?
  - "Inverted" residual ngược với residual của ResNet ở chỗ nào (hẹp → rộng → hẹp)?
  - Vì sao lớp project cuối **không** dùng ReLU (linear bottleneck)?
  - ReLU6 là gì, vì sao dùng?
  - `width_mult` làm gì? Giảm còn 0.5 thì số tham số giảm khoảng bao nhiêu?

### [ ] TV3.3. `evaluate.py` (ngày 5)
- **Làm:** nhận checkpoint + tập dữ liệu, xuất ra: accuracy, Macro-F1, precision/recall/F1 từng lớp, confusion matrix (lưu ảnh), số tham số, thời gian suy luận trung bình mỗi ảnh. Lưu kết quả thành JSON/CSV vào `results/` để cuối kỳ gộp bảng. Dùng `sklearn.metrics` được.
- **Done khi:** chạy với dự đoán giả mà mình **đã tính tay trước** (ví dụ 10 mẫu, 3 lớp), kết quả khớp với số tính tay.
- **Phải hiểu:**
  - Precision, recall, F1 tính thế nào? Cho ví dụ từ confusion matrix.
  - Macro-F1 khác micro-F1 và weighted-F1 ra sao? Vì sao data lệch lớp thì chọn **macro**?
  - Một mô hình luôn đoán lớp đông nhất sẽ có accuracy cao mà Macro-F1 thấp. Tự tạo ví dụ chứng minh.
  - Trong chẩn đoán y tế, recall của lớp bệnh quan trọng hơn hay precision? Vì sao?
  - Đo thời gian suy luận trên GPU thì phải chú ý gì (warm-up, `torch.cuda.synchronize()`)?

### [ ] TV3.4. Đánh giá kết quả đầu tiên (ngày 6–7)
- **Làm:** chạy `evaluate.py` trên checkpoint LeNet của TV1, sửa lỗi nếu có.
- **Done khi:** có file kết quả LeNet trong `results/`, kèm ảnh confusion matrix.
- **Phải hiểu:** đọc cùng TV1: kết quả có hợp lý không, chỗ nào đáng ngờ?

---

## TV4: Transfer learning (ResNet pretrained + T3)

### [ ] TV4.1. Tìm hiểu transfer learning (ngày 1–3)
- **Đọc:** [PyTorch tutorial: Transfer Learning](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html), paper Yosinski et al. 2014 *"How transferable are features in deep neural networks?"* ([arXiv 1411.1792](https://arxiv.org/abs/1411.1792)). Đọc cả paper ResNet (TV4 dùng ResNet-18 của TV2 nên phải hiểu nó).
- **Done khi:** ghi xong notes trả lời các câu dưới.
- **Phải hiểu:**
  - Transfer learning là gì? Các lớp đầu và các lớp cuối của CNN học loại feature khác nhau thế nào?
  - Fine-tune toàn bộ mạng khác **feature extraction** (đóng băng backbone, chỉ train FC) ra sao? Khi nào dùng cách nào?
  - Vì sao fine-tune thường dùng learning rate **nhỏ hơn** train từ đầu?
  - ImageNet là ảnh màu tự nhiên, còn mình là X-quang xám. Pretrain ImageNet có còn giúp được không? Dự đoán và giải thích (để đối chiếu với kết quả thật).

### [ ] TV4.2. Chạy thử ResNet-18 pretrained (ngày 3–4)
- **Làm:** nạp `torchvision.models.resnet18(weights="IMAGENET1K_V1")`, thay FC bằng 5 lớp output. Ảnh xám → lặp thành 3 kênh, chuẩn hóa theo mean/std của ImageNet. Chạy forward trên vài crop mẫu.
- **Done khi:** output shape `(N, 5)`; ghi trong notes đúng các giá trị mean/std ImageNet và lý do dùng chúng. Chuẩn bị sẵn để `train.py` có `--pretrained`. Thêm qua PR cho TV2, hoặc nhờ TV2 thêm.
- **Phải hiểu:**
  - Vì sao phải chuẩn hóa đúng như lúc mô hình được pretrain?
  - Vì sao lặp kênh xám thành 3 thay vì sửa conv1 thành 1 kênh? (Sửa conv1 thì mất trọng số pretrain của lớp đó.)

### [ ] TV4.3. Data T3 `tooth4/` (ngày 5)
- **Làm:** thêm `--task tooth` vào `prepare_data.py` (tạo PR cho TV1 review): cắt răng từ tập (b), gom số răng thành 4 nhóm: **cửa (1–2), nanh (3), tiền hàm (4–5), hàm (6–8)**. Chia tập theo ảnh. Đưa lên Drive `DENTEX_crops/tooth4/`.
- **Done khi:**
  - Kiểm tra lại cách đọc `category_id_2` ra đúng số răng (có thể bắt đầu từ 0). Xem 5 crop mỗi nhóm thấy đúng loại răng.
  - In số crop mỗi nhóm.
  - Nếu tập (b) trùng ảnh với tập test của bài chính thì **loại các ảnh đó** khỏi T3.
- **Phải hiểu:**
  - Vì sao gom 4 nhóm thay vì 8 số răng?
  - Vì sao ảnh trùng với tập test bài chính phải bị loại khỏi pretrain (rò rỉ dữ liệu qua pretrain)?
  - Vì sao hy vọng pretrain trên T3 giúp bài chính: hai bài chia sẻ những feature gì?

### [ ] TV4.4. Chạy thử T3 (ngày 6–7)
- **Làm:** `python train.py --model resnet18 --task tooth4` vài epoch.
- **Done khi:** loss giảm, accuracy trên val vượt xa mức đoán ngẫu nhiên (25%); checkpoint đã lưu lên Drive để tuần 2 fine-tune.
- **Phải hiểu:** khi fine-tune từ checkpoint T3 sang bài 5 lớp thì lớp nào giữ lại, lớp nào phải thay? Vì sao?

---

## MỐC CUỐI TUẦN 1 (ngày 7)

- [ ] `cls5/` và `tooth4/` có trên Drive, kèm `split.csv` và bảng thống kê
- [ ] 3 mô hình tự viết đạt test shape + số tham số
- [ ] `train.py` qua test overfit; `--resume` hoạt động
- [ ] LeNet đã train trọn pipeline, có confusion matrix
- [ ] ResNet pretrained chạy được qua `train.py --pretrained`
- [ ] 4 file `notes/TVx.md` đã trả lời hết "Phải hiểu" của tuần 1

### Chủ đề dạy lại #1 (mỗi người 10 phút)
| | Chủ đề |
|---|---|
| TV1 | Data DENTEX, thống kê lớp, cách cắt răng và chia tập chống rò rỉ, kiến trúc LeNet |
| TV2 | Vòng lặp train từng bước, class weight, kiến trúc ResNet và skip connection |
| TV3 | Các metric (vì sao Macro-F1), cách đọc confusion matrix, kiến trúc MobileNetV2 và depthwise conv |
| TV4 | Transfer learning, cách dùng mô hình pretrained, ý tưởng pretrain bằng T3 |
