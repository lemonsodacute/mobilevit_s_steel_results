# MobileViT-S V6 · Macro-F1 trên bốn tập đánh giá

[Notebook xem kết quả](10_Results_MobileViT_S_V6.ipynb) · [Báo cáo HTML](Bao_cao_MobileViT_S_V6.html) · [Checkpoint](checkpoints/) · [240 JSON](histories/) · [Bộ số liệu test](evaluation/) · [Phân tích mô hình](analysis.md) · [Macro-F1 theo seed](macro_f1.csv)

Mỗi seed được chấm riêng bằng Macro-F1 của sáu lớp. Bảng ghi phần trăm, trung bình và độ lệch chuẩn mẫu của ba seed 42, 123 và 2026. Các phép tính dùng số chưa làm tròn.

| Seed | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|
| **Trung bình** | **99,26%** | **97,41%** | **89,55%** | **99,07%** |
| 42 | 99,44% | 96,67% | 89,91% | 99,30% |
| 123 | 99,17% | 97,78% | 89,47% | 99,17% |
| 2026 | 99,16% | 97,78% | 89,27% | 98,75% |
| Độ lệch chuẩn mẫu | 0,16% | 0,64% | 0,32% | 0,29% |

Clean gồm 360 ảnh NEU. Glare là 360 bản tạo chói từ các ảnh Clean. Enriched gồm 140 ảnh Severstal và 70 ảnh X-SDD. Blur gồm 720 bản nhòe từ cùng 360 ảnh Clean. Do các tập có chung ảnh gốc, không lấy trung bình bốn cột để xếp hạng.

## Cách đọc điểm Blur

Với mỗi seed, gộp 360 dự đoán nhòe 7 px và 360 dự đoán nhòe 11 px thành một ma trận nhầm lẫn. Từ ma trận này, tính F1 từng lớp rồi lấy trung bình sáu lớp. Cuối cùng lấy trung bình Macro-F1 của ba seed. Cách tính này khác với lấy trung bình hai điểm F1 riêng của 7 px và 11 px.

V6 tạo nhòe chuyển động ngang trên ảnh train với xác suất 36% (18% cho 7 px, 18% cho 11 px), trước khi tính lại CLAHE và Sobel. Phép chuyển vị tiếp theo có thể đổi hướng nhòe. Loại nhòe và hai độ dài ban đầu trùng với Test_Blur. Ảnh test được giữ riêng và không dùng để cập nhật trọng số hoặc chọn checkpoint.

Điểm Blur 99,07% phản ánh khả năng xử lý dạng nhiễu đã gặp khi học. Khi so sánh, cần tách V6 khỏi nhóm huấn luyện sạch và ghi riêng các mô hình học với Gaussian hoặc defocus. Chênh lệch phản ánh cả kiến trúc lẫn cách huấn luyện. Kết quả test của các phiên bản trước đã gợi ý cải tiến V6, nên cần một tập độc lập để kiểm chứng khả năng xử lý nhiễu mới.

## Huấn luyện và phân tích lỗi

Ba lượt huấn luyện từ đầu trên 6.600 mẫu, mỗi lượt 80 epoch, batch 32, AMP FP16 trên Tesla T4. Chọn trọng số EMA theo Macro-F1 trên 342 ảnh validation, ưu tiên loss thấp hơn khi hòa. Epoch tốt nhất lần lượt là 66, 70 và 40. Chỉ đánh giá test sau khi đã chốt cả ba checkpoint.

Enriched có Macro-F1 thấp nhất, đạt 89,55%. Trong 65 lượt dự đoán sai của ba seed, có 24 lượt thuộc lớp xước, 23 lượt rỗ và 14 lượt mảng. Riêng rỗ và xước bị nhầm qua lại 24 lượt. Đây là các lớp cần xem lại trên train và validation.

![Số lượt theo lớp trên bốn tập](confusion.png)

![Quá trình huấn luyện](learning_curves.png)

## Kiểm tra tệp đã công bố

Sau khi tải nhánh này và cài các thư viện trong [environment.json](environment.json), chạy `python experiments/v6/verify_v6.py` từ thư mục gốc. Script kiểm tra SHA-256, nạp ba checkpoint trên CPU bằng `weights_only=True` và `strict=True`, xác nhận kích thước đầu ra, đối chiếu từng JSON với lịch sử và tính lại Macro-F1 của bốn tập từ ma trận nhầm lẫn, đối chiếu với macro_f1.csv và kiểm tra các số liệu gốc. Các tệp `summary.csv`, `metrics.csv` và `v6_accuracy.json` giữ nguyên dữ liệu lịch sử để đối chiếu. Thư mục `experiments/v6` chứa toàn bộ kết quả V6. Thư mục gốc vẫn giữ báo cáo V4.

Khi nạp checkpoint V6, sử dụng `src/models` trong thư mục V6 như trong [verify_v6.py](verify_v6.py). Mô hình V6 có thêm lớp nên cần mã V6 tương ứng.

## Thiết kế và cách tái lập

[Notebook train trên Kaggle](09_Train_MobileViT_S_V6_Kaggle.ipynb) · [Mô hình](src/models/mobilevit_s_variants.py) · [Tăng cường dữ liệu và EMA](src/engine/v6.py) · [Trainer](src/engine/trainer.py) · [Cấu hình cơ sở](configs/mobilevit_s.yaml) · [Đối chứng V5](../v5/README.md)

### Thay đổi so với V5

- Giữ các nhánh depthwise 3 × 3 và 5 × 5 cùng SE. Sau mỗi khối ghép đặc trưng MobileViT, Coordinate Attention học cổng theo hai trục và có kết nối dư. Với các tầng 96, 128 và 160 kênh, mô hình ghép trung bình và độ lệch chuẩn theo không gian thành 768 giá trị. Phép chiếu về 640 chiều đóng góp hệ số 0,35 vào vector cuối. Phần phân loại trả về 6 logits.
- Với xác suất 36% trên mỗi mẫu train, làm nhòe ngang 7 hoặc 11 px với xác suất bằng nhau trên ảnh xám rồi tính lại CLAHE và Sobel. Sau đó dùng phép lật, chuyển vị, cắt ảnh và thay đổi tương phản của V5. Phép chuyển vị có thể đổi phương nhòe. Giữ nguyên chuẩn hóa ước lượng trên train trước khi thêm nhòe.
- Trong 6.600 mẫu train, NEU chiếm 4.168, Severstal 1.622 và X-SDD 810. Loss từng mẫu được nhân hệ số 1 với NEU và 1,7 với hai nguồn còn lại, rồi chia tổng theo tổng trọng số của batch. Mục đích là cân bằng đóng góp của hai nhóm nguồn. Khi đánh giá, mô hình chỉ nhận ba kênh ảnh.
- V6 đã tiếp xúc với dạng nhòe cùng độ dài trong huấn luyện. Báo cáo riêng V6 khi so sánh khả năng chống nhòe với mô hình chưa học dạng nhiễu này. Không dùng ảnh test để huấn luyện hay chọn checkpoint. V6 thay đổi nhiều yếu tố cùng lúc nên kết quả đo tác động chung. Các tập test này từng được xem ở V5, cần một tập độc lập nếu muốn kiểm chứng khả năng tổng quát hóa ngoài bộ chuẩn.

### Chạy lại trên Kaggle

1. Nhập notebook 09, chọn GPU T4 x2 và bật Internet. Tiến trình dùng một T4. Chọn `TRAIN` và Save Version → Save & Run All → Run with GPU for this session. Notebook tự tải ROI phiên bản 1.0.0 của Kiên và kiểm tra SHA-256. Có thể gắn ZIP gốc qua Input. Mã nguồn đóng gói ngay trong notebook dựa trên [bản nền 720c8cd](https://github.com/lemonsodacute/vision-attention-ml/tree/720c8cd4bfb916041e3d8418905500a202418869). Các file rời ở đây phục vụ đọc mã và nạp mô hình.
2. Sau hai epoch thử rút gọn ở thư mục riêng, mỗi seed 42, 123, 2026 học từ đầu 80 epoch. Ảnh 224 × 224, fusion_3ch, AMP FP16, batch 32, AdamW với LR 0,001, weight decay 0,0005, warmup 5 epoch và cosine về 0,00001. Label smoothing 0,05, không early stopping. Chỉ chuyển sang 16 × 2 nếu có CUDA OOM.
3. Chọn EMA theo Macro-F1 trên 342 ảnh validation, ưu tiên loss thấp hơn khi hòa. Mỗi epoch ghi nguyên tử `last.pth` và lịch sử, cập nhật `best.pth` khi tốt hơn rồi xuất JSON từng epoch. Chỉ sau 240 epoch mới đánh giá các tập test.
4. Để tiếp tục từ đầu ra V6 đã lưu, gắn thư mục `v6` vào Input, chọn `RESUME`, điền `RESUME_DIR` trỏ tới thư mục chứa `transfer.json` và thư mục seed. Cần `last.pth` có trọng số hiện tại, EMA, optimizer, scheduler, scaler và RNG. Một phiên Kaggle chưa lưu được đầu ra có thể mất tiến độ khi máy chủ gặp sự cố.
5. Trong Output, tải `V6_results.zip` để lấy bảng `macro_f1.csv`, ba checkpoint tốt nhất, lịch sử, kết quả test, biểu đồ và gói mã. Các checkpoint tiếp tục huấn luyện nằm riêng dưới `v6/seed*/last.pth` trên Kaggle.
