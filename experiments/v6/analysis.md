# MobileViT-S V6 · Macro-F1 trên bốn tập đánh giá

**Dữ liệu lịch sử · V6 có học nhòe.** Các số dưới đây thuộc thí nghiệm cũ. Không dùng chúng làm kết quả V6 Clean.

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

## Kiến trúc và huấn luyện

V6 kết hợp nhánh đa tỉ lệ, SE, Coordinate Attention và đặc trưng từ ba tầng. Trong lúc học, mô hình dùng tăng cường dữ liệu trực tuyến, EMA với hệ số tối đa 0,995 và trọng số loss theo nguồn (NEU 1, Severstal và X-SDD 1,7).

Các khối MV2 mở rộng số kênh, dùng tích chập theo từng kênh để nhận dạng kết cấu cục bộ
rồi chiếu về số kênh thấp hơn. Trong khối MobileViT, tích chập 3 × 3 và 1 × 1 tạo bản đồ
đặc trưng. Unfold gom các vị trí có cùng tọa độ tương đối trong các mảnh 2 × 2 thành
chuỗi. Transformer dùng self-attention trên từng chuỗi để liên hệ các vùng xa nhau.
Fold khôi phục bố cục không gian. Khối ghép kết quả với đặc trưng đầu vào và dùng
tích chập để kết hợp thông tin cục bộ với ngữ cảnh toàn ảnh. Sau pooling, vector
640 chiều đi vào bộ phân loại sáu lớp.

Ba lượt huấn luyện từ đầu trên 6.600 mẫu, mỗi lượt 80 epoch, batch 32, AMP FP16 trên Tesla T4. Chọn trọng số EMA theo Macro-F1 trên 342 ảnh validation, ưu tiên loss thấp hơn khi hòa. Epoch tốt nhất lần lượt là 66, 70 và 40. Chỉ đánh giá test sau khi đã chốt cả ba checkpoint. Tập train được tăng cường từ 1.938 ROI gốc. Ba kênh đầu vào là ảnh xám, CLAHE và độ lớn gradient Sobel.

## Lỗi từng lớp trên tập Enriched

Cột cuối đếm số dự đoán sai sang lớp phổ biến nhất trên tổng lượt dự đoán của lớp thật
qua cả ba seed. Mỗi ảnh được đánh giá ba lần.

| Lớp thật | F1 trung bình (%) | Nhầm nhiều nhất | Lượt nhầm / tổng lượt |
|---|---:|---|---:|
| crazing | 94.98 | pitted_surface | 1 / 105 |
| inclusion | 97.16 | rolled-in_scale | 3 / 105 |
| patches | 87.51 | scratches | 9 / 105 |
| pitted_surface | 82.42 | scratches | 15 / 105 |
| rolled-in_scale | 98.14 | Không có | 0 / 105 |
| scratches | 77.10 | patches | 12 / 105 |

Enriched có Macro-F1 thấp nhất, đạt 89,55%. Trong 65 lượt dự đoán sai của ba seed, có 24 lượt thuộc lớp xước, 23 lượt rỗ và 14 lượt mảng. Riêng rỗ và xước bị nhầm qua lại 24 lượt. Đây là các lớp cần xem lại trên train và validation.
