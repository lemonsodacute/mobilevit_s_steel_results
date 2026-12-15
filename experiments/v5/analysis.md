# MobileViT-S trên sáu lớp khuyết tật bề mặt thép

V5 · Tăng cường trực tuyến và chọn trọng số EMA bằng validation. Kiến trúc V4 dùng nhánh dư đa tỉ lệ 3 × 3 và 5 × 5 rồi SE sau ba khối MobileViT.

Các khối MV2 mở rộng số kênh, dùng tích chập theo từng kênh để nhận dạng kết cấu cục bộ
rồi chiếu về số kênh thấp hơn. Trong khối MobileViT, tích chập 3 × 3 và 1 × 1 tạo bản đồ
đặc trưng. Unfold gom các vị trí có cùng tọa độ tương đối trong các mảnh 2 × 2 thành
chuỗi. Transformer dùng self-attention trên từng chuỗi để liên hệ các vùng xa nhau.
Fold khôi phục bố cục không gian. Khối ghép kết quả với đặc trưng đầu vào và dùng
tích chập để kết hợp thông tin cục bộ với ngữ cảnh toàn ảnh. Sau pooling, vector
640 chiều đi vào bộ phân loại sáu lớp.

Mỗi seed khởi tạo ngẫu nhiên và học 80 epoch trên 6.600 ảnh sau tăng cường từ 1.938 ROI
gốc. Ba kênh gồm ảnh xám, CLAHE và độ lớn gradient Sobel. Cả ba lượt dùng batch vật lý 32. Các cặp seed → epoch
được chọn theo Macro-F1 validation là 42 → 76, 123 → 29, 2026 → 47. Bảng ghi trung bình ± độ lệch chuẩn mẫu
trên cùng các tập ảnh qua ba seed. Độ lệch chuẩn phản ánh biến thiên giữa lần huấn luyện.

| Tập test | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| NEU sạch | 99.63 ± 0.42 | 99.63 ± 0.42 |
| Enriched | 87.94 ± 2.40 | 87.81 ± 2.40 |
| Nhòe 7 px | 83.89 ± 3.09 | 82.10 ± 4.41 |
| Nhòe 11 px | 66.94 ± 2.82 | 61.37 ± 2.60 |
| Nhòe gộp | 75.42 ± 2.29 | 72.35 ± 2.80 |
| Chói | 97.50 ± 1.67 | 97.50 ± 1.67 |

Macro-F1 cao nhất trên **NEU sạch**, thấp nhất trên **Nhòe 11 px**.
Chênh lệch giữa nhòe gộp và NEU sạch là -27.28 điểm phần trăm.
Khi độ dài nhòe chuyển từ 7 lên 11 px, mức thay đổi là -20.73 điểm.
Nhòe có thể làm mất biên nhỏ trong kênh Sobel. Cần thí nghiệm loại bỏ từng kênh để
xác định mức đóng góp của chúng. Enriched gồm 140 ROI Severstal và 70 ảnh X-SDD.
Nhòe và chói được tạo từ cùng 360 ảnh NEU sạch. Nhòe gộp chứa cả hai mức nhòe,
nên không lấy trung bình chung sáu dòng để xếp hạng.

## Lỗi từng lớp trên tập Nhòe 11 px

Cột cuối đếm số dự đoán sai sang lớp phổ biến nhất trên tổng lượt dự đoán của lớp thật
qua cả ba seed. Mỗi ảnh được đánh giá ba lần.

| Lớp thật | F1 trung bình (%) | Nhầm nhiều nhất | Lượt nhầm / tổng lượt |
|---|---:|---|---:|
| crazing | 1.09 | rolled-in_scale | 157 / 180 |
| inclusion | 71.72 | scratches | 1 / 180 |
| patches | 82.50 | inclusion | 21 / 180 |
| pitted_surface | 55.18 | inclusion | 95 / 180 |
| rolled-in_scale | 65.96 | inclusion | 7 / 180 |
| scratches | 91.74 | inclusion | 18 / 180 |
