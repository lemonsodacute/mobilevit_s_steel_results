# MobileViT-S trên sáu lớp khuyết tật bề mặt thép

V6 · Nhánh đa tỉ lệ + SE và Coordinate Attention. Kết hợp trung bình và độ lệch chuẩn đặc trưng từ ba tầng. Train có nhòe 7/11 px và trọng số loss theo nguồn. Chọn EMA bằng validation.

Các khối MV2 mở rộng số kênh, dùng tích chập theo từng kênh để nhận dạng kết cấu cục bộ
rồi chiếu về số kênh thấp hơn. Trong khối MobileViT, tích chập 3 × 3 và 1 × 1 tạo bản đồ
đặc trưng. Unfold gom các vị trí có cùng tọa độ tương đối trong các mảnh 2 × 2 thành
chuỗi. Transformer dùng self-attention trên từng chuỗi để liên hệ các vùng xa nhau.
Fold khôi phục bố cục không gian. Khối ghép kết quả với đặc trưng đầu vào và dùng
tích chập để kết hợp thông tin cục bộ với ngữ cảnh toàn ảnh. Sau pooling, vector
640 chiều đi vào bộ phân loại sáu lớp.

Mỗi seed khởi tạo ngẫu nhiên và học 80 epoch trên 6.600 ảnh sau tăng cường từ 1.938 ROI
gốc. Ba kênh gồm ảnh xám, CLAHE và độ lớn gradient Sobel. Cả ba lượt dùng batch vật lý 32. Các cặp seed → epoch
được chọn theo Macro-F1 validation là 42 → 66, 123 → 70, 2026 → 40. Bảng ghi trung bình ± độ lệch chuẩn mẫu
trên cùng các tập ảnh qua ba seed. Độ lệch chuẩn phản ánh biến thiên giữa lần huấn luyện.

| Tập test | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| NEU sạch | 99.26 ± 0.16 | 99.26 ± 0.16 |
| Enriched | 89.68 ± 0.27 | 89.55 ± 0.32 |
| Nhòe 7 px | 99.26 ± 0.32 | 99.26 ± 0.32 |
| Nhòe 11 px | 98.89 ± 0.28 | 98.89 ± 0.28 |
| Nhòe gộp | 99.07 ± 0.29 | 99.07 ± 0.29 |
| Chói | 97.41 ± 0.64 | 97.41 ± 0.64 |

Macro-F1 cao nhất trên **Nhòe 7 px**, thấp nhất trên **Enriched**.
Chênh lệch giữa nhòe gộp và NEU sạch là -0.18 điểm phần trăm.
Khi độ dài nhòe chuyển từ 7 lên 11 px, mức thay đổi là -0.37 điểm.
Nhòe có thể làm mất biên nhỏ trong kênh Sobel. Cần thí nghiệm loại bỏ từng kênh để
xác định mức đóng góp của chúng. Enriched gồm 140 ROI Severstal và 70 ảnh X-SDD.
Nhòe và chói được tạo từ cùng 360 ảnh NEU sạch. Nhòe gộp chứa cả hai mức nhòe,
nên không lấy trung bình chung sáu dòng để xếp hạng.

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
