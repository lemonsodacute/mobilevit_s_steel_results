# MobileViT-S V8 Clean trên bề mặt thép

Lê Nguyễn Châu Anh, thực nghiệm phân loại sáu loại khuyết tật

V8 đạt 64,14 ± 6,53% Macro-F1 trên Blur gộp. So với V6 BlurPool, điểm trung bình tăng 2,91 điểm phần trăm nhưng còn cách mốc 65% khoảng 0,86 điểm. Enriched giảm 1,19 điểm. Hai trong ba seed vượt 65% trên Blur.

### Bốn chỉ số của nhóm

| Phiên bản | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|
| V6 Clean | 99,08 ± 0,42 | 97,05 ± 0,42 | 85,73 ± 1,45 | 58,82 ± 7,20 |
| V6 BlurPool | 99,54 ± 0,32 | 98,34 ± 0,27 | 90,77 ± 1,79 | 61,23 ± 2,66 |
| V7 Clean | 99,45 ± 0,48 | 96,95 ± 0,83 | 87,06 ± 1,08 | 55,79 ± 5,05 |
| V7 Lite | 99,08 ± 0,32 | 94,87 ± 4,10 | 84,87 ± 2,85 | 54,22 ± 7,30 |
| V8 Clean | 99,26 ± 0,32 | 98,33 ± 0,55 | 89,58 ± 2,69 | 64,14 ± 6,53 |

Bảng 1. Macro-F1 (%) trung bình và độ lệch chuẩn mẫu của ba seed. V6 Clean là đối chứng đã thống nhất với nhóm. Các phiên bản còn lại là thí nghiệm bổ sung.

### Vì sao điểm Blur gộp cần xem theo seed?

![Hình 1. Mỗi đường nối hai kết quả cùng seed. Số trong ngoặc là thay đổi so với V6 BlurPool.](figures/fig05_blur_by_seed.png)

Hình 1. Mỗi đường nối hai kết quả cùng seed. Số trong ngoặc là thay đổi so với V6 BlurPool.

Seed 42 tăng 10,35 điểm, seed 2026 tăng 1,84 điểm và seed 123 giảm 3,46 điểm. Độ lệch chuẩn tăng từ 2,66 lên 6,53 điểm. Với ba lần chạy, mức tăng trung bình chưa đủ để kết luận V8 luôn tốt hơn.

[Nguồn số liệu và mã tái lập của Lê Nguyễn Châu Anh](https://github.com/lemonsodacute/mobilevit_s_steel_results/tree/4b6b0913267f32b611feefe866cc3f6711c88c7a/reports/tables)

## Cách V8 xử lý một ảnh thép

Mỗi vùng ảnh 224 × 224 tạo ba kênh đầu vào. Kênh xám giữ độ sáng ban đầu, CLAHE làm rõ tương phản cục bộ, còn Sobel lấy biên sau khi lọc song phương. Bộ chuẩn hóa dùng thống kê đã lưu trong checkpoint của từng seed.

![Hình 2. V8 kết hợp nhánh đặc trưng sâu với thống kê của ba tầng MobileViT.](figures/fig01_architecture_overview.png)

Hình 2. V8 kết hợp nhánh đặc trưng sâu với thống kê của ba tầng MobileViT.

### Từ đặc trưng cục bộ đến toàn ảnh

Các khối MV2 trích xuất kết cấu cục bộ. Trong khối MobileViT, bước unfold sắp lại bản đồ đặc trưng thành các chuỗi. Transformer liên kết các vị trí giữa những vùng ảnh. Bước fold đưa các chuỗi về lưới không gian để ghép với đặc trưng cục bộ.

### Thay đổi so với V6 BlurPool

V8 thay khối đa tỉ lệ ở stages 2, 3 và 4 bằng RepMSDW. Bốn nhánh tích chập theo kênh dùng nhân 3×3, 5×5, 1×5 và 5×1. Mô hình cộng chúng với đường tắt sau BatchNorm và giữ SiLU ở phép chiếu. Các nhánh ngang và dọc có thể học tín hiệu khác hướng. Thí nghiệm này chưa tách riêng tác động của từng nhánh.

V8 giữ bộ lọc BlurPool tại năm lần giảm kích thước, SE và Residual Coordinate Attention. Trung bình và độ lệch chuẩn từ ba tầng tạo 768 giá trị. Mô hình chiếu chúng về 640 chiều, nhân 0,35 rồi cộng với đặc trưng sâu trước khi phân loại.

[Mã RepMSDW của Kiên, codebypython, commit ddd364a (MIT)](https://github.com/codebypython/vision-attention-ml/blob/ddd364af9cc894a3c84a6931490233762fcf962a/src/models/rep_ms_dw.py)

### Chi phí suy luận

Mô hình chưa gộp nhánh có 5,5213 triệu tham số và 1,4873 G MACs theo THOP. Độ trễ Tesla T4 ở batch 1 là 12,70 ± 0,09 ms/ảnh. Đây là phép đo riêng của V8 trên Kaggle.

## Điều kiện huấn luyện và cách chấm điểm

Trong 6.600 mẫu huấn luyện ngoại tuyến có 1.938 ảnh gốc và 6.599 mã băm pixel khác nhau. Một cặp ảnh patches trùng nhau trong tập huấn luyện. Kiểm tra theo ảnh gốc và pixel không phát hiện trùng giữa các phân vùng gốc.

Mỗi seed học từ đầu 80 epoch với batch 32 và AMP FP16. AdamW dùng tốc độ học 0,001, weight decay 0,0005, warmup 5 epoch rồi cosine đến 0,00001. Hàm mất mát dùng label smoothing 0,05. Ba nguồn có cùng trọng số. Không thêm nhòe, tăng cường trực tuyến, EMA hay dừng sớm.

![Hình 3. Dấu chấm thể hiện checkpoint được chọn theo Macro-F1 validation, ưu tiên loss thấp hơn khi hòa.](figures/fig04_training_dynamics_80ep.png)

Hình 3. Dấu chấm thể hiện checkpoint được chọn theo Macro-F1 validation, ưu tiên loss thấp hơn khi hòa.

### Điểm theo seed trên bảy tập

| Tập | Ảnh | 42 | 123 | 2026 | TB ± SD |
|---|---:|---:|---:|---:|---:|
| Validation | 342 | 97,96 | 98,23 | 97,96 | 98,05 ± 0,16 |
| Clean | 360 | 99,44 | 99,44 | 98,88 | 99,26 ± 0,32 |
| Enriched | 210 | 89,49 | 92,32 | 86,94 | 89,58 ± 2,69 |
| Blur 7 px | 360 | 79,09 | 67,68 | 74,85 | 73,87 ± 5,77 |
| Blur 11 px | 360 | 59,22 | 44,87 | 56,30 | 53,46 ± 7,59 |
| Blur gộp | 720 | 69,49 | 56,86 | 66,07 | 64,14 ± 6,53 |
| Glare | 360 | 98,33 | 98,89 | 97,78 | 98,33 ± 0,55 |

Bảng 2. Macro-F1 (%). Các epoch được chọn lần lượt là 55, 50 và 25. Tất cả ba lượt đều chạy hết 80 epoch.

Glare và hai mức nhòe được tạo từ cùng 360 ảnh Clean. Để tính Blur gộp, cộng hai ma trận nhầm lẫn rồi tính Macro-F1 trên 720 dự đoán cho từng seed. Sau đó mới tính trung bình và độ lệch chuẩn mẫu giữa các seed.

## Những lỗi còn lại khi ảnh bị nhòe

So với V6 BlurPool, V8 tăng 1,80 điểm Macro-F1 ở 7 px và 4,67 điểm ở 11 px. Trên Blur gộp, F1 của patches tăng 12,78 điểm và inclusion tăng 10,36 điểm. Riêng crazing giảm từ 16,60% xuống 9,79%.

![Hình 4. Thứ tự lớp trên hai trục giống nhau. Mỗi hàng gồm 60 ảnh được dự đoán bởi ba mô hình.](figures/fig06_confusion_matrices_comparison.png)

Hình 4. Thứ tự lớp trên hai trục giống nhau. Mỗi hàng gồm 60 ảnh được dự đoán bởi ba mô hình.

Trong 360 lượt dự đoán crazing ở cả hai mức nhòe, mô hình đúng 19 lượt và nhầm 284 lượt sang rolled-in_scale. Ở 11 px, không seed nào nhận đúng crazing. Các vết nứt nhỏ có thể mất độ tương phản khi nhòe ngang, trong khi các vết xước dài vẫn còn đủ tín hiệu.

![Hình 5. Ảnh neu_crazing_0001 với seed 42. Khi ảnh nhòe, dự đoán đổi từ crazing sang rolled-in_scale. Grad-CAM biểu diễn nhánh đặc trưng sâu của lớp được dự đoán.](figures/fig10_gradcam_example.png)

Hình 5. Ảnh neu_crazing_0001 với seed 42. Khi ảnh nhòe, dự đoán đổi từ crazing sang rolled-in_scale. Grad-CAM biểu diễn nhánh đặc trưng sâu của lớp được dự đoán.

### Giới hạn và cách sử dụng kết quả

Hướng V8 được chọn sau khi nhóm đã xem các lượt thử trước. Vì vậy, kết quả có giá trị thăm dò. Cần thêm dữ liệu độc lập để kiểm tra độ bền với nhòe trong sản xuất.
