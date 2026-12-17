# Kiến trúc MobileViT-S V9 Clean

![Luồng dữ liệu V9](reports/figures/fig01_architecture_overview.png)

Mô hình dùng [MobileViT-S](src/models/mobilevit_s.py) của timm 1.0.32. [MobileViTSVariant](src/models/mobilevit_s_variants.py) thêm các khối ở stages 2, 3 và 4, tương ứng 96, 128 và 160 kênh. Xem [giao thức dữ liệu và cách đo](docs/01_TECHNICAL_DESIGN_AND_CONTRACT.md).

1. [Tiền xử lý](src/datasets/transforms.py) tạo ba kênh xám, CLAHE và biên Sobel sau lọc song phương. Ảnh chia 255 trước khi chuẩn hóa bằng thống kê của checkpoint.
2. BlurPool lọc đặc trưng trước khi giảm kích thước với nhân nhị thức 5×5 ở đầu và 3×3 ở bốn lần sau.
3. [RepMSDW](src/models/rep_ms_dw.py) của [Kiên](NOTICE.md) thay cặp tích chập theo kênh của V6 BlurPool. Mỗi nhánh 3×3, 5×5, 1×5, 5×1 và đường tắt có BatchNorm. V9 đặt use_activation=False vì đã có SiLU ở phép chiếu. Khi huấn luyện, DropPath với xác suất 0,05 bỏ qua phần sau phép chiếu theo từng mẫu trước khi cộng với đường tắt. Khi suy luận, DropPath là phép đồng nhất. SE và phần dư x + CA(x) giữ nguyên.
4. Nối trung bình và độ lệch chuẩn của ba tầng thành 2 × (96 + 128 + 160) = 768 chiều. LayerNorm, Linear và BatchNorm tạo vector 640 chiều. Cộng vector này với hệ số 0,35 vào đặc trưng sâu trước khi phân loại.
5. forward nhận tensor B × 3 × 224 × 224 và trả về B × 6. extract_features trả về B × 640. conv_head trỏ đến final_conv. Grad-CAM tại đây chỉ phản ánh nhánh đặc trưng sâu.

Khi triển khai, có thể gọi switch_to_deploy() trên một bản sao ở chế độ eval để gộp các nhánh tuyến tính. [Bộ kiểm tra](experiments/v9_clean/verify_results.py) đối chiếu logits và đặc trưng trước, sau khi gộp. Bảng chính dùng mô hình gốc nhiều nhánh. [Chi phí trước và sau khi gộp](reports/tables/deployment.md) được báo cáo riêng.
