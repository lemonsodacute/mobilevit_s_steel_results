# Trọng số tốt nhất theo validation

Dùng đúng tên mô hình mobilevit_s_v9 hoặc mobilevit_s_v8 và seed 42, 123, 2026. Sáu tệp tại đây là checkpoint chưa gộp nhánh. [Danh sách V9 cho nhóm](../reports/unified_4models/checkpoints_config.json) chỉ chọn đúng ba tệp V9. [Bản deploy V9](../deploy/) được lưu riêng. [Kết quả V8](../experiments/v8_clean/) giữ cả mã đã chạy và dữ liệu đánh giá.

Dùng torch.load với weights_only=True và load_state_dict với strict=True. Để nạp cả kiểu gốc và deploy, dùng load_model_from_checkpoint trong [metrics.py](../src/evaluation/metrics.py). Các checkpoint này chỉ phục vụ đánh giá. Khi tiếp tục train, dùng last.pth từ phiên Kaggle.
