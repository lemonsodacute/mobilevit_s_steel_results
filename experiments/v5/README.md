# MobileViT-S V5 · Tăng cường trực tuyến và EMA

[Notebook Kaggle](07_Train_MobileViT_S_V5_Kaggle.ipynb) · [Mã tăng cường và EMA](src/engine/v5.py) · [Trainer](src/engine/trainer.py) · [Cấu hình cơ sở](configs/mobilevit_s.yaml) · [Thử nghiệm suy luận V4](../v4_tta/README.md)

**Mục tiêu** là Accuracy trung bình trên Test Enriched vượt 90% với ba lần huấn luyện độc lập. V4 dự đoán đúng 180, 180 và 184 trên 210 ảnh, tương đương 86,35% ± 1,10 điểm phần trăm. Cần ít nhất 568/630 lượt đúng, tăng ít nhất 24 lượt so với V4. Ba seed cùng đánh giá trên 210 ảnh. Mốc 90% là mục tiêu của V5. Kết quả V4 trong thư mục gốc là số liệu đối chứng.

## Thiết kế

Giữ kiến trúc MobileViT-S đa tỉ lệ + SE của V4. Tên kiến trúc trong checkpoint là `mobilevit_s_ms_se`, tên công thức huấn luyện là `v5_texture_ema`. Mỗi seed 42, 123 và 2026 khởi tạo từ đầu, chạy 80 epoch với AMP FP16, batch 32, AdamW, LR 0,001, weight decay 0,0005 và label smoothing 0,05. Warmup 5 epoch rồi cosine về 0,00001, không dừng sớm. Chỉ sau CUDA OOM mới dùng 2 vi lô 16 và ghi lại vì thống kê BatchNorm thay đổi.

- Giữ nguyên roi224-v1.0.0.zip, 6.600 ảnh train, 342 ảnh validation, chuẩn hóa theo train, fusion_3ch 224 × 224 và sáu lớp. Chỉ trong train, lật ngang, lật dọc và chuyển vị độc lập với xác suất 0,5. Xác suất cắt ảnh là 0,55 với cạnh từ 80% đến 100%, nội suy về 224. Thay đổi tương phản ±15%. Ba kênh cùng dùng một phép biến đổi hình học.
- Mục đích là giảm phụ thuộc vào vị trí, hướng và độ tương phản của khuyết tật. EMA làm trơn trọng số và thống kê BatchNorm sau mỗi bước AdamW thành công. Hệ số tại bước t là `min(0.995, (1+t)/(10+t))`. Checkpoint tốt nhất dùng Macro-F1 validation của EMA, khi hòa trong ngưỡng 0,00001 thì ưu tiên loss thấp hơn.
- Đánh giá các tập test khi cả ba seed hoàn tất. Mỗi ảnh chỉ được suy luận một lần cho mỗi seed. Vì thay đổi đồng thời tăng cường dữ liệu và EMA, kết quả đo tác dụng chung của hai thay đổi. Enriched từng được báo cáo cho V4 nên cần thêm tập độc lập để xác nhận khả năng tổng quát hóa ngoài benchmark.

## Chạy lại

1. Nhập notebook vào Kaggle, giữ riêng tư nếu sử dụng dữ liệu cá nhân. Chọn GPU T4 x2, bật Internet. Tiến trình chỉ nhìn thấy một T4. Chọn `TRAIN` trong một thư mục đầu ra mới, rồi Save Version → Save & Run All (Commit) → Run with GPU for this session. Không cần duy trì phiên tương tác.
2. Notebook cài torch 2.14.1+cu130, torchvision 0.29.1+cu130, timm 1.0.32 và thop. Mã nhúng dựa trên [bản nền 720c8cd](https://github.com/lemonsodacute/vision-attention-ml/tree/720c8cd4bfb916041e3d8418905500a202418869). SHA-256 gói V5 là `b7ac9ae54a50f3c9048b8d0ff90d265bead37823536f316a83ce8f15bb002f1e`. Notebook tải hai hình kiểm tra và ZIP ROI có SHA-256 cố định. Có thể gắn ZIP gốc qua Input. Các file Python rời ở đây chỉ trích phần thay đổi để đọc, mã đầy đủ nằm trong notebook.
3. Chạy thử lưu và khôi phục hai epoch rút gọn trong thư mục tạm. Lượt chính ghi vào `/kaggle/working/v5/seed{42,123,2026}/`. Mỗi seed có `last.pth` với cả hai bộ trọng số, optimizer, scheduler, AMP, RNG và DataLoader, `best.pth` với EMA tốt nhất, `epochs/epoch_NNN.json`, `history.json`, `config.json` và `evaluation.json` sau đánh giá.
4. Chỉ khi Kaggle đã lưu được đầu ra, có thể gắn lại thư mục `v5` làm Input, chọn `RESUME` và đặt `RESUME_DIR` trỏ tới thư mục chứa `transfer.json` và các thư mục seed. Bản chạy chưa xuất đầu ra có thể mất tiến độ nếu máy Kaggle gặp sự cố.
5. Kiểm tra `v5/all_epochs.json`, `v5/epochs_json.zip`, `v5/mobilevit_s_ms_se_bs32.zip` và `v5_enriched.json` trong Output. Tệp cuối kiểm tra lại Accuracy từ ma trận nhầm lẫn và tính trung bình trên ba seed, không lấy kết quả tốt nhất trong ba seed.
