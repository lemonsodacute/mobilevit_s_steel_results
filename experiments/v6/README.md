# MobileViT-S V6 · Phân loại khuyết tật thép

## Thiết kế và cách tái lập

[Notebook train trên Kaggle](09_Train_MobileViT_S_V6_Kaggle.ipynb) · [Mô hình](src/models/mobilevit_s_variants.py) · [Tăng cường dữ liệu và EMA](src/engine/v6.py) · [Trainer](src/engine/trainer.py) · [Cấu hình cơ sở](configs/mobilevit_s.yaml) · [Đối chứng V5](../v5/README.md)

Mục tiêu là Accuracy trung bình qua ba seed vượt 90% trên **từng tập** Enriched, Motion Blur 7 px và Motion Blur 11 px. Ngưỡng tương ứng là 568/630, 973/1.080 và 973/1.080 lượt dự đoán đúng. Mỗi seed dự đoán độc lập trên cùng tập ảnh. Không gộp phiếu dự đoán giữa các seed.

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
5. Trong Output, tải `V6_results.zip` để lấy ba checkpoint tốt nhất, lịch sử, kết quả test, biểu đồ và gói mã. Các checkpoint tiếp tục huấn luyện nằm riêng dưới `v6/seed*/last.pth` trên Kaggle.
