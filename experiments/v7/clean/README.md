# MobileViT-S V7 Clean · Kết quả trên Kaggle Tesla T4

[Notebook kết quả](13_Results_MobileViT_S_V7_Clean.ipynb) · [Báo cáo HTML](Bao_cao_MobileViT_S_V7_Clean.html) · [Checkpoint](checkpoints/) · [Lịch sử](histories/) · [Đánh giá](evaluation/) · [Bảy tập](summary.csv) · [Theo seed](metrics.csv) · [Bốn tập](macro_f1.csv)

Macro-F1 (%) trên sáu lớp. Tính riêng cho mỗi seed rồi lấy trung bình và độ lệch chuẩn mẫu (ddof=1) từ số chưa làm tròn. Mỗi seed học đủ 80 epoch từ đầu. Theo thứ tự 42, 123 và 2026, các checkpoint tốt nhất theo validation nằm ở epoch 77, 42, 53.

| Seed | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|
| **Mean ± Std** | **99,45 ± 0,48** | **96,95 ± 0,83** | **87,06 ± 1,08** | **55,79 ± 5,05** |
| 42 | 99,72% | 96,94% | 85,87% | 51,77% |
| 123 | 98,90% | 96,12% | 87,35% | 54,13% |
| 2026 | 99,72% | 97,78% | 87,96% | 61,46% |

## Cách đọc kết quả Blur

V7 Clean chỉ gặp nhòe chuyển động ngang ở bước đánh giá. Với mỗi seed, gộp dự đoán 7 px và 11 px thành 720 lượt trước khi tính Macro-F1. Không lấy trung bình hai điểm riêng. Blur và Glare cùng xuất phát từ 360 ảnh NEU Clean. Enriched gồm 140 ảnh Severstal và 70 ảnh X-SDD.

Thay đổi Macro-F1 so với V6 Clean, tính từ số chưa làm tròn, theo điểm phần trăm. Clean +0,37, Glare -0,10, Enriched +1,33, Blur -3,04. Hai thay đổi được thử cùng nhau nên chưa thể tách đóng góp của từng phần. V6 Clean vẫn là bản giữ nguyên kiến trúc theo yêu cầu ban đầu của nhóm.

V7 bổ sung tích chập depthwise 7×7 chạy song song 3×3 và 5×5 trên ba tầng cuối. Thay hệ số ghép cố định bằng 640 trọng số sigmoid học từ vector 768 chiều, ban đầu đều bằng 0,35. Mỗi ảnh có thể được gán trọng số khác nhau. Nhánh 7×7 xử lý đặc trưng bên trong mô hình, không tạo ảnh nhòe khi train.

## Phân tích lỗi

Trên Enriched, cả ba seed V7 đều tăng Macro-F1 so với cùng seed V6 Clean. Cộng số lượt dự đoán qua ba seed, V7 nhận đúng 88/105 lượt patches, tăng từ 79/105. Số lượt patches bị gán thành scratches giảm từ 13 xuống 6. Chiều ngược lại tăng từ 10 lên 16. Lớp rolled-in_scale đúng 105/105 lượt. Mỗi ảnh được chấm ba lần, mỗi seed một lần.

Trên Blur, Macro-F1 giảm ở seed 42 và 123, tăng ở seed 2026. V7 bỏ sót toàn bộ 360 lượt crazing, trong đó 218 lượt thành rolled-in_scale và 142 lượt thành pitted_surface. Số lượt đúng của patches giảm từ 208 xuống 135 trên 360 lượt. Macro-F1 trung bình giảm từ 62,83% ở 7 px xuống 48,23% ở 11 px. Mở rộng vùng quan sát chưa đủ để nhận ra vết nứt khi chi tiết bị nhòe.

V7 là thí nghiệm bổ sung sau khi đã xem kết quả V6. Cần giữ V6 Clean trong bảng chính nếu nhóm yêu cầu đúng kiến trúc đã chốt. Không dùng kết quả test để chọn seed hoặc epoch.

## Điều kiện thí nghiệm

Mô hình giữ nguyên MS, SE, ResCA và ghép mean/std ba tầng 768 → 640. Chỉ đọc 6.600 mẫu train_aug.csv đã tăng cường ngoại tuyến. Không thêm nhòe, lật, chuyển vị, cắt hoặc đổi tương phản khi học. Ba nguồn cùng trọng số 1. CrossEntropyLoss có label smoothing 0,05. Chọn trực tiếp trọng số mô hình theo Macro-F1 validation, ưu tiên loss thấp hơn khi hòa. Không dùng EMA.

Ảnh 224 × 224, fusion_3ch, batch vật lý 32, AMP FP16. AdamW với LR 0,001 và weight decay 0,0005, warmup 5 epoch rồi giảm theo cosine về gần 0,00001. Chỉ chấm test sau khi chốt ba checkpoint.

THOP đo 6,02 triệu tham số và 1,443 G MACs. Độ trễ suy luận trên Tesla T4 với batch 1 đạt 12,01 ± 0,08 ms/ảnh (100 lần làm nóng, 300 lần đo mỗi seed).

![Bốn ma trận](confusion.png)

![Quá trình học](learning_curves.png)

Từ gốc kho mã, chạy `python experiments/v7/verify_clean.py` để kiểm tra SHA-256, ba checkpoint, 240 JSON, các chỉ số từng tập và độ lệch chuẩn mẫu. Khi nạp checkpoint, dùng lớp MobileViTSVariant trong mã V7.
