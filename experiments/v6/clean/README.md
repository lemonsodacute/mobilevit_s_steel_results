# MobileViT-S V6 Clean · Kết quả trên Kaggle Tesla T4

[Notebook kết quả](11_Results_MobileViT_S_V6_Clean.ipynb) · [Báo cáo HTML](Bao_cao_MobileViT_S_V6_Clean.html) · [Checkpoint](checkpoints/) · [Lịch sử](histories/) · [Đánh giá](evaluation/) · [Bảy tập](summary.csv) · [Theo seed](metrics.csv) · [Bốn tập](macro_f1.csv)

Macro-F1 (%) trên sáu lớp. Tính riêng cho mỗi seed rồi lấy trung bình và độ lệch chuẩn mẫu (ddof=1) từ số chưa làm tròn. Mỗi seed học đủ 80 epoch từ đầu. Theo thứ tự 42, 123 và 2026, các checkpoint tốt nhất theo validation nằm ở epoch 75, 17, 47.

| Seed | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|
| **Mean ± Std** | **99,08 ± 0,42** | **97,05 ± 0,42** | **85,73 ± 1,45** | **58,82 ± 7,20** |
| 42 | 99,44% | 96,69% | 84,06% | 58,51% |
| 123 | 98,62% | 97,51% | 86,54% | 66,17% |
| 2026 | 99,17% | 96,95% | 86,60% | 51,79% |

## Cách đọc kết quả Blur

V6 Clean chỉ gặp nhòe chuyển động ngang ở bước đánh giá. Với mỗi seed, gộp dự đoán 7 px và 11 px thành 720 lượt trước khi tính Macro-F1. Không lấy trung bình hai điểm riêng. Blur và Glare cùng xuất phát từ 360 ảnh NEU Clean. Enriched gồm 140 ảnh Severstal và 70 ảnh X-SDD.

V6 cũ đã học đúng dạng nhòe 7 và 11 px và đạt 99,07% trên Blur. Kết quả đó được lưu riêng. Hai lượt còn khác nhau ở trọng số theo nguồn, tăng cường trực tuyến và EMA, nên không thể quy toàn bộ chênh lệch cho một thay đổi.

Blur là tập có mức dao động lớn nhất giữa ba seed. Trong 360 lượt đánh giá ảnh nứt chân chim bị nhòe, mô hình chỉ nhận đúng 8 lượt và nhầm 265 lượt thành vảy cán. Riêng mức 11 px, cả ba seed đều bỏ sót toàn bộ 180 lượt nứt chân chim. Trên Enriched, ba lớp rỗ, mảng và xước chiếm 77 trong 89 lượt sai. Nên kiểm tra khả năng giữ nét mảnh và các cặp nhầm này trên validation trước khi thử cải tiến tiếp theo.

## Điều kiện thí nghiệm

Mô hình giữ nguyên MS, SE, ResCA và ghép mean/std ba tầng 768 → 640. Chỉ đọc 6.600 mẫu train_aug.csv đã tăng cường ngoại tuyến. Không thêm nhòe, lật, chuyển vị, cắt hoặc đổi tương phản khi học. Ba nguồn cùng trọng số 1. CrossEntropyLoss có label smoothing 0,05. Chọn trực tiếp trọng số mô hình theo Macro-F1 validation, ưu tiên loss thấp hơn khi hòa. Không dùng EMA.

Ảnh 224 × 224, fusion_3ch, batch vật lý 32, AMP FP16. AdamW với LR 0,001 và weight decay 0,0005, warmup 5 epoch rồi giảm theo cosine về gần 0,00001. Chỉ chấm test sau khi chốt ba checkpoint.

THOP đo 5,51 triệu tham số và 1,437 G MACs. Độ trễ suy luận trên Tesla T4 với batch 1 đạt 11,42 ± 0,11 ms/ảnh (100 lần làm nóng, 300 lần đo mỗi seed).

![Bốn ma trận](confusion.png)

![Quá trình học](learning_curves.png)

Từ gốc kho mã, chạy `python experiments/v6/verify_clean.py` để kiểm tra SHA-256, ba checkpoint, 240 JSON, các chỉ số từng tập và độ lệch chuẩn mẫu. Khi nạp checkpoint, dùng lớp MobileViTSVariant trong mã V6.
