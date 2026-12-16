# Đối chiếu MobileViT-S V6 Clean và V7 Clean

**V6 Clean là mốc so sánh chính.** V7 Clean cải thiện Enriched ở cả ba seed nhưng giảm Macro-F1 Blur gộp ở hai seed. Trên Blur, lớp mất nhiều điểm nhất là `patches`. Lớp `crazing` đã yếu từ V6 và V7 bỏ sót toàn bộ.

Đã nạp nghiêm ngặt 6 checkpoint, chạy forward trên CPU và đối chiếu kết quả chấm đã lưu của [V6 Clean](v6/clean/) tại `2293f21` và [V7 Clean](v7/clean/) tại `da75ffd`. Từ gốc kho, chạy `python experiments/audit_v6_v7.py` với timm 1.0.32 để kiểm tra lại. Script tính điểm từ ma trận nhầm lẫn đã lưu. Không chạy lại toàn bộ suy luận trên ảnh thử nghiệm.

## Mốc chọn mô hình và kết quả Blur

| Seed | V6 best / tổng epoch | V6 Blur (%) | V7 best / tổng epoch | V7 Blur (%) |
|---|---:|---:|---:|---:|
| 42 | 75 / 80 | 58,51 | 77 / 80 | 51,77 |
| 123 | 17 / 80 | 66,17 | 42 / 80 | 54,13 |
| 2026 | 47 / 80 | 51,79 | 53 / 80 | 61,46 |

Mỗi seed học đủ 80 epoch, với `early_stopping_patience=0`. Chọn checkpoint theo Macro-F1 validation, ưu tiên loss thấp hơn khi hòa trong dung sai 0,00001. Seed 123 của V6 chọn epoch 17 và vẫn tiếp tục học đến 80. Chưa đủ bằng chứng để quy sự phân tán điểm Blur cho epoch được chọn. Các seed khác nhau cả khởi tạo và thứ tự mẫu. Muốn xem dấu hiệu học quá khớp cần đối chiếu diễn biến train và validation trong cùng lượt.

| Tập | V6 Macro-F1 (%) | V7 Macro-F1 (%) | Δ (điểm %) |
|---|---:|---:|---:|
| Validation | 96,98 ± 0,44 | 96,77 ± 0,51 | −0,20 |
| Clean | 99,08 ± 0,42 | 99,45 ± 0,48 | +0,37 |
| Glare | 97,05 ± 0,42 | 96,95 ± 0,83 | −0,10 |
| Enriched | 85,73 ± 1,45 | 87,06 ± 1,08 | +1,33 |
| Blur 7 px | 68,66 ± 5,31 | 62,83 ± 4,30 | −5,83 |
| Blur 11 px | 48,43 ± 9,28 | 48,23 ± 6,68 | −0,20 |
| Blur gộp | 58,82 ± 7,20 | 55,79 ± 5,05 | −3,04 |

Nguồn từ [summary V6](v6/clean/summary.csv) và [summary V7](v7/clean/summary.csv). Dùng độ lệch chuẩn mẫu (ddof=1), tính chênh lệch trước khi làm tròn. Blur gộp tính từ 720 dự đoán mỗi seed.

## Lớp nào làm giảm Macro-F1?

Macro-F1 là trung bình F1 sáu lớp. Chia chênh lệch F1 từng lớp cho sáu để thấy đóng góp vào chênh lệch chung. Số liệu lấy từ [ma trận V6](v6/clean/evaluation/) và [ma trận V7](v7/clean/evaluation/).

| Lớp | V6 F1 Blur (%) | V7 F1 Blur (%) | Đóng góp vào Δ Macro-F1 (điểm %) |
|---|---:|---:|---:|
| crazing | 4,23 | 0,00 | −0,70 |
| inclusion | 69,34 | 68,61 | −0,12 |
| patches | 72,14 | 51,62 | −3,42 |
| pitted_surface | 55,69 | 54,27 | −0,24 |
| rolled-in_scale | 61,04 | 66,28 | +0,87 |
| scratches | 90,49 | 93,94 | +0,58 |

Riêng `patches` giảm 20,52 điểm F1. Hai lớp `rolled-in_scale` và `scratches` bù lại một phần. V6 dự đoán đúng 8/360 lượt `crazing` trên Blur. V7 đúng 0/360, nhầm 218 lượt sang `rolled-in_scale` và 142 lượt sang `pitted_surface`. Mỗi seed chấm 120 ảnh `crazing` gồm cả hai mức nhòe. Cả V6 và V7 đều có F1 `crazing` bằng 0 ở 11 px.

## Kiến trúc và cách đọc bằng chứng

- **Nhánh 7×7.** Khi đưa đầu vào 224×224 qua [V7](v7/src/models/mobilevit_s_variants.py), hook ghi nhận đầu vào ba nhánh lần lượt là 28×28, 14×14 và 7×7. Với padding 3 trên bản đồ cuối, tại góc có 16/49 vị trí thuộc bản đồ và 33/49 thuộc phần đệm (67,35%). Ở tâm, cả 49 vị trí đều thuộc bản đồ. Tỉ lệ đệm tại góc không đại diện cho toàn tầng.
- **Cổng đặc trưng.** V7 thêm 768 × 640 + 640 = 492.160 tham số ở cổng, ngoài phép chiếu đặc trưng đã có trong V6. Ba nhánh depthwise thêm (96 + 128 + 160) × 49 = 18.816 tham số. Tổng tăng 510.976. Cổng không có dropout riêng, đầu phân loại vẫn có dropout 0,20.
- **ResCA.** [CoordinateAttention](v6/src/models/coordinate_attention.py) trả về `x × a_h × a_w`. [Nhánh cộng tắt](v6/src/models/mobilevit_s_variants.py) cho `x × (1 + a_h × a_w)`. Hai sigmoid tạo hệ số tổng nằm giữa 1 và 2 về lý thuyết. Cấu trúc này được dùng ở cả V6 lẫn V7.
- **Chi phí.** V6 dùng 5,514 M tham số, 1,437 G MACs và 11,42 ± 0,11 ms/ảnh. V7 dùng 6,025 M, 1,443 G MACs và 12,01 ± 0,08 ms/ảnh. Đo MACs bằng THOP và độ trễ trên Tesla T4 với batch 1.
- **Cấu hình chạy.** YAML mặc định `cache_in_ram: false`. Khi tạo cấu hình thực thi, [script V6](v6/scripts/mobilevit_colab.py) và [script V7](v7/scripts/mobilevit_colab.py) đặt giá trị này thành `true` để lưu ảnh uint8 trong RAM. Hai tệp environment.json ghi đúng giá trị đã dùng. Cả hai dùng torch 2.14.1+cu130, không thêm blur, tăng cường trực tuyến, EMA hay trọng số nguồn. Mỗi lần kiểm tra đều ghi `zero_leakage_overlap: 0`.

V7 thay đổi cả kích thước tích chập và cách ghép đặc trưng. Điểm giảm trên ảnh nhòe có thể liên quan đến hai thay đổi đó. Muốn xác định tác động riêng cần thí nghiệm lần lượt bỏ nhánh 7×7 ở tầng cuối và thay cổng bằng 768 → 64 → 640 (90.816 tham số gồm bias). Cần tách thêm một thí nghiệm nếu thay đổi dropout. Chưa có phép đo tách riêng từng thay đổi. [V6 BlurPool](v6_blurpool/) dùng cổng cố định 0,35 của V6 và thay bước giảm kích thước, nên không kiểm định riêng hai giả thuyết trên.

## Kết quả của hai thử nghiệm bổ sung

[V7 Lite](v7_lite/) đã thử đồng thời bỏ nhánh 7×7 ở tầng cuối, thu nhỏ cổng, thêm dropout 0,20 trong cổng và chuyển ResCA sang trung bình hai nhánh. Số tham số giảm từ 6,025 M còn 5,615 M. Độ trễ T4 đo được là 12,19 ± 0,16 ms so với 12,01 ± 0,08 ms của V7 gốc. Kết quả này chưa cho thấy lợi ích về tốc độ. Macro-F1 Blur đạt 54,22 ± 7,30%, giảm 1,57 điểm. F1 của patches giảm từ 51,62% còn 44,26% và crazing vẫn đúng 0/360 lượt.

[V6 BlurPool](v6_blurpool/) tăng 2,41 điểm Macro-F1 Blur so với V6 Clean. Mức tăng tập trung ở 7 px (+3,41 điểm), trong khi ở 11 px chỉ tăng 0,36 điểm. Mô hình nhận đúng 33/360 lượt crazing, tất cả đều ở 7 px. Cả hai thử nghiệm đều chưa vượt mốc 65% Blur gộp. Các kết quả này chưa đủ để quy lỗi Blur của V7 cho riêng cổng hay riêng tích chập 7×7.
