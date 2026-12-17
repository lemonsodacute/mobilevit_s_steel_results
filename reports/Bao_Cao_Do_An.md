# MobileViT-S V9 Clean so với V8

Blur gộp đạt 63,65 ± 4,13% Macro-F1, chênh -0,49 điểm phần trăm so với V8. Trung bình ba seed còn thiếu 1,35 điểm phần trăm để đạt 65%.

## Bốn chỉ số nhóm và ba tập đối chiếu

| Tập | Số ảnh | V8 (%) | V9 (%) | Δ (điểm %) |
| --- | ---: | ---: | ---: | ---: |
| Clean | 360 | 99,26 ± 0,32 | 99,72 ± 0,28 | +0,46 |
| Glare | 360 | 98,33 ± 0,55 | 98,70 ± 0,32 | +0,37 |
| Enriched | 210 | 89,58 ± 2,69 | 91,88 ± 0,82 | +2,30 |
| Blur | 720 | 64,14 ± 6,53 | 63,65 ± 4,13 | -0,49 |
| Blur 7 px | 360 | 73,87 ± 5,77 | 72,34 ± 3,30 | -1,54 |
| Blur 11 px | 360 | 53,46 ± 7,59 | 53,66 ± 5,37 | +0,20 |
| Validation | 342 | 98,05 ± 0,16 | 98,25 ± 0,58 | +0,20 |

Hai cột dùng Macro-F1 của checkpoint gốc, trung bình ± độ lệch chuẩn mẫu (ddof=1) trên seed 42, 123 và 2026. Chênh lệch bằng V9 trừ V8 trước làm tròn. Blur được tính trực tiếp trên 720 dự đoán gộp từ 7 px và 11 px.

![Hiệu quả theo seed](figures/fig05_blur_by_seed.png)

## Blur theo từng seed

| Seed | Best V8 | Best V9 | V8 (%) | V9 (%) | Δ (điểm %) | V9 7 px | V9 11 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 55 | 70 | 69,49 | 66,42 | -3,07 | 74,01 | 57,68 |
| 123 | 50 | 72 | 56,86 | 58,91 | +2,04 | 68,54 | 47,56 |
| 2026 | 25 | 67 | 66,07 | 65,64 | -0,43 | 74,46 | 55,75 |

Seed 123 thay đổi từ 56,86% lên 58,91%. Có 1/3 seed tăng điểm. Mỗi lượt đã hoàn tất 80 epoch. Cột Best ghi epoch được chọn bằng Macro-F1 validation, ưu tiên val_loss thấp hơn khi hòa.

## Lỗi trên ảnh nhòe

Trong 360 lượt phân loại ảnh crazing (120 ảnh × 3 seed), V8 nhận đúng 19 lượt và V9 nhận đúng 3 lượt. V9 nhầm 347 lượt thành rolled-in_scale. Riêng seed 123, V9 nhận đúng 0/120 ảnh crazing.

| Lớp | V8 TB | V9 TB | Δ (điểm %) | V8 · 123 | V9 · 123 | 123 dễ nhầm thành | Số ảnh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| crazing | 9,79 | 1,63 | -8,16 | 1,65 | 0,00 | rolled-in_scale | 119 |
| inclusion | 76,96 | 74,26 | -2,71 | 71,95 | 66,85 | — | 0 |
| patches | 74,47 | 78,02 | +3,55 | 50,93 | 65,17 | inclusion | 44 |
| pitted_surface | 62,68 | 67,55 | +4,88 | 53,52 | 62,89 | inclusion | 59 |
| rolled-in_scale | 65,20 | 64,18 | -1,01 | 68,61 | 63,33 | inclusion | 5 |
| scratches | 95,75 | 96,28 | +0,54 | 94,51 | 95,20 | inclusion | 11 |

Ở seed 123, chênh lệch F1 lớn nhất thuộc lớp patches (+14,24 điểm phần trăm), nhỏ nhất thuộc lớp rolled-in_scale (-5,28 điểm phần trăm). Mỗi lớp có 120 ảnh Blur. Hai cột cuối ghi nhầm lẫn phổ biến nhất của V9 ở seed 123.

![Ma trận nhầm lẫn](figures/fig06_confusion_matrices_comparison.png)

Các cột lần lượt là crazing, inclusion, patches, pitted_surface, rolled-in_scale và scratches. Ba seed cùng dự đoán một tập ảnh, vì vậy các ô thể hiện số lượt dự đoán.

![F1 theo lớp](figures/fig08_per_class_f1_bar.png)

![Grad-CAM](figures/fig10_gradcam_example.png)

Với cùng một ảnh crazing, seed 42 dự đoán đúng trên ảnh gốc và ảnh chói. Dưới nhòe ngang, cả hai dự đoán đều chuyển thành rolled-in_scale. Grad-CAM được lấy tại conv_head của nhánh sâu. Nhánh ghép đặc trưng đa tầng có thể đóng góp thêm vào quyết định.

## Tốc độ trước và sau switch_to_deploy()

| Phiên bản | Params (M) | MACs (G) | T4 (ms/ảnh) |
| --- | ---: | ---: | ---: |
| V8 gốc · phiên V8 | 5,5213 | 1,4873 | 12,70 ± 0,09 |
| V8 gốc · đo lại phiên V9 | 5,5213 | 1,4873 | 12,60 ± 0,07 |
| V8 deploy · đo lại phiên V9 | 5,5105 | 1,4831 | 11,73 ± 0,08 |
| V9 gốc | 5,5213 | 1,4873 | 13,17 ± 0,59 |
| V9 deploy | 5,5105 | 1,4831 | 12,05 ± 0,03 |

Trên V9, độ trễ thay đổi -8,52% khi gộp các nhánh RepMSDW trên bản sao đã chuyển sang eval(). Có 0/8136 lượt dự đoán đổi nhãn qua 7 tập × 3 seed. Mẫu Blur được đếm ở cả tập con lẫn tập gộp. Độ lệch logit tuyệt đối lớn nhất trên T4 là 0.000105.

Đo với batch 1, 100 lần làm nóng và 300 lần tính giờ trên mỗi checkpoint. MACs tính bằng THOP có bộ đếm cho BlurPool. Cột T4 dùng trung bình ± độ lệch chuẩn của ba giá trị theo seed. Gộp nhánh là thao tác tối ưu suy luận, thực hiện sau khi chốt trọng số.

## Cách đọc thí nghiệm

![Học qua 80 epoch](figures/fig04_training_dynamics_80ep.png)

V9 chỉ thêm DropPath 0,05 sau phép chiếu ở nhánh dư đa tỉ lệ của các stage 2, 3 và 4. Khi train, mỗi mẫu có 5% khả năng bỏ qua nhánh này ở từng khối, còn đường tắt vẫn truyền thông tin. Khi đánh giá, mọi nhánh đều hoạt động trước khi gộp.

Giữ cấu hình V8 với 6.600 ảnh train_aug, fusion_3ch, 224 × 224, khởi tạo từ đầu, dropout 0,20, AdamW, batch 32, AMP FP16, warmup 5 epoch rồi cosine. Không thêm nhòe, tăng cường trực tuyến, EMA hoặc trọng số theo nguồn. Cả ba seed được chốt bằng validation trước khi đánh giá test.

Kiểm tra dữ liệu ghi nhận 6.600 dòng train và 6.599 ảnh khác nhau theo mã băm pixel. Một cặp trùng nằm trong tập train. Không phát hiện trùng mã gốc hoặc pixel giữa train, validation, Clean và Enriched. Giữ nguyên manifest của nhóm.

Đây là so sánh thăm dò trên ba seed. Điểm Blur của V8 đã được biết khi đặt mục tiêu V9, nên cần tập độc lập để xác nhận khả năng tổng quát hóa. Chênh lệch giữa các seed chưa đủ để kết luận nguyên nhân là học thuộc.

[Dữ liệu cho nhóm](unified_4models/) · [Bộ kết quả gốc](../experiments/v9_clean/results/) · [Báo cáo V8](v8/)
