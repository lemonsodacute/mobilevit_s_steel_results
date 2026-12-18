# Phân loại khuyết tật bề mặt thép bằng MobileViT-S V9 Clean

**Lê Nguyễn Châu Anh** · Thực nghiệm trên Kaggle Tesla T4

Trong nhóm, em phụ trách thử nghiệm MobileViT-S trên sáu loại khuyết tật bề mặt thép. Ở lần chạy V8, em chú ý đến hai kết quả trên cùng tập ảnh mờ. Seed 42 đạt 69,49% Macro-F1, trong khi seed 123 chỉ đạt 56,86%. Với V9, em muốn kiểm tra xem thêm DropPath có thu hẹp chênh lệch giữa các lần chạy và đưa điểm Blur trung bình lên trên 65% hay không.

## 1. Từ V8 đến V9

Em sử dụng [bộ dữ liệu và cách chia tập của nhóm](tables/table1_data_splits.md) từ ba nguồn NEU-DET, Severstal và X-SDD. Mỗi vùng ảnh có kích thước 224 × 224. Đầu vào `fusion_3ch` gồm ảnh xám, ảnh tăng tương phản bằng CLAHE và ảnh biên Sobel sau lọc song phương. Trong 6.600 mẫu huấn luyện có 6.599 mã băm pixel khác nhau. [Kiểm tra dữ liệu](tables/v9_data_audit.json) cho thấy một cặp trùng nằm trong tập train. Giữa train, validation, Clean và Enriched, em không phát hiện trùng mã ảnh gốc hoặc nội dung pixel.

![Kiến trúc MobileViT-S V9](figures/fig01_architecture_overview.png)

MobileViT-S dùng tích chập để trích xuất chi tiết cục bộ, sau đó đưa các vùng đặc trưng qua Transformer để liên hệ những vị trí cách xa nhau. Em giữ cách xử lý của V8 gồm BlurPool trước khi giảm kích thước, [RepMSDW của Kiên](../NOTICE.md), SE, ResCA và phần ghép đặc trưng từ ba tầng.

Em chỉ thêm **DropPath với xác suất 0,05** sau phép chiếu của nhánh dư đa tỉ lệ ở các tầng 2, 3 và 4. Ý tưởng là để đường tắt đôi khi phải truyền đặc trưng mà không có phần bổ sung từ nhánh này. Trong lúc học, mỗi mẫu có 5% khả năng bỏ qua nhánh dư tại mỗi khối đó. Khi đánh giá, mô hình dùng đầy đủ các nhánh. Em giữ dropout ở 0,20 và chỉ thử một mức DropPath, nên chưa thể kết luận 0,05 là lựa chọn tốt nhất.

## 2. Huấn luyện và chọn checkpoint

Cả V8 và V9 đều học từ đầu với ba seed 42, 123 và 2026. Em giữ nguyên batch 32, AdamW, AMP FP16, warmup 5 epoch rồi giảm tốc độ học theo cosine. Theo giao thức Clean, em dùng đúng ảnh đã chuẩn bị trong `train_aug.csv`, tắt tăng cường trực tuyến, không thêm ảnh mờ khi học, không dùng EMA và đặt trọng số ba nguồn bằng nhau.

![Loss và điểm validation trong 80 epoch của V9](figures/fig04_training_dynamics_80ep.png)

Cả ba lần chạy V9 đều hoàn thành 80 epoch. Em chọn checkpoint có Macro-F1 cao nhất trên validation, ưu tiên validation loss thấp hơn nếu hòa. Ba checkpoint được chọn lần lượt ở epoch 70, 72 và 67. Ví dụ, với seed 123, mô hình vẫn học thêm 8 epoch sau lần đạt điểm validation tốt nhất. Chỉ nhìn vào số epoch được chọn thì chưa thể kết luận mô hình học thuộc.

Em chốt cả ba checkpoint trước khi đánh giá trên các tập test. Các bảng phân loại bên dưới dùng trọng số gốc, trước khi gộp nhánh để đo tốc độ.

## 3. Kết quả trên bảy tập

| Tập | Số ảnh | V8 (%) | V9 (%) | Δ (điểm %) |
| --- | ---: | ---: | ---: | ---: |
| Clean | 360 | 99,26 ± 0,32 | 99,72 ± 0,28 | +0,46 |
| Glare | 360 | 98,33 ± 0,55 | 98,70 ± 0,32 | +0,37 |
| Enriched | 210 | 89,58 ± 2,69 | 91,88 ± 0,82 | +2,30 |
| Blur | 720 | 64,14 ± 6,53 | 63,65 ± 4,13 | -0,49 |
| Blur 7 px | 360 | 73,87 ± 5,77 | 72,34 ± 3,30 | -1,54 |
| Blur 11 px | 360 | 53,46 ± 7,59 | 53,66 ± 5,37 | +0,20 |
| Validation | 342 | 98,05 ± 0,16 | 98,25 ± 0,58 | +0,20 |

Mỗi ô V8 và V9 là Macro-F1 (%) trung bình ± độ lệch chuẩn mẫu của ba seed (ddof = 1). Cột Δ lấy V9 trừ V8 trước khi làm tròn. Với Blur, em cộng hai ma trận nhầm lẫn ở 7 px và 11 px rồi tính Macro-F1 trên 720 lượt dự đoán của từng seed.

**Enriched tăng nhiều nhất**, từ 89,58% lên 91,88%. Trên Clean và Glare, mức tăng lần lượt là 0,46 và 0,37 điểm phần trăm. Với Blur, V9 đạt 63,65 ± 4,13%, giảm 0,49 điểm và còn thiếu 1,35 điểm phần trăm để chạm mốc 65%. Khi tách hai mức mờ, điểm ở 7 px giảm 1,54 điểm, trong khi ở 11 px tăng 0,20 điểm.

### Điểm Blur thay đổi thế nào ở từng seed?

| Seed | Best V8 | Best V9 | V8 (%) | V9 (%) | Δ (điểm %) | V9 7 px | V9 11 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 55 | 70 | 69,49 | 66,42 | -3,07 | 74,01 | 57,68 |
| 123 | 50 | 72 | 56,86 | 58,91 | +2,04 | 68,54 | 47,56 |
| 2026 | 25 | 67 | 66,07 | 65,64 | -0,43 | 74,46 | 55,75 |

![So sánh Macro-F1 Blur theo seed](figures/fig05_blur_by_seed.png)

Seed 123 tăng từ 56,86% lên 58,91%. Đây cũng là seed duy nhất có điểm Blur cao hơn V8. Seed 42 giảm 3,07 điểm và seed 2026 giảm 0,43 điểm. Như vậy, độ lệch chuẩn giảm từ 6,53 xuống 4,13 một phần vì hai seed có điểm cao bị giảm. Nếu chỉ nhìn độ lệch chuẩn, em sẽ bỏ qua điểm này.

## 4. Phân tích lỗi trên ảnh mờ

Em xem lại từng lớp vì điểm Blur của seed 123 tăng dù mô hình vẫn nhận sai toàn bộ 120 ảnh `crazing` của seed này. Hai cột TB dưới đây ghi F1 (%) trung bình trên ba seed. Hai cột cuối cho biết nhãn bị nhầm nhiều nhất và số ảnh nhầm sang nhãn đó ở V9, seed 123.

| Lớp | V8 TB | V9 TB | Δ (điểm %) | V8 · 123 | V9 · 123 | 123 dễ nhầm thành | Số ảnh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| crazing | 9,79 | 1,63 | -8,16 | 1,65 | 0,00 | rolled-in_scale | 119 |
| inclusion | 76,96 | 74,26 | -2,71 | 71,95 | 66,85 | — | 0 |
| patches | 74,47 | 78,02 | +3,55 | 50,93 | 65,17 | inclusion | 44 |
| pitted_surface | 62,68 | 67,55 | +4,88 | 53,52 | 62,89 | inclusion | 59 |
| rolled-in_scale | 65,20 | 64,18 | -1,01 | 68,61 | 63,33 | inclusion | 5 |
| scratches | 95,75 | 96,28 | +0,54 | 94,51 | 95,20 | inclusion | 11 |

Ở seed 123, F1 của `patches` tăng 14,24 điểm phần trăm và `pitted_surface` cũng tăng, trong khi `rolled-in_scale` giảm 5,28 điểm. Vì Macro-F1 là trung bình F1 của sáu lớp, mức tăng ở các lớp khác vẫn có thể kéo điểm chung lên dù mô hình bỏ sót vết nứt.

![Ma trận nhầm lẫn trên ảnh sạch và hai mức mờ](figures/fig06_confusion_matrices_comparison.png)

Hàng là nhãn thật, cột là dự đoán. Thứ tự sáu lớp là crazing, inclusion, patches, pitted_surface, rolled-in_scale và scratches. Mỗi seed đánh giá cùng 120 ảnh Blur của mỗi lớp. Với `crazing`, trong 360 lượt dự đoán của ba seed, V8 nhận đúng 19 lượt, V9 chỉ đúng 3 lượt và nhầm 347 lượt thành `rolled-in_scale`. Cả ba lượt đúng của V9 đều thuộc seed 2026 ở mức mờ 7 px.

![F1 từng lớp của V9](figures/fig08_per_class_f1_bar.png)

### Một ví dụ cụ thể với lớp crazing

![Dự đoán và Grad-CAM trên cùng một vùng ảnh, seed 42](figures/fig10_gradcam_example.png)

Ở ảnh gốc và ảnh chói, seed 42 đều nhận ra vết nứt. Khi làm mờ ngang 7 px và 11 px, mô hình chuyển sang dự đoán vảy cán (`rolled-in_scale`). Trong ảnh mẫu, các đường nứt nhỏ khó phân biệt hơn sau khi làm mờ. Đây là một khả năng giải thích cho lỗi trên. Grad-CAM tại `conv_head` chỉ phản ánh nhánh đặc trưng sâu, trong khi phần ghép đặc trưng nhiều tầng cũng tham gia vào dự đoán.

## 5. Thời gian suy luận trên Tesla T4

Để so sánh trong cùng điều kiện, em đo lại V8 trong phiên chạy V9. Dòng đầu tiên trong bảng giữ số đo ở phiên V8 ban đầu để tiện đối chiếu.

| Phiên bản | Params (M) | MACs (G) | T4 (ms/ảnh) |
| --- | ---: | ---: | ---: |
| V8 gốc · phiên V8 | 5,5213 | 1,4873 | 12,70 ± 0,09 |
| V8 gốc · đo lại phiên V9 | 5,5213 | 1,4873 | 12,60 ± 0,07 |
| V8 deploy · đo lại phiên V9 | 5,5105 | 1,4831 | 11,73 ± 0,08 |
| V9 gốc | 5,5213 | 1,4873 | 13,17 ± 0,59 |
| V9 deploy | 5,5105 | 1,4831 | 12,05 ± 0,03 |

Với mỗi checkpoint, em dùng batch 1, chạy 100 lượt làm nóng và 300 lượt tính giờ. Cột T4 ghi trung bình ± độ lệch chuẩn mẫu của ba seed. MACs tính bằng THOP có bổ sung bộ đếm cho BlurPool.

Em gọi `switch_to_deploy()` trên bản sao đã chuyển sang `eval()` để gộp các nhánh RepMSDW. Độ trễ của V9 giảm 8,52%, từ 13,17 xuống 12,05 ms/ảnh. Không có dự đoán nào đổi nhãn trong 8.136 lượt kiểm tra trên 7 tập × 3 seed. Tổng này tính cả hai tập Blur thành phần và tập gộp. Độ lệch logit tuyệt đối lớn nhất trên T4 là 0,000105.

## 6. Kết luận

Trong ba lần chạy, V9 đạt điểm trung bình cao hơn V8 trên Clean, Glare và Enriched. Riêng với mục tiêu ban đầu là cải thiện Blur, em chưa đạt được mức 65%. Lỗi cần xem tiếp là nhầm vết nứt nhỏ với vảy cán, đặc biệt khi ảnh bị mờ 11 px.

Em đã biết điểm Blur của V8 khi đặt mục tiêu cho V9. Vì vậy, kết quả trên là một so sánh thăm dò. Để kiểm tra khả năng tổng quát hóa, bước tiếp theo là giữ nguyên mô hình và đánh giá trên một bộ ảnh mờ độc lập mà nhóm chưa dùng để lựa chọn phương án.

[Notebook kết quả](../notebooks/03_Results_MobileViT_S_V9.ipynb) · [Báo cáo V9 ngoại tuyến](Bao_cao_MobileViT_S_V9_Clean.html) · [Dữ liệu cho nhóm](unified_4models/) · [Kết quả Kaggle gốc](../experiments/v9_clean/results/) · [Báo cáo V8](v8/)
