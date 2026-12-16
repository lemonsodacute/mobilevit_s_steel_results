# MobileViT-S V6 Clean · Giao thức chung

[Kaggle · V6 Clean](https://www.kaggle.com/code/chuanhlnguyn/mobilevit-s-v6-clean-3-seeds-80-epochs) · [Notebook 09 huấn luyện sạch](09_Train_MobileViT_S_V6_Kaggle.ipynb) · [Cấu hình](configs/mobilevit_s.yaml) · [Trainer](src/engine/trainer.py) · [Kiến trúc](src/models/mobilevit_s_variants.py) · [Bản lưu V6 có học nhòe](https://github.com/lemonsodacute/mobilevit_s_steel_results/tree/428a06d1de40ba25af06e859fb1340136d7db131/experiments/v6)

[Notebook kết quả](clean/11_Results_MobileViT_S_V6_Clean.ipynb) · [Báo cáo HTML](clean/Bao_cao_MobileViT_S_V6_Clean.html) · [Checkpoint](clean/checkpoints/) · [Lịch sử](clean/histories/) · [Đánh giá](clean/evaluation/) · [Bảy tập](clean/summary.csv) · [Theo seed](clean/metrics.csv) · [Bốn tập](clean/macro_f1.csv)

| Seed | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|
| **Mean ± Std** | **99,08 ± 0,42** | **97,05 ± 0,42** | **85,73 ± 1,45** | **58,82 ± 7,20** |
| 42 | 99,44% | 96,69% | 84,06% | 58,51% |
| 123 | 98,62% | 97,51% | 86,54% | 66,17% |
| 2026 | 99,17% | 96,95% | 86,60% | 51,79% |

Macro-F1 (%) trên sáu lớp. V6 Clean đã chạy đủ 3 × 80 epoch. THOP đo 5,51 triệu tham số và 1,437 G MACs. Độ trễ suy luận trên Tesla T4 với batch 1 đạt 11,42 ± 0,11 ms/ảnh (100 lần làm nóng, 300 lần đo mỗi seed).

V6 Clean chỉ gặp nhòe chuyển động ngang ở bước đánh giá. Với mỗi seed, gộp dự đoán 7 px và 11 px thành 720 lượt trước khi tính Macro-F1. Không lấy trung bình hai điểm riêng. Blur và Glare cùng xuất phát từ 360 ảnh NEU Clean. Enriched gồm 140 ảnh Severstal và 70 ảnh X-SDD.

Blur là tập có mức dao động lớn nhất giữa ba seed. Trong 360 lượt đánh giá ảnh nứt chân chim bị nhòe, mô hình chỉ nhận đúng 8 lượt và nhầm 265 lượt thành vảy cán. Riêng mức 11 px, cả ba seed đều bỏ sót toàn bộ 180 lượt nứt chân chim. Trên Enriched, ba lớp rỗ, mảng và xước chiếm 77 trong 89 lượt sai. Nên kiểm tra khả năng giữ nét mảnh và các cặp nhầm này trên validation trước khi thử cải tiến tiếp theo.

**Tách hai thí nghiệm.** Dùng thư mục [clean/](clean/) cho bảng so sánh chung. Các tệp trực tiếp ở thư mục V6 như notebook 10, HTML, checkpoints/, histories/ và summary.csv thuộc lượt cũ có học nhòe. Notebook 09 dùng để huấn luyện lại V6 Clean.

## Chạy sạch trên Kaggle

1. Nhập notebook 09, bật Internet và T4, chọn **Save Version → Save & Run All**. Dùng một T4. Notebook tự lấy và kiểm tra `roi224-v1.0.0.zip` hoặc đọc ZIP đã gắn vào Input. Chạy thử lưu và nạp trên thư mục tạm, sau đó huấn luyện từ đầu từng seed 42, 123 và 2026.
2. Dùng cùng kiến trúc `MobileViTSVariant("mobilevit_s_v6")`. Giữ MS, SE, ResCA sau ba tầng 2, 3, 4 và ghép mean/std 768 → 640. Chỉ dùng 6.600 mẫu đã tăng cường ngoại tuyến trong `train_aug.csv`, fusion_3ch 224 × 224. Không tạo nhòe, lật, chuyển vị, cắt hay đổi tương phản trong lúc học. Cả ba nguồn có trọng số 1. Không tạo bản EMA.
3. Mỗi seed học 80 epoch, batch vật lý 32, FP16, AdamW với LR 0,001, weight decay 0,0005, warmup 5 epoch và cosine về gần 0,00001. CrossEntropyLoss dùng label smoothing 0,05. Chọn trực tiếp trọng số theo Macro-F1 validation cao nhất, chênh lệch ≤ 0,00001 thì ưu tiên loss thấp hơn. Chỉ đánh giá test khi chốt cả ba seed.
4. Muốn tiếp tục, gắn đầu ra `v6_clean/` đã lưu, chọn RESUME và trỏ RESUME_DIR tới thư mục chứa `transfer.json` và `seed*/last.pth`. Resume yêu cầu đúng mã và cấu hình sạch. Best chỉ phục vụ đánh giá.

## Tệp đầu ra của V6 Clean

- `checkpoints/mobilevit_s_v6_seed{42,123,2026}_best.pth` chứa model_state_dict, norm_mean, norm_std và model_kwargs. Kiểm tra strict=True, logits (2,6) và đặc trưng (2,640).
- `histories/*_history.json` chứa đủ 80 epoch mỗi seed. Ngoài ra có 240 JSON riêng và `histories/all_epochs.json`.
- `evaluation/*_evaluation.json`, `metrics.csv` (21 hàng) và `summary.csv` (7 hàng, trung bình và độ lệch chuẩn mẫu ddof=1) gồm val, test_neu_clean, test_enriched, test_glare, test_blur_7px, test_blur_11px và test_blur. Params (M), MACs (G) theo THOP và độ trễ GPU (ms, batch 1, 100 lần làm nóng và 300 lần đo trên T4) được đo mỗi seed rồi ghi lại ở các hàng của seed đó.
- `macro_f1.csv` là bảng chính bốn cột Clean, Glare, Enriched, Blur. **Blur chỉ dùng để đánh giá**. Gộp ma trận hai mức 7 và 11 px của cùng seed trước khi tính Macro-F1 trên 720 ảnh, sau đó lấy trung bình ba seed. Glare và Blur đều sinh từ 360 ảnh Clean. Không cộng các tập thành một điểm chung.

## Kết quả lưu trữ · V6 có học nhòe

[Notebook xem kết quả](10_Results_MobileViT_S_V6.ipynb) · [Báo cáo HTML](Bao_cao_MobileViT_S_V6.html) · [Checkpoint](checkpoints/) · [240 JSON](histories/) · [Bộ số liệu test](evaluation/) · [Phân tích mô hình](analysis.md) · [Macro-F1 theo seed](macro_f1.csv)

Mỗi seed được chấm riêng bằng Macro-F1 của sáu lớp. Bảng ghi phần trăm, trung bình và độ lệch chuẩn mẫu của ba seed 42, 123 và 2026. Các phép tính dùng số chưa làm tròn.

| Seed | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|
| **Trung bình** | **99,26%** | **97,41%** | **89,55%** | **99,07%** |
| 42 | 99,44% | 96,67% | 89,91% | 99,30% |
| 123 | 99,17% | 97,78% | 89,47% | 99,17% |
| 2026 | 99,16% | 97,78% | 89,27% | 98,75% |
| Độ lệch chuẩn mẫu | 0,16% | 0,64% | 0,32% | 0,29% |

Clean gồm 360 ảnh NEU. Glare là 360 bản tạo chói từ các ảnh Clean. Enriched gồm 140 ảnh Severstal và 70 ảnh X-SDD. Blur gồm 720 bản nhòe từ cùng 360 ảnh Clean. Do các tập có chung ảnh gốc, không lấy trung bình bốn cột để xếp hạng.

## Cách đọc điểm Blur

Với mỗi seed, gộp 360 dự đoán nhòe 7 px và 360 dự đoán nhòe 11 px thành một ma trận nhầm lẫn. Từ ma trận này, tính F1 từng lớp rồi lấy trung bình sáu lớp. Cuối cùng lấy trung bình Macro-F1 của ba seed. Cách tính này khác với lấy trung bình hai điểm F1 riêng của 7 px và 11 px.

V6 tạo nhòe chuyển động ngang trên ảnh train với xác suất 36% (18% cho 7 px, 18% cho 11 px), trước khi tính lại CLAHE và Sobel. Phép chuyển vị tiếp theo có thể đổi hướng nhòe. Loại nhòe và hai độ dài ban đầu trùng với Test_Blur. Ảnh test được giữ riêng và không dùng để cập nhật trọng số hoặc chọn checkpoint.

Điểm Blur 99,07% phản ánh khả năng xử lý dạng nhiễu đã gặp khi học. Khi so sánh, cần tách V6 khỏi nhóm huấn luyện sạch và ghi riêng các mô hình học với Gaussian hoặc defocus. Chênh lệch phản ánh cả kiến trúc lẫn cách huấn luyện. Kết quả test của các phiên bản trước đã gợi ý cải tiến V6, nên cần một tập độc lập để kiểm chứng khả năng xử lý nhiễu mới.

## Huấn luyện và phân tích lỗi

Ba lượt huấn luyện từ đầu trên 6.600 mẫu, mỗi lượt 80 epoch, batch 32, AMP FP16 trên Tesla T4. Chọn trọng số EMA theo Macro-F1 trên 342 ảnh validation, ưu tiên loss thấp hơn khi hòa. Epoch tốt nhất lần lượt là 66, 70 và 40. Chỉ đánh giá test sau khi đã chốt cả ba checkpoint.

Enriched có Macro-F1 thấp nhất, đạt 89,55%. Trong 65 lượt dự đoán sai của ba seed, có 24 lượt thuộc lớp xước, 23 lượt rỗ và 14 lượt mảng. Riêng rỗ và xước bị nhầm qua lại 24 lượt. Đây là các lớp cần xem lại trên train và validation.

![Số lượt theo lớp trên bốn tập](confusion.png)

![Quá trình huấn luyện](learning_curves.png)

## Kiểm tra tệp đã công bố

Sau khi tải nhánh này và cài các thư viện trong [environment.json](environment.json), chạy `python experiments/v6/verify_v6.py` từ thư mục gốc. Script kiểm tra SHA-256, nạp ba checkpoint trên CPU bằng `weights_only=True` và `strict=True`, xác nhận kích thước đầu ra, đối chiếu từng JSON với lịch sử và tính lại Macro-F1 của bốn tập từ ma trận nhầm lẫn, đối chiếu với macro_f1.csv và kiểm tra các số liệu gốc. Các tệp `summary.csv`, `metrics.csv` và `v6_accuracy.json` giữ nguyên dữ liệu lịch sử để đối chiếu. Thư mục `experiments/v6` chứa toàn bộ kết quả V6. Thư mục gốc vẫn giữ báo cáo V4.

Khi nạp checkpoint V6, sử dụng `src/models` trong thư mục V6 như trong [verify_v6.py](verify_v6.py). Mô hình V6 có thêm lớp nên cần mã V6 tương ứng.
