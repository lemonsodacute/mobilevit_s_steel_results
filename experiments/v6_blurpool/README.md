# MobileViT-S V6 BlurPool

[Notebook có sẵn kết quả](16_Results_MobileViT_S_V6_BlurPool.ipynb) · [HTML ngoại tuyến](Bao_cao_MobileViT_S_V6_BlurPool.html) · [Notebook train](15_MobileViT_S_V6_BlurPool_Kaggle.ipynb) · [Mô hình](trial/src/models/mobilevit_s_variants.py) · [Cấu hình](trial/configs/mobilevit_s.yaml)

[Checkpoint](results/checkpoints/) · [240 JSON](results/histories/) · [Đánh giá](results/evaluation/) · [Bốn tập](results/macro_f1.csv) · [Bảy tập](results/summary.csv) · [Theo seed](results/metrics.csv) · [Môi trường](results/environment.json) · [Kiểm tra dữ liệu](results/bp_data_audit.json)

## Kết quả trên Kaggle Tesla T4

Blur gộp đạt 61,23 ± 2,66% Macro-F1, chưa vượt mục tiêu trung bình 65%. So với V6 Clean, chênh lệch là +2,41 điểm phần trăm. Có 2/3 seed tăng điểm.

Macro-F1 (%) trên sáu lớp, trung bình ± độ lệch chuẩn mẫu (ddof=1). Ba seed đều học từ đầu đủ 80 epoch. Chọn trọng số có Macro-F1 validation cao nhất, ưu tiên validation loss thấp hơn khi hòa trong dung sai 0,00001 trên thang 0–1. Chốt cả ba checkpoint trước khi chấm test.

| Seed | Best epoch | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|---:|
| 42 | 44 | 99,17 | 98,06 | 90,03 | 59,14 |
| 123 | 50 | 99,72 | 98,34 | 92,81 | 60,33 |
| 2026 | 46 | 99,72 | 98,61 | 89,48 | 64,23 |
| Mean ± Std | — | 99,54 ± 0,32 | 98,34 ± 0,27 | 90,77 ± 1,79 | 61,23 ± 2,66 |

## So sánh với V6 Clean

| Tập | Ảnh / seed | V6 Clean | V6 BlurPool | Δ (điểm %) |
|---|---:|---:|---:|---:|
| Validation | 342 | 96,98 ± 0,44 | 98,05 ± 0,45 | +1,07 |
| Clean | 360 | 99,08 ± 0,42 | 99,54 ± 0,32 | +0,46 |
| Glare | 360 | 97,05 ± 0,42 | 98,34 ± 0,27 | +1,28 |
| Enriched | 210 | 85,73 ± 1,45 | 90,77 ± 1,79 | +5,04 |
| Blur | 720 | 58,82 ± 7,20 | 61,23 ± 2,66 | +2,41 |
| Blur 7 px | 360 | 68,66 ± 5,31 | 72,08 ± 4,41 | +3,41 |
| Blur 11 px | 360 | 48,43 ± 9,28 | 48,79 ± 2,88 | +0,36 |

Blur gộp tính trên 720 dự đoán mỗi seed, gồm 360 ảnh 7 px và 360 ảnh 11 px. Hai mức nhòe và Glare cùng xuất phát từ Clean. Tính Macro-F1 sau khi gộp ma trận nhầm lẫn của hai mức nhòe. Tính mọi chênh lệch trước khi làm tròn.

Chênh lệch Blur theo thứ tự seed 42, 123 và 2026 là +0,63, -5,85, +12,44 điểm phần trăm. Thí nghiệm này được đề xuất sau khi đã xem kết quả V6. Cỡ mẫu ba seed chỉ cho phép mô tả biến động quan sát được. V6 Clean vẫn là đối chứng đúng kiến trúc nhóm yêu cầu.

## Khi ảnh bị nhòe

Trong 360 lượt dự đoán crazing trên ảnh nhòe, mô hình nhận đúng 33 lượt. Lỗi thường gặp nhất của lớp này là nhầm sang rolled-in_scale (290 lượt). Mỗi ảnh được chấm bởi ba mô hình nên đây là số lượt dự đoán. Bảng dưới ghi F1 theo lớp, trung bình ba seed.

| Lớp | V6 Clean gộp | BlurPool gộp | Δ (điểm %) | BlurPool 7 px | BlurPool 11 px |
|---|---:|---:|---:|---:|---:|
| crazing | 4,23 | 16,60 | +12,37 | 30,35 | 0,00 |
| inclusion | 69,34 | 66,61 | -2,74 | 76,96 | 58,84 |
| patches | 72,14 | 61,68 | -10,46 | 78,75 | 38,82 |
| pitted_surface | 55,69 | 61,63 | +5,94 | 77,18 | 42,57 |
| rolled-in_scale | 61,04 | 65,07 | +4,02 | 71,78 | 58,40 |
| scratches | 90,49 | 95,80 | +5,31 | 97,42 | 94,11 |

![F1 theo lớp trên Blur gộp](blur.png)

F1 theo lớp trên Blur gộp.

## Quá trình học

Ở 10 epoch cuối, chênh lệch accuracy train trừ validation trung bình là 2,72 điểm phần trăm, so với 4,00 của V6 Clean. Macro-F1 validation cùng giai đoạn đạt 97,25% so với 95,98%. Epoch tốt nhất chỉ là mốc lựa chọn bằng validation. Chỉ riêng mốc này chưa chứng minh học thuộc hay rò rỉ dữ liệu.

![Dấu chấm chỉ checkpoint được chọn theo validation](learning.png)

Dấu chấm chỉ checkpoint được chọn theo validation.

## BlurPool thay đổi điều gì?

V6 giữ khối MV2 và MobileViT để kết hợp chi tiết cục bộ với quan hệ giữa các vùng ảnh. Các nhánh đa tỉ lệ, SE, ResCA và phép ghép mean/std từ 768 về 640 chiều với hệ số 0,35 vẫn giữ nguyên.

Tại năm vị trí giảm kích thước, tích chập chạy với stride 1. Từng kênh đặc trưng qua bộ lọc nhị thức đối xứng cố định rồi lấy mẫu cách hai. Stem dùng 5×5, bốn vị trí sau dùng 3×3. Cách này nhằm hạn chế nhiễu do lấy mẫu thưa nhưng cũng có thể làm yếu vết nứt mảnh. Không đưa ảnh nhòe chuyển động 7 hay 11 px vào train.

THOP đo 5.5136 M tham số và 1.4840 G MACs, tính cả lọc theo kênh. V6 Clean dùng 1.4375 G MACs. Độ trễ trên Kaggle Tesla T4 là 12,53 ± 0,09 ms/ảnh với batch 1, 100 lượt làm nóng và 300 lượt đo mỗi seed. timm 1.0.32, PyTorch 2.14.1+cu130.

## Điều kiện thí nghiệm

ROI roi224-v1.0.0.zip, fusion_3ch, 224 × 224. Dùng đúng 6.600 dòng train_aug.csv đã tăng cường ngoại tuyến. Có một cặp ảnh patches giống nhau trong train. Kiểm tra theo mã ảnh gốc, pixel và phép biến đổi D4 không phát hiện trùng giữa các phân vùng train, validation và test gốc.

AdamW, LR 0,001, weight decay 0,0005, warmup 5 epoch rồi cosine với eta_min 0,00001. Batch 32, AMP FP16, dropout 0,20, CrossEntropyLoss với label smoothing 0,05, ba nguồn cùng trọng số 1. Tắt tăng cường trực tuyến, EMA và dừng sớm.

## Tái lập và kiểm tra

Từ gốc repo, chạy `python experiments/v6_blurpool/verify_results.py` để kiểm tra SHA-256, 240 JSON, lịch sử lựa chọn checkpoint, đầu ra mô hình và số liệu bảy tập. Dùng môi trường trong [environment.json](results/environment.json) và các thư viện liệt kê trong notebook 15. Tạo lại báo cáo bằng `python experiments/v6_blurpool/build_report.py` với matplotlib và nbformat.

Notebook 15 mặc định ở TRAIN. Muốn chạy lại, chọn Tesla T4, bật Internet hoặc chuẩn bị trước gói phụ thuộc và ROI đúng mã băm. Chọn Save Version → Save & Run All. RESUME cần thư mục v6_clean_bp của chính phiên này với transfer.json và seed*/last.pth. Thư mục results chỉ chứa ba checkpoint tốt nhất để đánh giá.

Tham khảo [mã giảm kích thước đặc trưng của Kiên](https://github.com/codebypython/vision-attention-ml/blob/ddd364af9cc894a3c84a6931490233762fcf962a/src/models/ca_ms_mobilenet_v2_v2.py).
