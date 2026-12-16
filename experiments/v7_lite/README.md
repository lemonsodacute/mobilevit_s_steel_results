# MobileViT-S V7 Lite

[Notebook có sẵn kết quả](18_Results_MobileViT_S_V7_Lite.ipynb) · [HTML ngoại tuyến](Bao_cao_MobileViT_S_V7_Lite.html) · [Notebook train](17_MobileViT_S_V7_Lite_Kaggle.ipynb) · [Mô hình](trial/src/models/mobilevit_s_variants.py) · [Cấu hình](trial/configs/mobilevit_s.yaml)

[Checkpoint](results/checkpoints/) · [240 JSON](results/histories/) · [Đánh giá](results/evaluation/) · [Bốn tập](results/macro_f1.csv) · [Bảy tập](results/summary.csv) · [Theo seed](results/metrics.csv) · [Môi trường](results/environment.json) · [Kiểm tra dữ liệu](results/lite_data_audit.json)

## Kết quả trên Kaggle Tesla T4

Blur gộp đạt 54,22 ± 7,30% Macro-F1, chưa vượt mục tiêu trung bình 65%. So với V7 Clean, chênh lệch là -1,57 điểm phần trăm. Có 1/3 seed tăng điểm.

Macro-F1 (%) trên sáu lớp, trung bình ± độ lệch chuẩn mẫu (ddof=1). Ba seed đều học từ đầu đủ 80 epoch. Chọn trọng số có Macro-F1 validation cao nhất, ưu tiên validation loss thấp hơn khi hòa trong dung sai 0,00001 trên thang 0–1. Chốt cả ba checkpoint trước khi chấm test.

| Seed | Best epoch | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|---:|
| 42 | 14 | 98,89 | 90,13 | 81,58 | 62,33 |
| 123 | 47 | 99,45 | 97,24 | 86,41 | 48,17 |
| 2026 | 61 | 98,89 | 97,23 | 86,62 | 52,15 |
| Mean ± Std | — | 99,08 ± 0,32 | 94,87 ± 4,10 | 84,87 ± 2,85 | 54,22 ± 7,30 |

## So sánh với V7 Clean

| Tập | Ảnh / seed | V7 Clean | V7 Lite | Δ (điểm %) |
|---|---:|---:|---:|---:|
| Validation | 342 | 96,77 ± 0,51 | 96,59 ± 0,94 | -0,18 |
| Clean | 360 | 99,45 ± 0,48 | 99,08 ± 0,32 | -0,37 |
| Glare | 360 | 96,95 ± 0,83 | 94,87 ± 4,10 | -2,08 |
| Enriched | 210 | 87,06 ± 1,08 | 84,87 ± 2,85 | -2,19 |
| Blur | 720 | 55,79 ± 5,05 | 54,22 ± 7,30 | -1,57 |
| Blur 7 px | 360 | 62,83 ± 4,30 | 60,71 ± 6,57 | -2,12 |
| Blur 11 px | 360 | 48,23 ± 6,68 | 47,40 ± 8,61 | -0,84 |

Blur gộp tính trên 720 dự đoán mỗi seed, gồm 360 ảnh 7 px và 360 ảnh 11 px. Hai mức nhòe và Glare cùng xuất phát từ Clean. Tính Macro-F1 sau khi gộp ma trận nhầm lẫn của hai mức nhòe. Tính mọi chênh lệch trước khi làm tròn.

Chênh lệch Blur theo thứ tự seed 42, 123 và 2026 là +10,56, -5,96, -9,31 điểm phần trăm. Thí nghiệm này được đề xuất sau khi đã xem kết quả V7. Cỡ mẫu ba seed chỉ cho phép mô tả biến động quan sát được. V6 Clean vẫn là đối chứng đúng kiến trúc nhóm yêu cầu.

## Khi ảnh bị nhòe

Trong 360 lượt dự đoán crazing trên ảnh nhòe, mô hình nhận đúng 0 lượt. Lỗi thường gặp nhất của lớp này là nhầm sang rolled-in_scale (229 lượt). Mỗi ảnh được chấm bởi ba mô hình nên đây là số lượt dự đoán. Bảng dưới ghi F1 theo lớp, trung bình ba seed.

| Lớp | V7 Clean gộp | V7 Lite gộp | Δ (điểm %) | V7 Lite 7 px | V7 Lite 11 px |
|---|---:|---:|---:|---:|---:|
| crazing | 0,00 | 0,00 | +0,00 | 0,00 | 0,00 |
| inclusion | 68,61 | 68,73 | +0,12 | 79,55 | 60,56 |
| patches | 51,62 | 44,26 | -7,36 | 54,48 | 31,59 |
| pitted_surface | 54,27 | 53,27 | -1,01 | 61,94 | 43,08 |
| rolled-in_scale | 66,28 | 66,85 | +0,57 | 74,23 | 58,91 |
| scratches | 93,94 | 92,19 | -1,75 | 94,08 | 90,23 |

![F1 theo lớp trên Blur gộp](blur.png)

F1 theo lớp trên Blur gộp.

## Quá trình học

Ở 10 epoch cuối, chênh lệch accuracy train trừ validation trung bình là 4,09 điểm phần trăm, so với 3,78 của V7 Clean. Macro-F1 validation cùng giai đoạn đạt 95,88% so với 96,20%. Epoch tốt nhất chỉ là mốc lựa chọn bằng validation. Chỉ riêng mốc này chưa chứng minh học thuộc hay rò rỉ dữ liệu.

![Dấu chấm chỉ checkpoint được chọn theo validation](learning.png)

Dấu chấm chỉ checkpoint được chọn theo validation.

## V7 Lite thay đổi điều gì?

Khối MobileViT kết hợp đặc trưng cục bộ với quan hệ giữa các vùng ảnh. Hai tầng đầu của cụm đa tỉ lệ nhận bản đồ 28×28 và 14×14, vẫn dùng nhánh depthwise 7×7. Tầng cuối 7×7 chỉ dùng nhánh 3×3 và 5×5 để tránh phần đệm lớn tại góc của nhánh 7×7.

Cổng ghép mean/std dùng hai lớp tuyến tính 768 → 64 → 640, SiLU và dropout 0,20. Số tham số ở cổng giảm từ 492.160 còn 90.816. Hệ số ghép khởi tạo ở 0,35. Nhánh ResCA lấy trung bình đầu vào và đầu ra chú ý, giới hạn hệ số trong khoảng 0,5–1. Tổng cộng giảm 409.184 tham số so với V7 Clean.

Ba thay đổi được thử cùng nhau nên chưa thể tách tác động từng phần. V7 Lite dùng ảnh đầu vào gốc theo Clean và không tích hợp BlurPool. YAML và cấu hình train Kaggle đều bật cache_in_ram cho ảnh uint8.

THOP đo 5.6154 M tham số và 1.4425 G MACs. V7 Clean dùng 1.4433 G MACs. Độ trễ trên Kaggle Tesla T4 là 12,19 ± 0,16 ms/ảnh với batch 1, 100 lượt làm nóng và 300 lượt đo mỗi seed. timm 1.0.32, PyTorch 2.14.1+cu130.

## Điều kiện thí nghiệm

ROI roi224-v1.0.0.zip, fusion_3ch, 224 × 224. Dùng đúng 6.600 dòng train_aug.csv đã tăng cường ngoại tuyến. Có một cặp ảnh patches giống nhau trong train. Kiểm tra theo mã ảnh gốc, pixel và phép biến đổi D4 không phát hiện trùng giữa các phân vùng train, validation và test gốc.

AdamW, LR 0,001, weight decay 0,0005, warmup 5 epoch rồi cosine với eta_min 0,00001. Batch 32, AMP FP16, dropout 0,20, CrossEntropyLoss với label smoothing 0,05, ba nguồn cùng trọng số 1. Tắt tăng cường trực tuyến, EMA và dừng sớm.

## Tái lập và kiểm tra

Từ gốc repo, chạy `python experiments/v7_lite/verify_results.py` để kiểm tra SHA-256, 240 JSON, lịch sử lựa chọn checkpoint, đầu ra mô hình và số liệu bảy tập. Dùng môi trường trong [environment.json](results/environment.json) và các thư viện liệt kê trong notebook 17. Tạo lại báo cáo bằng `python experiments/v7_lite/build_report.py` với matplotlib và nbformat.

Notebook 17 mặc định ở TRAIN. Muốn chạy lại, chọn Tesla T4, bật Internet hoặc chuẩn bị trước gói phụ thuộc và ROI đúng mã băm. Chọn Save Version → Save & Run All. RESUME cần thư mục v7_lite_clean của chính phiên này với transfer.json và seed*/last.pth. Thư mục results chỉ chứa ba checkpoint tốt nhất để đánh giá.

Xem [đối chiếu V6 và V7](../REVIEW_V6_V7.md) để phân biệt các số liệu đo được với giả thuyết kiến trúc.
