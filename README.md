# MobileViT-S V8 Clean cho phân loại khuyết tật bề mặt thép

**Lê Nguyễn Châu Anh** · 6 lớp · 3 seed × 80 epoch · Kaggle Tesla T4

[![Demo trên Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lemonsodacute/mobilevit_s_steel_results/blob/main/notebooks/02_Demo_Upload_Inspect.ipynb)
[![Train trên Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/lemonsodacute/mobilevit_s_steel_results/blob/main/notebooks/01_Train_Pipeline.ipynb)
[![MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Xem kết quả ba seed](notebooks/03_Results_MobileViT_S_V8.ipynb) · [Báo cáo PDF](reports/Bao_Cao_Do_An.pdf) · [Word](reports/ML_report_final.docx) · [Đọc trên GitHub](reports/Bao_Cao_Do_An.md) · [Bảng cho nhóm](reports/unified_4models/)

V8 dùng [RepMSDW của Kiên](NOTICE.md) ở ba tầng cuối của V6 BlurPool. **Blur gộp đạt 64,14 ± 6,53% Macro-F1**, tăng 2,91 điểm phần trăm so với V6 BlurPool. Enriched giảm 1,19 điểm. Hai seed vượt 65% trên Blur nhưng trung bình ba seed còn thấp hơn mục tiêu 0,86 điểm.

![Kiến trúc MobileViT-S V8 Clean](reports/figures/fig01_architecture_overview.png)

## 1. Kết quả theo giao thức Clean

Macro-F1 (%) trên sáu lớp, trung bình ± độ lệch chuẩn mẫu của ba seed. Mỗi lần chạy dùng 6.600 mẫu train_aug, batch 32, khởi tạo ngẫu nhiên và cùng manifest. Tắt tăng cường trực tuyến, BlurAug và EMA. Ba nguồn dùng cùng trọng số. Chọn checkpoint bằng validation.

| Phiên bản | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|
| [V6 Clean · đối chứng nhóm](experiments/v6/clean/) | 99,08 ± 0,42 | 97,05 ± 0,42 | 85,73 ± 1,45 | 58,82 ± 7,20 |
| [V6 BlurPool · thử nghiệm](experiments/v6_blurpool/) | 99,54 ± 0,32 | 98,34 ± 0,27 | 90,77 ± 1,79 | 61,23 ± 2,66 |
| [V7 Clean · bản gốc](experiments/v7/) | 99,45 ± 0,48 | 96,95 ± 0,83 | 87,06 ± 1,08 | 55,79 ± 5,05 |
| [V7 Lite · bản sửa](experiments/v7_lite/) | 99,08 ± 0,32 | 94,87 ± 4,10 | 84,87 ± 2,85 | 54,22 ± 7,30 |
| [V8 Clean · RepMSDW](experiments/v8_clean/) | 99,26 ± 0,32 | 98,33 ± 0,55 | 89,58 ± 2,69 | 64,14 ± 6,53 |

**V6 Clean** là đối chứng theo kiến trúc nhóm đã chốt. V8 là thí nghiệm bổ sung sau khi đã xem kết quả của các phiên bản trước. [Xem đủ bảy tập](reports/tables/table4_stress_test.md) và [so sánh năm phiên bản](reports/tables/table2_main_comparison.md).

| Chi phí V8 chưa gộp nhánh | Kết quả |
|---|---:|
| Params (M) | 5,5213 |
| MACs (G), THOP | 1,4873 |
| Tesla T4, batch 1 (ms/ảnh) | 12,70 ± 0,09 |
| Validation Macro-F1 (%) | 98,05 ± 0,16 |

## 2. Tải checkpoint và lịch sử

| Seed | Epoch được chọn | Clean | Glare | Enriched | Blur | Tệp |
|---:|---:|---:|---:|---:|---:|---|
| 42 | 55 | 99,44 | 98,33 | 89,49 | 69,49 | [Trọng số](checkpoints/mobilevit_s_v8_seed42_best.pth) · [Lịch sử](histories/mobilevit_s_v8_seed42_history.json) · [Kết quả](evaluation/mobilevit_s_v8_seed42_evaluation.json) |
| 123 | 50 | 99,44 | 98,89 | 92,32 | 56,86 | [Trọng số](checkpoints/mobilevit_s_v8_seed123_best.pth) · [Lịch sử](histories/mobilevit_s_v8_seed123_history.json) · [Kết quả](evaluation/mobilevit_s_v8_seed123_evaluation.json) |
| 2026 | 25 | 98,88 | 97,78 | 86,94 | 66,07 | [Trọng số](checkpoints/mobilevit_s_v8_seed2026_best.pth) · [Lịch sử](histories/mobilevit_s_v8_seed2026_history.json) · [Kết quả](evaluation/mobilevit_s_v8_seed2026_evaluation.json) |

[240 JSON từng epoch](histories/) · [Lịch sử gộp](histories/all_epochs.json) · [21 dòng theo seed](metrics.csv) · [Trung bình và độ lệch chuẩn](summary.csv) · [SHA-256](ARTIFACTS_SHA256.json)

## 3. Chạy thử và huấn luyện

| Notebook | Cách dùng |
|---|---|
| [01 Train Pipeline](notebooks/01_Train_Pipeline.ipynb) | Trên Kaggle, chọn GPU T4, bật Internet, chọn TRAIN rồi Save Version → Save & Run All. Notebook tải ROI đã khóa, kiểm tra dữ liệu, chạy ba seed và xuất V8_Clean_7splits.zip. |
| [02 Demo Upload Inspect](notebooks/02_Demo_Upload_Inspect.ipynb) | Chạy trên CPU với ảnh mẫu hoặc chọn UPLOAD trên Colab để thử ảnh riêng. Có sẵn Grad-CAM cho ảnh gốc, chói và hai mức nhòe. |
| [03 Kết quả V8](notebooks/03_Results_MobileViT_S_V8.ipynb) | Mở ngay trên GitHub. Các bảng và hình đã được lưu, có thể tính lại Macro-F1 ngoại tuyến. |

Cài cặp torch và torchvision phù hợp trên máy trước khi chạy các lệnh sau ở thư mục gốc. Xem [môi trường Kaggle](environment.json) và [cấu hình](configs/default.yaml).

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python verify_results.py
```

Ví dụ nạp seed 42 bằng CPU với kiểm tra SHA-256 và strict=True.

```python
import torch
from scripts.inspect_v8 import load

model, checkpoint = load(42)
x = torch.zeros(2, 3, 224, 224)
with torch.inference_mode():
    print(model(x).shape)                   # (2, 6)
    print(model.extract_features(x).shape)  # (2, 640)
```

Với một ROI thật, chạy `python scripts/inspect_v8.py roi.png --seed 42`. Kết quả lưu ở `v8_demo.png`. Notebook 01 ở chế độ RESUME cần last.pth từ thư mục làm việc Kaggle. Các tệp best.pth dùng cho đánh giá.

## 4. Đọc kết quả Blur

Hai ma trận nhầm lẫn của 360 ảnh 7 px và 360 ảnh 11 px được cộng trước khi tính Macro-F1 từng seed. Điểm trung bình đạt 73,87% ở 7 px và 53,46% ở 11 px. Với crazing, cả ba seed đều không nhận đúng ảnh nào ở 11 px.

![Ảnh NEU và Grad-CAM của bốn điều kiện trên cùng một ROI](reports/figures/fig10_gradcam_example.png)

Seed 42 nhận đúng crazing trên ảnh gốc. Sau khi làm nhòe, dự đoán chuyển thành rolled-in_scale. Hình minh họa một ROI. Xem [ma trận nhầm lẫn](reports/figures/fig06_confusion_matrices_comparison.png) và [F1 theo lớp](reports/tables/table5_per_class_metrics.md) để đánh giá toàn tập.

## 5. Cấu trúc và tái lập

- [Mô hình](src/models/mobilevit_s_variants.py), [RepMSDW](src/models/rep_ms_dw.py), [huấn luyện](src/engine/), [tiền xử lý](src/datasets/) và [đánh giá](src/evaluation/).
- [Thiết kế](DESIGN.md), [giao thức Clean](docs/01_TECHNICAL_DESIGN_AND_CONTRACT.md), [manifest](data/processed/manifests/) và [kiểm tra dữ liệu](reports/tables/v8_data_audit.json).
- [Báo cáo và năm bảng](reports/) dạng CSV, JSON, Markdown. Chạy `python scripts/generate_all_results.py` và `python scripts/generate_figures.py` để tạo lại bảng và hình tổng hợp. [Mã tạo báo cáo](scripts/build_report.py) cần python-docx, Pillow, reportlab và phông Times New Roman.
- [Bản V8 gốc](experiments/v8_clean/) giữ nguyên gói nguồn, checkpoint và kết quả Kaggle. Các tệp V8 tại thư mục gốc được kiểm tra với bản lưu này.
- [V6 Clean](experiments/v6/clean/) · [V6 BlurPool](experiments/v6_blurpool/) · [V7 Clean](experiments/v7/) · [V7 Lite](experiments/v7_lite/) · [Phân tích V6 và V7](experiments/REVIEW_V6_V7.md).
- [V4](experiments/v4/README_V4.md) · [V5](experiments/v5/) · [V6 có BlurAug](experiments/v6/10_Results_MobileViT_S_V6.ipynb). V6 có BlurAug dùng nhiễu tương tự Test_Blur khi huấn luyện nên được tách khỏi bảng Clean.

Mã nguồn dựa trên [pipeline của Kiên](https://github.com/codebypython/vision-attention-ml) theo [giấy phép MIT](LICENSE).
