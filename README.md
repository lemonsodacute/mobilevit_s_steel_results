# MobileViT-S V9 Clean cho phân loại khuyết tật bề mặt thép

**Lê Nguyễn Châu Anh** · 6 lớp · 3 seed × 80 epoch · Kaggle Tesla T4

[![Demo trên Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lemonsodacute/mobilevit_s_steel_results/blob/main/notebooks/02_Demo_Upload_Inspect.ipynb)
[![Train trên Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/lemonsodacute/mobilevit_s_steel_results/blob/main/notebooks/01_Train_Pipeline.ipynb)
[![Kết quả trên Colab](https://img.shields.io/badge/Colab-Results_V9-14675e)](https://colab.research.google.com/github/lemonsodacute/mobilevit_s_steel_results/blob/main/notebooks/03_Results_MobileViT_S_V9.ipynb)
[![MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Xem kết quả V9 đã chạy](notebooks/03_Results_MobileViT_S_V9.ipynb) · [Báo cáo](reports/Bao_Cao_Do_An.md) · [Tệp cho nhóm](reports/unified_4models/) · [V8 đã lưu](experiments/v8_clean/)

**V9 đạt 91,88% Macro-F1 trên Enriched**, tăng 2,30 điểm phần trăm so với V8. Clean và Glare cũng tăng. Trên 720 ảnh Blur, V9 đạt **63,65 ± 4,13%**, giảm 0,49 điểm và còn thiếu 1,35 điểm để đạt 65%. Cả hai phiên bản đều được chấm trên cùng ba seed.

## 1. Kiến trúc và dữ liệu

- **Một thay đổi so với V8.** V9 thêm DropPath 0,05 sau phép chiếu của nhánh dư đa tỉ lệ tại stages 2, 3 và 4. Trong lúc train, mỗi mẫu có 5% khả năng bỏ qua nhánh này ở mỗi khối. Đường tắt vẫn truyền đặc trưng. DropPath tắt khi suy luận.
- **Mô hình.** Giữ MobileViT-S, BlurPool, [RepMSDW của Kiên](NOTICE.md), SE, ResCA và nhánh ghép trung bình cùng độ lệch chuẩn từ ba tầng. Đầu phân loại có sáu lớp. [Xem thiết kế](DESIGN.md).
- **Dữ liệu.** Dùng 6.600 mẫu train_aug của NEU-DET, Severstal và X-SDD từ [bộ ROI của nhóm](https://github.com/codebypython/vision-attention-ml/releases/tag/v1.0.0). Ba kênh gồm ảnh xám, CLAHE và biên Sobel sau lọc song phương. [Kiểm tra dữ liệu](reports/tables/v9_data_audit.json) ghi nhận một cặp trùng pixel trong train, không có trùng chéo giữa train, validation, Clean và Enriched.

![Kiến trúc MobileViT-S V9 Clean](reports/figures/fig01_architecture_overview.png)

## 2. Kết quả theo giao thức Clean

Macro-F1 (%) trên sáu lớp, trung bình ± độ lệch chuẩn mẫu (ddof = 1) của các seed 42, 123 và 2026. Mỗi seed khởi tạo từ đầu, chạy đủ 80 epoch với batch 32, AdamW, AMP FP16, warmup 5 epoch rồi cosine. Giữ dropout 0,20 và label smoothing 0,05. Tắt tăng cường trực tuyến, BlurAug, trọng số theo nguồn và EMA. Chọn checkpoint bằng Macro-F1 validation, ưu tiên loss thấp hơn khi hòa.

| Phiên bản | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|
| [V6 Clean · đối chứng nhóm](experiments/v6/clean/) | 99,08 ± 0,42 | 97,05 ± 0,42 | 85,73 ± 1,45 | 58,82 ± 7,20 |
| [V6 BlurPool · thử nghiệm](experiments/v6_blurpool/) | 99,54 ± 0,32 | 98,34 ± 0,27 | 90,77 ± 1,79 | 61,23 ± 2,66 |
| [V7 Clean · bản gốc](experiments/v7/) | 99,45 ± 0,48 | 96,95 ± 0,83 | 87,06 ± 1,08 | 55,79 ± 5,05 |
| [V7 Lite · bản sửa](experiments/v7_lite/) | 99,08 ± 0,32 | 94,87 ± 4,10 | 84,87 ± 2,85 | 54,22 ± 7,30 |
| [V8 Clean · RepMSDW](experiments/v8_clean/) | 99,26 ± 0,32 | 98,33 ± 0,55 | 89,58 ± 2,69 | 64,14 ± 6,53 |
| **[V9 Clean · DropPath 0,05](experiments/v9_clean/)** | **99,72 ± 0,28** | **98,70 ± 0,32** | **91,88 ± 0,82** | **63,65 ± 4,13** |

V6 Clean là đối chứng theo kiến trúc nhóm đã chốt. V8 và V9 là thí nghiệm bổ sung. Vì kết quả Blur của V8 đã được xem trước khi đặt mục tiêu V9, cần thêm tập độc lập để xác nhận khả năng tổng quát hóa.

[Bảy tập đánh giá](reports/tables/table4_stress_test.md) · [Sáu phiên bản](reports/tables/table2_main_comparison.md) · [Chênh lệch theo seed](reports/tables/table3_arch_ablation.md) · [F1 từng lớp](reports/tables/table5_per_class_metrics.md)

### Tốc độ trên cùng phiên Tesla T4

| Mô hình | Params (M) | MACs (G) | Độ trễ (ms/ảnh) |
|---|---:|---:|---:|
| V8 gốc, đo lại | 5,5213 | 1,4873 | 12,60 ± 0,07 |
| V8 deploy, đo lại | 5,5105 | 1,4831 | 11,73 ± 0,08 |
| V9 gốc | 5,5213 | 1,4873 | 13,17 ± 0,59 |
| V9 deploy | 5,5105 | 1,4831 | 12,05 ± 0,03 |

Gọi `switch_to_deploy()` trên bản sao ở chế độ eval để gộp các nhánh RepMSDW. Độ trễ V9 giảm 8,52%. Không có nhãn nào thay đổi qua 8.136 lượt dự đoán, gồm cả tập con và tập Blur gộp. [Chi tiết phép đo](reports/tables/deployment.md) dùng batch 1, 100 lượt làm nóng và 300 lượt tính giờ. MACs tính bằng THOP có bộ đếm cho BlurPool. Phiên V8 ban đầu đo 12,70 ± 0,09 ms khi chưa gộp.

### Tải trọng số và lịch sử V9

| Seed | Best epoch | Clean | Glare | Enriched | Blur | Tệp |
|---:|---:|---:|---:|---:|---:|---|
| 42 | 70 | 100,00 | 98,89 | 92,83 | 66,42 | [Best](checkpoints/mobilevit_s_v9_seed42_best.pth) · [Deploy](deploy/mobilevit_s_v9_seed42_deploy.pth) · [JSON](histories/mobilevit_s_v9_seed42_history.json) · [Đánh giá](evaluation/mobilevit_s_v9_seed42_evaluation.json) |
| 123 | 72 | 99,72 | 98,89 | 91,43 | 58,91 | [Best](checkpoints/mobilevit_s_v9_seed123_best.pth) · [Deploy](deploy/mobilevit_s_v9_seed123_deploy.pth) · [JSON](histories/mobilevit_s_v9_seed123_history.json) · [Đánh giá](evaluation/mobilevit_s_v9_seed123_evaluation.json) |
| 2026 | 67 | 99,44 | 98,33 | 91,39 | 65,64 | [Best](checkpoints/mobilevit_s_v9_seed2026_best.pth) · [Deploy](deploy/mobilevit_s_v9_seed2026_deploy.pth) · [JSON](histories/mobilevit_s_v9_seed2026_history.json) · [Đánh giá](evaluation/mobilevit_s_v9_seed2026_evaluation.json) |

[240 JSON theo epoch](histories/) · [Lịch sử gộp](histories/all_epochs.json) · [21 dòng kết quả](metrics.csv) · [Thống kê](summary.csv) · [SHA-256](ARTIFACTS_SHA256.json)

## 3. Chạy nhanh

| Notebook | Cách dùng |
|---|---|
| [01 Train Pipeline](notebooks/01_Train_Pipeline.ipynb) | Mặc định VIEW. Trên Kaggle, chọn T4 và bật Internet. Chọn SMOKE để thử lưu, nạp. Chọn TRAIN rồi Save Version → Save & Run All để chạy nền ba seed. Gói đầu ra là V9_Clean_7splits.zip. |
| [02 Demo Upload Inspect](notebooks/02_Demo_Upload_Inspect.ipynb) | Mở trên Colab, chạy tất cả để xem Grad-CAM trên ảnh mẫu. Chọn UPLOAD = True để dùng ảnh riêng. Có thể chạy trên CPU. |
| [03 Kết quả V9](notebooks/03_Results_MobileViT_S_V9.ipynb) | Xem ngay bảng và biểu đồ trong GitHub. Chạy lại ngoại tuyến để tính điểm từ ma trận nhầm lẫn V8 và V9. |

Dùng RESUME khi có transfer.json và last.pth của cùng lượt chạy trong Kaggle Input. Checkpoint best và deploy dùng để đánh giá. [Notebook gốc đã chạy trên T4](experiments/v9_clean/21_MobileViT_S_V9_Clean_Kaggle.ipynb) giữ nguyên chế độ TRAIN.

### Cài đặt trên máy

Cài cặp PyTorch và torchvision phù hợp với máy. Tham khảo [môi trường Kaggle](environment.json) và [cấu hình](configs/default.yaml).

```bash
git clone https://github.com/lemonsodacute/mobilevit_s_steel_results.git
cd mobilevit_s_steel_results
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python verify_results.py
```

Nạp một checkpoint gốc đã kiểm tra SHA-256 và thử bản gộp trên CPU.

```python
import copy
import torch
from scripts.inspect_v9 import load

model, checkpoint = load(42)
deploy = copy.deepcopy(model).eval().switch_to_deploy()
x = torch.randn(2, 3, 224, 224)
with torch.inference_mode():
    print(model(x).shape)                   # (2, 6)
    print(model.extract_features(x).shape)  # (2, 640)
    torch.testing.assert_close(model(x), deploy(x), rtol=1e-4, atol=1e-4)
```

## 4. Ảnh nhòe và Grad-CAM

Blur được tính từ ma trận gộp của hai mức nhòe, mỗi mức 360 ảnh. V9 đạt 72,34% ở 7 px và 53,66% ở 11 px. Seed 123 tăng từ 56,86% lên 58,91% trên Blur gộp. Seed 42 và 2026 giảm. Trong 360 lượt phân loại crazing của ba seed, V9 nhận đúng 3 lượt và nhầm 347 lượt sang rolled-in_scale.

![Grad-CAM V9 trên ảnh NEU, ảnh chói và hai mức nhòe](reports/figures/fig10_gradcam_example.png)

Trên cùng ROI, seed 42 nhận đúng ảnh gốc và ảnh chói nhưng nhầm ở cả hai mức nhòe. Hình chỉ minh họa nhánh sâu tại conv_head. [Ma trận nhầm lẫn](reports/figures/fig06_confusion_matrices_comparison.png) cho biết lỗi trên toàn tập. Để thử ảnh khác, chạy `python scripts/inspect_v9.py roi.png --seed 42`.

## 5. Mã nguồn và các phiên bản đã lưu

- [Mô hình](src/models/mobilevit_s_variants.py) · [RepMSDW](src/models/rep_ms_dw.py) · [Huấn luyện](src/engine/) · [Đánh giá](src/evaluation/) · [Triển khai](v9_deploy.py).
- [Giao thức Clean](docs/01_TECHNICAL_DESIGN_AND_CONTRACT.md) · [Manifest](data/processed/manifests/) · [Mã và kết quả Kaggle V9](experiments/v9_clean/). Tạo lại bảng và hình bằng `python scripts/generate_all_results.py` rồi `python scripts/generate_figures.py`.
- **V8** · [Kết quả và mã gốc](experiments/v8_clean/) · [Notebook kết quả](notebooks/03_Results_MobileViT_S_V8.ipynb) · [Demo](notebooks/v8/02_Demo_Upload_Inspect.ipynb) · [Checkpoint](experiments/v8_clean/results/checkpoints/) · [240 JSON](experiments/v8_clean/results/histories/) · [Báo cáo V8](reports/v8/) · [Toàn bộ repo trước khi cập nhật](https://github.com/lemonsodacute/mobilevit_s_steel_results/tree/4b6b0913267f32b611feefe866cc3f6711c88c7a).
- [V6 Clean](experiments/v6/clean/) · [V6 BlurPool](experiments/v6_blurpool/) · [V7 Clean](experiments/v7/) · [V7 Lite](experiments/v7_lite/) · [V4](experiments/v4/README_V4.md) · [V5](experiments/v5/) · [V6 có BlurAug](experiments/v6/10_Results_MobileViT_S_V6.ipynb). V6 có BlurAug được tách khỏi bảng Clean.

Mã nguồn dựa trên [pipeline của Kiên](https://github.com/codebypython/vision-attention-ml) theo [giấy phép MIT](LICENSE).
