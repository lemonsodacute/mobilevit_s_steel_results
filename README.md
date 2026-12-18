# Phân loại khuyết tật bề mặt thép bằng MobileViT-S

**Lê Nguyễn Châu Anh** · MobileViT-S V9 Clean

[![Demo trên Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lemonsodacute/mobilevit_s_steel_results/blob/main/notebooks/02_Demo_Upload_Inspect.ipynb)
[![Train trên Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/lemonsodacute/mobilevit_s_steel_results/blob/main/notebooks/01_Train_Pipeline.ipynb)
[![Kết quả trên Colab](https://img.shields.io/badge/Colab-Results_V9-14675e)](https://colab.research.google.com/github/lemonsodacute/mobilevit_s_steel_results/blob/main/notebooks/03_Results_MobileViT_S_V9.ipynb)
[![MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Trong đồ án nhóm, mình dùng MobileViT-S để phân loại sáu dạng khuyết tật trên bề mặt thép. Khi chạy V8 trên ảnh mờ, mình thấy điểm của seed 42 đạt 69,49% nhưng seed 123 chỉ đạt 56,86%. Vì vậy, ở V9 mình thử thêm DropPath để xem kết quả giữa các lần huấn luyện có ổn định hơn không.

[Notebook có sẵn kết quả](notebooks/03_Results_MobileViT_S_V9.ipynb) · [Báo cáo đồ án](reports/Bao_Cao_Do_An.md) · [Tải báo cáo V9 để xem ngoại tuyến](https://github.com/lemonsodacute/mobilevit_s_steel_results/raw/refs/heads/main/reports/Bao_cao_MobileViT_S_V9_Clean.html) · [Bảng số liệu cho nhóm](reports/unified_4models/)

## V9 thay đổi gì so với V8?

| Phiên bản | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|
| [V8 Clean · RepMSDW](experiments/v8_clean/) | 99,26 ± 0,32 | 98,33 ± 0,55 | 89,58 ± 2,69 | 64,14 ± 6,53 |
| **[V9 Clean · DropPath 0,05](experiments/v9_clean/)** | **99,72 ± 0,28** | **98,70 ± 0,32** | **91,88 ± 0,82** | **63,65 ± 4,13** |

Bảng ghi Macro-F1 (%) trung bình và độ lệch chuẩn mẫu của ba seed 42, 123 và 2026. **Enriched tăng 2,30 điểm phần trăm**. Riêng Blur, độ lệch chuẩn giảm từ 6,53 xuống 4,13 nhưng điểm trung bình cũng giảm 0,49 điểm. V9 còn cách mục tiêu 65% là 1,35 điểm phần trăm.

Mình giữ nguyên BlurPool, [RepMSDW của Kiên](NOTICE.md), SE, ResCA và phần ghép đặc trưng của V8. Thay đổi duy nhất là thêm DropPath sau phép chiếu ở nhánh dư đa tỉ lệ của các tầng 2, 3 và 4. Khi huấn luyện, mỗi mẫu có 5% khả năng bỏ qua nhánh này ở từng khối. Đường tắt vẫn truyền đặc trưng. Khi suy luận, DropPath tắt.

<details>
<summary>So sánh sáu phiên bản và xem kiến trúc V9</summary>

| Phiên bản | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|
| [V6 Clean · đối chứng nhóm](experiments/v6/clean/) | 99,08 ± 0,42 | 97,05 ± 0,42 | 85,73 ± 1,45 | 58,82 ± 7,20 |
| [V6 BlurPool · thử nghiệm](experiments/v6_blurpool/) | 99,54 ± 0,32 | 98,34 ± 0,27 | 90,77 ± 1,79 | 61,23 ± 2,66 |
| [V7 Clean · bản gốc](experiments/v7/) | 99,45 ± 0,48 | 96,95 ± 0,83 | 87,06 ± 1,08 | 55,79 ± 5,05 |
| [V7 Lite · bản sửa](experiments/v7_lite/) | 99,08 ± 0,32 | 94,87 ± 4,10 | 84,87 ± 2,85 | 54,22 ± 7,30 |
| [V8 Clean · RepMSDW](experiments/v8_clean/) | 99,26 ± 0,32 | 98,33 ± 0,55 | 89,58 ± 2,69 | 64,14 ± 6,53 |
| **[V9 Clean · DropPath 0,05](experiments/v9_clean/)** | **99,72 ± 0,28** | **98,70 ± 0,32** | **91,88 ± 0,82** | **63,65 ± 4,13** |

V6 Clean là bản đối chứng theo kiến trúc nhóm đã thống nhất. V8 và V9 là các thử nghiệm bổ sung. Mình đã xem kết quả Blur của V8 trước khi đặt mục tiêu cho V9, nên cần kiểm tra thêm trên một tập độc lập để đánh giá khả năng tổng quát hóa.

![Kiến trúc MobileViT-S V9 Clean](reports/figures/fig01_architecture_overview.png)

[Thiết kế mô hình](DESIGN.md) · [Bảy tập đánh giá](reports/tables/table4_stress_test.md) · [Bảng so sánh](reports/tables/table2_main_comparison.md) · [Chênh lệch theo seed](reports/tables/table3_arch_ablation.md) · [F1 từng lớp](reports/tables/table5_per_class_metrics.md)

</details>

## Mô hình nhầm ở đâu?

![Cùng một vết nứt dưới ánh sáng thường, chói sáng và hai mức mờ ngang](reports/figures/fig10_gradcam_example.png)

Ở hai ảnh đầu, mô hình nhận ra vết nứt nhỏ (`crazing`). Khi làm mờ ngang, cả hai lần mô hình đều chọn vảy cán (`rolled-in_scale`). Đây là một ảnh mẫu của seed 42. Bản đồ Grad-CAM tại `conv_head` chỉ thể hiện phần đóng góp của nhánh sâu.

Khi xem [ma trận nhầm lẫn](reports/figures/fig06_confusion_matrices_comparison.png) của cả ba seed, mình thấy mô hình nhầm `crazing` thành `rolled-in_scale` ở **347 trong 360 lượt** phân loại ảnh nứt bị mờ. Mô hình chỉ nhận đúng 3 lượt. Tính trên cả sáu lớp, Macro-F1 giảm từ 72,34% ở mức mờ 7 px xuống 53,66% ở 11 px.

## Xem kết quả hoặc chạy lại

1. [Xem bảng và biểu đồ](notebooks/03_Results_MobileViT_S_V9.ipynb) trực tiếp trên GitHub. Notebook 03 cũng tính lại Macro-F1 từ các ma trận đã lưu mà không cần GPU.
2. [Thử một ảnh trên Colab](notebooks/02_Demo_Upload_Inspect.ipynb). Chọn **Run all** để xem ảnh mẫu hoặc đặt `UPLOAD = True` để dùng ảnh riêng đã cắt vùng lỗi.
3. [Huấn luyện trên Kaggle](notebooks/01_Train_Pipeline.ipynb). Mặc định là `VIEW`. Chọn T4, bật Internet và dùng `SMOKE` để thử lưu, nạp. Để chạy đủ ba seed, chọn `TRAIN` rồi **Save Version → Save & Run All**. [Notebook gốc trên T4](experiments/v9_clean/21_MobileViT_S_V9_Clean_Kaggle.ipynb) giữ chế độ `TRAIN`.

Để chạy tiếp, gắn thư mục `v9_clean/` của lượt trước vào Kaggle Input và chọn `RESUME`. Cần giữ `transfer.json` và `seed*/last.pth`. Tệp `V9_Clean_7splits.zip` chứa kết quả đánh giá, không chứa `last.pth`.

<details>
<summary>Dữ liệu và cấu hình huấn luyện</summary>

Nhóm dùng chung [bộ ROI 224 × 224](https://github.com/codebypython/vision-attention-ml/releases/tag/v1.0.0) từ NEU-DET, Severstal và X-SDD. Ba kênh đầu vào gồm ảnh xám, CLAHE và biên Sobel sau lọc song phương. Trong 6.600 mẫu train có một cặp trùng pixel. [Kết quả kiểm tra](reports/tables/v9_data_audit.json) không phát hiện trùng chéo giữa train, validation, Clean và Enriched.

Mỗi seed học từ đầu đủ 80 epoch trên Kaggle Tesla T4, batch 32, AdamW, AMP FP16, warmup 5 epoch rồi giảm tốc độ học theo cosine. Dropout là 0,20 và label smoothing là 0,05. Theo giao thức Clean, cả hai bản đều tắt tăng cường trực tuyến, BlurAug và EMA, đồng thời dùng trọng số bằng nhau cho ba nguồn. Mình chọn checkpoint có Macro-F1 validation cao nhất và ưu tiên validation loss thấp hơn khi hòa.

</details>

<details>
<summary>Checkpoint, lịch sử và điểm từng seed</summary>

| Seed | Best epoch | Clean | Glare | Enriched | Blur | Tệp |
|---:|---:|---:|---:|---:|---:|---|
| 42 | 70 | 100,00 | 98,89 | 92,83 | 66,42 | [Best](checkpoints/mobilevit_s_v9_seed42_best.pth) · [Deploy](deploy/mobilevit_s_v9_seed42_deploy.pth) · [JSON](histories/mobilevit_s_v9_seed42_history.json) · [Đánh giá](evaluation/mobilevit_s_v9_seed42_evaluation.json) |
| 123 | 72 | 99,72 | 98,89 | 91,43 | 58,91 | [Best](checkpoints/mobilevit_s_v9_seed123_best.pth) · [Deploy](deploy/mobilevit_s_v9_seed123_deploy.pth) · [JSON](histories/mobilevit_s_v9_seed123_history.json) · [Đánh giá](evaluation/mobilevit_s_v9_seed123_evaluation.json) |
| 2026 | 67 | 99,44 | 98,33 | 91,39 | 65,64 | [Best](checkpoints/mobilevit_s_v9_seed2026_best.pth) · [Deploy](deploy/mobilevit_s_v9_seed2026_deploy.pth) · [JSON](histories/mobilevit_s_v9_seed2026_history.json) · [Đánh giá](evaluation/mobilevit_s_v9_seed2026_evaluation.json) |

Trên Blur, seed 123 tăng từ 56,86% lên 58,91%. Hai seed còn lại đều giảm. Điểm Blur được tính từ 720 dự đoán gộp của hai mức mờ, mỗi mức 360 ảnh.

[240 JSON theo epoch](histories/) · [Lịch sử gộp](histories/all_epochs.json) · [21 dòng kết quả](metrics.csv) · [Thống kê](summary.csv) · [SHA-256](ARTIFACTS_SHA256.json)

</details>

<details>
<summary>Đo tốc độ trên Tesla T4</summary>

| Mô hình | Params (M) | MACs (G) | Độ trễ (ms/ảnh) |
|---|---:|---:|---:|
| V8 gốc, đo lại | 5,5213 | 1,4873 | 12,60 ± 0,07 |
| V8 deploy, đo lại | 5,5105 | 1,4831 | 11,73 ± 0,08 |
| V9 gốc | 5,5213 | 1,4873 | 13,17 ± 0,59 |
| V9 deploy | 5,5105 | 1,4831 | 12,05 ± 0,03 |

Mình đo lại V8 và V9 trong cùng phiên, batch 1, với 100 lượt làm nóng và 300 lượt tính giờ. Ở phiên ban đầu, V8 chưa gộp mất 12,70 ± 0,09 ms/ảnh. MACs tính bằng THOP với bộ đếm cho BlurPool.

Sau khi gọi `switch_to_deploy()` trên bản sao ở chế độ `eval()`, độ trễ của V9 giảm 8,52%. Cả 8.136 lượt dự đoán đều giữ nguyên nhãn. Số lượt này tính cả hai tập Blur thành phần và tập gộp. [Chi tiết phép đo](reports/tables/deployment.md)

</details>

<details>
<summary>Cài đặt và kiểm tra trên máy cá nhân</summary>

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

Để thử ảnh riêng, chạy `python scripts/inspect_v9.py roi.png --seed 42`.

</details>

<details>
<summary>Mã nguồn và các lần thử trước</summary>


- [Mô hình](src/models/mobilevit_s_variants.py) · [RepMSDW](src/models/rep_ms_dw.py) · [Huấn luyện](src/engine/) · [Đánh giá](src/evaluation/) · [Triển khai](v9_deploy.py).
- [Giao thức Clean](docs/01_TECHNICAL_DESIGN_AND_CONTRACT.md) · [Manifest](data/processed/manifests/) · [Mã và kết quả Kaggle V9](experiments/v9_clean/). Tạo lại bảng và hình bằng `python scripts/generate_all_results.py` rồi `python scripts/generate_figures.py`.
- **V8** · [Kết quả và mã gốc](experiments/v8_clean/) · [Notebook kết quả](notebooks/03_Results_MobileViT_S_V8.ipynb) · [Demo](notebooks/v8/02_Demo_Upload_Inspect.ipynb) · [Checkpoint](experiments/v8_clean/results/checkpoints/) · [240 JSON](experiments/v8_clean/results/histories/) · [Báo cáo V8](reports/v8/) · [Toàn bộ repo trước khi cập nhật](https://github.com/lemonsodacute/mobilevit_s_steel_results/tree/4b6b0913267f32b611feefe866cc3f6711c88c7a).
- [V6 Clean](experiments/v6/clean/) · [V6 BlurPool](experiments/v6_blurpool/) · [V7 Clean](experiments/v7/) · [V7 Lite](experiments/v7_lite/) · [V4](experiments/v4/README_V4.md) · [V5](experiments/v5/) · [V6 có BlurAug](experiments/v6/10_Results_MobileViT_S_V6.ipynb). V6 có BlurAug được tách khỏi bảng Clean.

</details>

Mã nguồn dựa trên [pipeline của Kiên](https://github.com/codebypython/vision-attention-ml) theo [giấy phép MIT](LICENSE).
