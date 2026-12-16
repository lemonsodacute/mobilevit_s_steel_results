# MobileViT-S V7 Clean

**Hoàn tất 240/240 epoch trên Tesla T4.** [Báo cáo và biểu đồ](experiments/v7/) · [Notebook đã có kết quả](experiments/v7/13_Results_MobileViT_S_V7_Clean.ipynb) · [Checkpoint](experiments/v7/checkpoints/) · [240 JSON](experiments/v7/histories/) · [Bảy tập](experiments/v7/summary.csv) · [Theo seed](experiments/v7/metrics.csv)

**[Thí nghiệm V7 Clean](experiments/v7/)** · [Notebook huấn luyện](experiments/v7/12_Train_MobileViT_S_V7_Clean_Kaggle.ipynb) · [V6 Clean cố định của nhóm](https://github.com/lemonsodacute/mobilevit_s_steel_results/tree/codex/mobilevit-s-v6/experiments/v6/clean/)

Nhánh này thử nhánh tích chập 7×7 và cổng kết hợp đặc trưng tự học trên giao thức Clean. Mã và kết quả của các phiên bản trước được lưu riêng. Phần bên dưới là tài liệu gốc của V4.

---

# MobileViT-S V4 · Đa tỉ lệ và SE

[Notebook có sẵn kết quả](notebooks/06_Train_MobileViT_S_V4_Kaggle_BaoCao.ipynb) · [Tải báo cáo HTML](https://github.com/lemonsodacute/mobilevit_s_steel_results/raw/refs/heads/main/Bao_cao_MobileViT_S_V4.html) · [Phân tích theo lớp](REPORT_MOBILEVIT_S_V4.md) · [So sánh theo seed](tables/paired.csv)

**3 seed × 80 epoch đã hoàn tất.** V4 bổ sung hai nhánh tích chập depthwise 3 × 3 và 5 × 5 cùng Squeeze-and-Excitation sau ba khối MobileViT. Trên Enriched, Macro-F1 tăng 6,19 điểm phần trăm so với V1. Trên nhòe gộp, Macro-F1 giảm 0,72 điểm.

Tải tệp HTML về và mở trong trình duyệt để xem ngoại tuyến. Báo cáo có bảng so sánh với V1, ma trận nhầm lẫn, Grad-CAM, t-SNE, ROC và Precision–Recall. Notebook mặc định dùng `VIEW`. Để chạy độc lập từ đầu trên Kaggle, gắn `roi224-v1.0.0.zip`, chọn `TRAIN`, GPU T4 và bật Internet để cài các thư viện. Chế độ `RESUME` cần thư mục kết quả chứa các tệp `seed*/last.pth`. Chế độ `REPORT` cần đầu ra Kaggle đã có `handoff/` và `all_epochs.json`. Chỉ chọn checkpoint bằng validation.

## Kết quả thực nghiệm

Mỗi lần chạy dùng 6.600 ảnh train, 342 ảnh validation, batch vật lý 32, AMP FP16 và 80 epoch. Không seed nào dùng gradient accumulation. Các ô bên dưới là Macro-F1 (%) trung bình ± độ lệch chuẩn mẫu của ba seed. Chênh lệch tính từ số chưa làm tròn.

| Tập | V1 | V4 | V4 − V1 (điểm phần trăm) |
|---|---:|---:|---:|
| Validation | 96,01 ± 0,34 | 96,39 ± 0,62 | +0,38 |
| NEU Clean | 98,70 ± 0,34 | 98,71 ± 0,42 | +0,01 |
| Enriched | 80,04 ± 2,06 | 86,23 ± 1,12 | +6,19 |
| Nhòe 7 px | 60,51 ± 4,76 | 61,57 ± 3,80 | +1,06 |
| Nhòe 11 px | 47,19 ± 6,60 | 44,31 ± 3,23 | −2,88 |
| Nhòe gộp | 53,97 ± 5,56 | 53,25 ± 3,59 | −0,72 |
| Chói | 94,81 ± 0,53 | 95,32 ± 1,94 | +0,51 |

Mức tăng Enriched xuất hiện ở cả ba seed, lần lượt là 4,41, 7,89 và 6,26 điểm. F1 của lớp `pitted_surface` tăng từ 62,77% lên 79,16%. Khi nhòe 11 px, F1 của `patches` giảm từ 43,24% xuống 20,79%, còn `crazing` đạt 0,00%. V4 thay đổi đồng thời nhánh đa tỉ lệ và SE nên chưa thể xác định tác động riêng của từng thành phần. Các tập nhòe và chói sinh từ cùng ảnh NEU, do đó không cộng gộp sáu tập để xếp hạng.

![Chênh lệch Macro-F1 giữa V4 và V1 theo từng seed](figures/differences.png)

## Checkpoint và truy xuất

| Seed | Epoch chọn | Macro-F1 validation | Nền tảng huấn luyện | Trọng số |
|---|---:|---:|---|---|
| 42 | 38 | 95,88% | Colab 1–80 | [seed42](checkpoints/mobilevit_s_ms_se_seed42.pth) |
| 123 | 58 | 97,08% | Colab 1–72, Kaggle 73–80 | [seed123](checkpoints/mobilevit_s_ms_se_seed123.pth) |
| 2026 | 73 | 96,20% | Kaggle 1–80 | [seed2026](checkpoints/mobilevit_s_ms_se_seed2026.pth) |

Mã huấn luyện được khóa tại [720c8cd](https://github.com/lemonsodacute/vision-attention-ml/tree/720c8cd4bfb916041e3d8418905500a202418869). Môi trường Kaggle trong [environment.json](environment.json) là nơi xác minh lại cả ba seed và đánh giá. [transfer.json](transfer.json) ghi mốc chuyển từ Colab. Cả hai dùng Tesla T4, torch 2.14.1+cu130, timm 1.0.32 và OpenCV 4.14.0. THOP trả về MACs (G). Tham số trong bảng so sánh dùng số đếm của THOP.

- [all_epochs.json](histories/all_epochs.json) ghi đủ 240 dòng. [epochs_json.zip](histories/epochs_json.zip) chứa từng tệp riêng và thông tin mỗi seed. Accuracy và F1 trong lịch sử theo thang 0–1. Chỉ số đánh giá theo thang 0–100.
- [metrics_by_seed.csv](tables/metrics_by_seed.csv) có 21 dòng theo seed và tập. [summary.csv](tables/summary.csv) giữ số liệu tổng hợp chưa làm tròn. [vs_v1.csv](tables/vs_v1.csv) đối chiếu theo cặp seed.
- [Mã V4](src/models/mobilevit_s_variants.py) kế thừa [MobileViT-S](src/models/mobilevit_s.py). Trọng số V4 cần đúng biến thể `mobilevit_s_ms_se`.

## Kiểm tra sau khi tải repo

Cài thư viện bằng `python -m pip install -r requirements_runtime.txt`. Từ thư mục gốc, chạy `python verify_results.py` để kiểm tra SHA-256, 240 bản ghi JSON và ba checkpoint trên CPU. Đoạn mã dưới đây minh họa cách nạp mô hình.

```python
import torch
from src.models.mobilevit_s_variants import MobileViTSVariant

for seed in (42, 123, 2026):
    p = f"checkpoints/mobilevit_s_ms_se_seed{seed}.pth"
    saved = torch.load(p, map_location="cpu", weights_only=True)
    model = MobileViTSVariant(saved["model_name"], **saved["model_kwargs"]).eval()
    model.load_state_dict(saved["model_state_dict"], strict=True)
    with torch.inference_mode():
        x = torch.zeros(2, 3, 224, 224)
        assert model(x).shape == (2, 6)
        assert model.extract_features(x).shape == (2, 640)
```

## Biểu đồ và dữ liệu

![Các đường học của ba seed](figures/learning.png)

| Seed | Ma trận nhầm lẫn | Grad-CAM | t-SNE | ROC và PR | Lịch sử | Đánh giá |
|---|---|---|---|---|---|---|
| 42 | [Ma trận](figures/matrix_42.png) | [Grad-CAM](figures/gradcam_42.png) | [t-SNE](figures/tsne_42.png) | [ROC–PR](figures/roc_pr_42.png) | [80 epoch](histories/mobilevit_s_ms_se_seed42_history.json) | [JSON](evaluation/mobilevit_s_ms_se_seed42_evaluation.json) |
| 123 | [Ma trận](figures/matrix_123.png) | [Grad-CAM](figures/gradcam_123.png) | [t-SNE](figures/tsne_123.png) | [ROC–PR](figures/roc_pr_123.png) | [80 epoch](histories/mobilevit_s_ms_se_seed123_history.json) | [JSON](evaluation/mobilevit_s_ms_se_seed123_evaluation.json) |
| 2026 | [Ma trận](figures/matrix_2026.png) | [Grad-CAM](figures/gradcam_2026.png) | [t-SNE](figures/tsne_2026.png) | [ROC–PR](figures/roc_pr_2026.png) | [80 epoch](histories/mobilevit_s_ms_se_seed2026_history.json) | [JSON](evaluation/mobilevit_s_ms_se_seed2026_evaluation.json) |

Xem [F1 theo lớp](figures/classes.png), [bảng so sánh nhóm](tables/comparison.csv), [cấu hình](configs/mobilevit_s.yaml) và [manifest khóa](data/processed/manifests/MANIFEST_LOCK.json). Nguồn dữ liệu [roi224-v1.0.0.zip](https://github.com/codebypython/vision-attention-ml/releases/download/v1.0.0/roi224-v1.0.0.zip) thuộc [pipeline của nhóm](https://github.com/codebypython/vision-attention-ml). Mã nguồn kế thừa [giấy phép MIT](LICENSE). [Bản đầy đủ trong repo thực nghiệm](https://github.com/lemonsodacute/vision-attention-ml/tree/89ef48441d59de203de52c3a16382bffabc85744) giữ lịch sử phát triển và phiên bản V1.
