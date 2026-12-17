# MobileViT-S V8 Clean trong bảng nhóm

Thư mục này chứa kết quả của riêng V8 trên Kaggle Tesla T4. Tên cột và cấu trúc dựa trên [mẫu của Kiên](https://github.com/codebypython/vision-attention-ml/tree/ddd364af9cc894a3c84a6931490233762fcf962a/reports/unified_4models).

- [Dòng tổng hợp](unified_main_comparison.csv) và [F1 của sáu lớp trên bảy tập](unified_per_class_metrics.csv) dùng đơn vị phần trăm, độ lệch chuẩn mẫu giữa ba seed.
- [Cấu hình nạp](checkpoints_config.json) dùng đường dẫn tính từ gốc repo. Thêm khóa **mobilevit_s_v8** vào bộ khởi tạo của nhóm bằng [MobileViTSVariant](../../../experiments/v8_clean/trial/src/models/mobilevit_s_variants.py). Khóa mobilevit_s ở repo nhóm dành cho bản gốc có kiến trúc khác.
- [Ba bản ghi](unified_all_runs.json), [lịch sử](histories/) và [môi trường](environment.json) lấy từ phiên V8. Các trường chưa đo có giá trị null hoặc tập rỗng. Với Blur chỉ có các mức 0, 7, 11 px. Điểm Glare nằm trong test_glare, chưa có chuỗi mức chói. ROC-AUC, PR-AP, Silhouette và DBI chưa được đo trong lần chạy này.
- Độ trễ trong bảng là số đo riêng. Khi so sánh bốn mô hình, dùng phiên đo đồng nhất của nhóm. [Bản ghi đầy đủ kèm ma trận nhầm lẫn](../../../experiments/v8_clean/results/evaluation/).

Chạy từ gốc repo với môi trường đã cài theo README.

```python
import json
import torch
from pathlib import Path
from src.models.mobilevit_s_variants import MobileViTSVariant

key = "mobilevit_s_v8"
cfg = json.loads(Path("reports/v8/unified_4models/checkpoints_config.json").read_bytes())
for entry in cfg[key]:
    ck = torch.load(entry["path"], map_location="cpu", weights_only=True)
    assert ck["model_kwargs"] == entry["model_kwargs"] and ck["seed"] == entry["seed"]
    model = MobileViTSVariant(key, **entry["model_kwargs"]).eval()
    model.load_state_dict(ck["model_state_dict"], strict=True)
    print(entry["seed"], ck["best_epoch"])
```
