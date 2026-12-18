# Báo cáo MobileViT-S V9 Clean

[Đọc báo cáo đồ án](Bao_Cao_Do_An.md) · [Tải bản HTML riêng của V9](https://github.com/lemonsodacute/mobilevit_s_steel_results/raw/refs/heads/main/reports/Bao_cao_MobileViT_S_V9_Clean.html) · [So sánh V9 với V8](../experiments/v9_clean/V9_vs_V8.html) · [Triển khai](tables/deployment.md) · [Bản lưu V8](v8/)

| Bảng | Nội dung | Tệp dữ liệu |
|---|---|---|
| 1 | [Phân vùng và số lượng ảnh](tables/table1_data_splits.md) | [CSV](tables/table1_data_splits.csv) · [JSON](tables/table1_data_splits.json) |
| 2 | [So sánh sáu phiên bản Clean](tables/table2_main_comparison.md) | [CSV](tables/table2_main_comparison.csv) · [JSON](tables/table2_main_comparison.json) |
| 3 | [V9 so với V8 theo từng seed](tables/table3_arch_ablation.md) | [CSV](tables/table3_arch_ablation.csv) · [JSON](tables/table3_arch_ablation.json) |
| 4 | [Macro-F1 trên bảy tập](tables/table4_stress_test.md) | [CSV](tables/table4_stress_test.csv) · [JSON](tables/table4_stress_test.json) |
| 5 | [F1, precision và recall từng lớp](tables/table5_per_class_metrics.md) | [CSV](tables/table5_per_class_metrics.csv) · [JSON](tables/table5_per_class_metrics.json) |

[Hình tổng hợp](figures/) và [hình theo seed](figures/per_seed/) bao gồm đường học, ma trận nhầm lẫn, phân tích nhòe và Grad-CAM.

## Tệp ghép vào báo cáo nhóm

[unified_main_comparison.csv](unified_4models/unified_main_comparison.csv) và [unified_per_class_metrics.csv](unified_4models/unified_per_class_metrics.csv) dùng thứ tự cột của [bộ benchmark của Kiên](https://github.com/codebypython/vision-attention-ml/tree/ddd364af9cc894a3c84a6931490233762fcf962a/reports/unified_4models). Các tệp chỉ chứa V9. Thời gian CPU và GPU lấy từ phiên Kaggle riêng. Khi lập bảng chung, nhóm cần dùng độ trễ từ phiên đo chung.

[Số liệu gốc](../evaluation/) · [240 JSON](../histories/) · [Cấu hình đã chạy](../environment.json)
