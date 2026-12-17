# Báo cáo MobileViT-S V8 Clean

[Xem trên GitHub](Bao_Cao_Do_An.md) · [PDF](Bao_Cao_Do_An.pdf) · [Word](ML_report_final.docx) · [HTML ngoại tuyến chi tiết](Bao_Cao_Do_An.html)

| Bảng | Nội dung | Tệp dữ liệu |
|---|---|---|
| 1 | [Phân vùng và số lượng ảnh](tables/table1_data_splits.md) | [CSV](tables/table1_data_splits.csv) · [JSON](tables/table1_data_splits.json) |
| 2 | [So sánh năm phiên bản Clean](tables/table2_main_comparison.md) | [CSV](tables/table2_main_comparison.csv) · [JSON](tables/table2_main_comparison.json) |
| 3 | [V8 so với V6 BlurPool theo từng seed](tables/table3_arch_ablation.md) | [CSV](tables/table3_arch_ablation.csv) · [JSON](tables/table3_arch_ablation.json) |
| 4 | [Macro-F1 trên bảy tập](tables/table4_stress_test.md) | [CSV](tables/table4_stress_test.csv) · [JSON](tables/table4_stress_test.json) |
| 5 | [F1, precision và recall từng lớp](tables/table5_per_class_metrics.md) | [CSV](tables/table5_per_class_metrics.csv) · [JSON](tables/table5_per_class_metrics.json) |

[Hình tổng hợp](figures/) và [hình theo seed](figures/per_seed/) bao gồm đường học, ma trận nhầm lẫn, phân tích nhòe và Grad-CAM.

## Tệp ghép vào báo cáo nhóm

[unified_main_comparison.csv](unified_4models/unified_main_comparison.csv) và [unified_per_class_metrics.csv](unified_4models/unified_per_class_metrics.csv) dùng thứ tự cột của [bộ benchmark của Kiên](https://github.com/codebypython/vision-attention-ml/tree/ddd364af9cc894a3c84a6931490233762fcf962a/reports/unified_4models). Các tệp chỉ chứa V8. Thời gian CPU và GPU lấy từ phiên Kaggle riêng. Khi lập bảng chung, nhóm cần dùng độ trễ từ phiên đo chung.

[Số liệu gốc](../../experiments/v8_clean/results/evaluation/) · [240 JSON](../../experiments/v8_clean/results/histories/) · [Cấu hình đã chạy](../../experiments/v8_clean/results/environment.json)
