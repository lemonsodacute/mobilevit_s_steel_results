# MobileViT-S · Phân loại sáu loại khuyết tật bề mặt thép

**Lê Nguyễn Châu Anh** · 3 seed (42, 123, 2026) × 80 epoch · Kaggle Tesla T4

[**V8 Clean · RepMSDW**](experiments/v8_clean/) · [Notebook kết quả](experiments/v8_clean/20_Results_MobileViT_S_V8_Clean.ipynb) · [Notebook huấn luyện](experiments/v8_clean/19_MobileViT_S_V8_Clean_Kaggle.ipynb) · [Tải báo cáo HTML](https://github.com/lemonsodacute/mobilevit_s_steel_results/raw/refs/heads/main/experiments/v8_clean/Bao_cao_MobileViT_S_V8_Clean.html)

[**V7 Lite · bản sửa V7**](experiments/v7_lite/) · [Notebook xem ngay](experiments/v7_lite/18_Results_MobileViT_S_V7_Lite.ipynb) · [Notebook huấn luyện](experiments/v7_lite/17_MobileViT_S_V7_Lite_Kaggle.ipynb) · [Tải báo cáo HTML](https://github.com/lemonsodacute/mobilevit_s_steel_results/raw/refs/heads/main/experiments/v7_lite/Bao_cao_MobileViT_S_V7_Lite.html)

[**Báo cáo BlurPool**](experiments/v6_blurpool/) · [Notebook xem ngay](experiments/v6_blurpool/16_Results_MobileViT_S_V6_BlurPool.ipynb) · [Notebook huấn luyện](experiments/v6_blurpool/15_MobileViT_S_V6_BlurPool_Kaggle.ipynb) · [Tải báo cáo HTML](https://github.com/lemonsodacute/mobilevit_s_steel_results/raw/refs/heads/main/experiments/v6_blurpool/Bao_cao_MobileViT_S_V6_BlurPool.html)

## Kết quả theo giao thức Clean

Macro-F1 (%) trên sáu lớp, trung bình ± độ lệch chuẩn mẫu của ba seed. Dùng cùng 6.600 mẫu train_aug.csv, batch 32, không thêm ảnh nhòe, tăng cường trực tuyến, trọng số nguồn hay EMA. Chọn checkpoint theo validation.

| Phiên bản | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|
| [V6 Clean · đối chứng nhóm](experiments/v6/clean/) | 99,08 ± 0,42 | 97,05 ± 0,42 | 85,73 ± 1,45 | 58,82 ± 7,20 |
| [V6 BlurPool · thử nghiệm](experiments/v6_blurpool/) | 99,54 ± 0,32 | 98,34 ± 0,27 | 90,77 ± 1,79 | 61,23 ± 2,66 |
| [V7 Clean · bản gốc](experiments/v7/) | 99,45 ± 0,48 | 96,95 ± 0,83 | 87,06 ± 1,08 | 55,79 ± 5,05 |
| [V7 Lite · bản sửa](experiments/v7_lite/) | 99,08 ± 0,32 | 94,87 ± 4,10 | 84,87 ± 2,85 | 54,22 ± 7,30 |
| [V8 Clean · RepMSDW](experiments/v8_clean/) | 99,26 ± 0,32 | 98,33 ± 0,55 | 89,58 ± 2,69 | 64,14 ± 6,53 |

**V8 Clean** chưa vượt mốc 65% Macro-F1 Blur gộp. So với V6 BlurPool, chênh lệch trên Blur là +2,91 điểm phần trăm, gồm +1,80 điểm ở 7 px và +4,67 điểm ở 11 px. Enriched thay đổi -1,19 điểm. V8 tích hợp [RepMSDW của Kiên](experiments/v8_clean/trial/NOTICE.md) ở ba tầng cuối và giữ nguyên bộ lọc đầu vào của V6 BlurPool. Phép đo T4 dùng mô hình chưa gộp nhánh.


**V7 Lite** chưa vượt mục tiêu Macro-F1 Blur trung bình 65%. Chênh lệch là -1,57 điểm phần trăm so với V7 gốc và -4,61 điểm so với V6 Clean. Bản sửa bỏ nhánh 7×7 ở tầng cuối, dùng cổng 768 → 64 → 640 có dropout và lấy trung bình hai nhánh ResCA. Số tham số giảm từ 6,025 M xuống 5,615 M. Độ trễ T4 đo được là 12,19 ± 0,16 ms/ảnh so với 12,01 ± 0,08 của V7 gốc. Các thay đổi được thử cùng nhau.

**V6 BlurPool** chưa vượt mốc trung bình 65% ở Blur. Chênh lệch so với V6 Clean là +2,41 điểm phần trăm. Bộ lọc cố định tác động lên đặc trưng tại năm bước giảm kích thước. Ở 7 px, Macro-F1 đạt 72,08%. Ở 11 px, Macro-F1 còn 48,79% và F1 của crazing bằng 0. V6 Clean giữ nguyên kiến trúc nhóm đã chốt.

Blur gộp 360 ảnh nhòe 7 px và 360 ảnh nhòe 11 px trước khi tính Macro-F1 cho từng seed. Các ảnh nhòe và chói đều xuất phát từ tập Clean. V6 BlurPool, V7, V7 Lite và V8 là các thí nghiệm bổ sung sau khi đã xem kết quả V6. Tất cả số liệu ghi theo từng phiên bản, không ghép điểm cao nhất của nhiều mô hình thành một hàng.

[Đối chiếu V6 và V7 theo seed, lỗi từng lớp, kiến trúc và cờ cache](experiments/REVIEW_V6_V7.md) · [Mã kiểm tra sáu checkpoint](experiments/audit_v6_v7.py)

## Tệp bàn giao V8 Clean

| Nội dung | Tệp |
|---|---|
| Ba trọng số tốt nhất | [checkpoints](experiments/v8_clean/results/checkpoints/) |
| 240 JSON và lịch sử từng seed | [histories](experiments/v8_clean/results/histories/) · [all_epochs.json](experiments/v8_clean/results/histories/all_epochs.json) |
| Điểm từng tập và từng lớp | [evaluation](experiments/v8_clean/results/evaluation/) · [4 tập](experiments/v8_clean/results/macro_f1.csv) · [7 tập](experiments/v8_clean/results/summary.csv) · [21 dòng theo seed](experiments/v8_clean/results/metrics.csv) |
| Mô hình và cấu hình | [Mã nguồn](experiments/v8_clean/trial/) · [YAML](experiments/v8_clean/trial/configs/mobilevit_s.yaml) · [Môi trường](experiments/v8_clean/results/environment.json) |
| Kiểm chứng | [Kiểm tra checkpoint và chỉ số](experiments/v8_clean/verify_results.py) · [Mã băm SHA-256](experiments/v8_clean/ARTIFACTS_SHA256.json) |

## Tệp bàn giao V7 Lite

| Nội dung | Tệp |
|---|---|
| Ba trọng số tốt nhất | [checkpoints](experiments/v7_lite/results/checkpoints/) |
| 240 JSON và lịch sử từng seed | [histories](experiments/v7_lite/results/histories/) · [all_epochs.json](experiments/v7_lite/results/histories/all_epochs.json) |
| Điểm từng tập và từng lớp | [evaluation](experiments/v7_lite/results/evaluation/) · [4 tập](experiments/v7_lite/results/macro_f1.csv) · [7 tập](experiments/v7_lite/results/summary.csv) · [21 dòng theo seed](experiments/v7_lite/results/metrics.csv) |
| Mô hình và cấu hình | [Mã nguồn](experiments/v7_lite/trial/) · [YAML](experiments/v7_lite/trial/configs/mobilevit_s.yaml) · [Môi trường](experiments/v7_lite/results/environment.json) |
| Kiểm chứng | [Kiểm tra checkpoint và chỉ số](experiments/v7_lite/verify_results.py) · [Mã băm SHA-256](experiments/v7_lite/ARTIFACTS_SHA256.json) |

## Tệp bàn giao V6 BlurPool

| Nội dung | Tệp |
|---|---|
| Ba trọng số tốt nhất | [checkpoints](experiments/v6_blurpool/results/checkpoints/) |
| 240 JSON và lịch sử từng seed | [histories](experiments/v6_blurpool/results/histories/) · [all_epochs.json](experiments/v6_blurpool/results/histories/all_epochs.json) |
| Điểm từng tập và từng lớp | [evaluation](experiments/v6_blurpool/results/evaluation/) · [4 tập](experiments/v6_blurpool/results/macro_f1.csv) · [7 tập](experiments/v6_blurpool/results/summary.csv) · [21 dòng theo seed](experiments/v6_blurpool/results/metrics.csv) |
| Mô hình và cấu hình | [Mã nguồn](experiments/v6_blurpool/trial/) · [YAML](experiments/v6_blurpool/trial/configs/mobilevit_s.yaml) · [Môi trường](experiments/v6_blurpool/results/environment.json) |
| Kiểm chứng | [Kiểm tra checkpoint và chỉ số](experiments/v6_blurpool/verify_results.py) · [Mã băm SHA-256](experiments/v6_blurpool/ARTIFACTS_SHA256.json) |

## Các bản trước

- [V6 Clean](experiments/v6/clean/) là bản dùng cho bảng chính khi nhóm yêu cầu giữ nguyên kiến trúc V6. [V7 Clean](experiments/v7/) thử tích chập 7×7 và ghép đặc trưng thích nghi.
- [V6 có BlurAug](experiments/v6/10_Results_MobileViT_S_V6.ipynb) đã dùng nhòe chuyển động tương tự bài kiểm thử khi train. Điểm Blur của bản này được tách khỏi bảng Clean.
- [V5](experiments/v5/) và [V4](README_V4.md) lưu các lần chạy trước. Các thư mục checkpoints, histories và evaluation ở gốc kho thuộc V4.
