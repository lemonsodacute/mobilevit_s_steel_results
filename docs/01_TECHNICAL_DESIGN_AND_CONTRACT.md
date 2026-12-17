# Giao thức Clean cho MobileViT-S V9

## Dữ liệu

Dùng [manifest đã khóa](../data/processed/manifests/MANIFEST_LOCK.json) của roi224-v1.0.0.zip. Tập train_aug gồm 6.600 dòng từ 1.938 ảnh gốc, tạo ngoại tuyến với Reflect-101. Tập validation gồm 342 ảnh. NEU Clean gồm 360 ảnh, Enriched gồm 210 ảnh. Glare, Blur 7 px và Blur 11 px cùng xuất phát từ Clean. Xem [kết quả kiểm tra nguồn và pixel](../reports/tables/v9_data_audit.json).

Trong tập train có một cặp ảnh patches cùng pixel. Không có cặp trùng nguồn hoặc pixel giữa các phân vùng gốc. Không cấp ảnh test cho bộ tối ưu. Khi tải dữ liệu, notebook đối chiếu mã băm rồi dùng đúng các manifest có sẵn.

## Cấu hình

[default.yaml](../configs/default.yaml) và [mobilevit_s.yaml](../configs/mobilevit_s.yaml) chứa cùng cấu hình V9. Notebook huấn luyện tự mang theo phiên bản đã chạy. Thay YAML trên máy sẽ không thay gói mã nhúng trong notebook.

| Thành phần | Giá trị |
|---|---|
| Mô hình | mobilevit_s_v9, khởi tạo ngẫu nhiên, dropout 0,20, DropPath 0,05 trên nhánh dư đa tỉ lệ |
| Đầu vào | fusion_3ch, 224 × 224, sáu lớp |
| Huấn luyện | 42, 123, 2026, mỗi seed 80 epoch, batch vật lý 32, AMP FP16 |
| AdamW | LR 0,001, weight decay 0,0005, giới hạn chuẩn gradient 2 |
| LambdaLR | Warmup tuyến tính 5 epoch rồi cosine, eta_min 0,00001 |
| Loss | Cross-entropy, label smoothing 0,05, mọi nguồn có trọng số 1 |
| Tắt | EMA, tăng cường trực tuyến, BlurAug và dừng sớm |
| Lựa chọn | Macro-F1 validation cao nhất, ưu tiên loss thấp hơn trong dung sai 0,00001 trên thang 0–1 |

## Cách chấm điểm

Mỗi seed có bảy ma trận nhầm lẫn 6 × 6. F1 mỗi lớp bằng hai lần số dự đoán đúng của lớp chia tổng số ảnh thật và số dự đoán thuộc lớp đó. Macro-F1 là trung bình cộng của sáu F1. Với Blur gộp, cộng ma trận 7 px và 11 px trước khi tính chỉ số. Báo cáo trung bình và độ lệch chuẩn mẫu giữa ba seed, ddof = 1.

[environment.json](../environment.json) ghi lại PyTorch, timm, tên GPU và SHA-256 của mã nguồn. Đo mô hình gốc và [mô hình đã gộp](../deploy/) riêng trên T4 với batch 1, 100 lượt làm nóng và 300 lượt đo mỗi seed. MACs dùng THOP với phép đếm riêng cho BlurPool. Chỉ so độ trễ chính thức khi cả nhóm đã đo trên cùng môi trường.

## Bàn giao

Ba tệp [mobilevit_s_v9_seed*_best.pth](../checkpoints/) dùng cho đánh giá, mỗi tệp chứa model_state_dict, norm_mean, norm_std và model_kwargs. [Lịch sử](../histories/) giữ đủ 240 JSON của V9. Để tiếp tục huấn luyện sau khi gián đoạn, notebook cần last.pth kèm transfer.json trong thư mục làm việc gốc của Kaggle. Không thể tiếp tục chính xác từ best.pth.

V6 Clean là đối chứng đúng kiến trúc nhóm đã chốt. V9 kế thừa RepMSDW của V8 và bổ sung DropPath 0,05 sau khi đã quan sát các thử nghiệm trước. Nhóm cần xem V9 như một thử nghiệm kiến trúc bổ sung.
