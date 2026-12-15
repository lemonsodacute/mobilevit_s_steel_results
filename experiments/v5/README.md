# MobileViT-S V5 · Kết quả trên ba seed

[Notebook xem kết quả](08_Results_MobileViT_S_V5.ipynb) · [Báo cáo HTML ngoại tuyến](Bao_cao_MobileViT_S_V5.html) · [Ba checkpoint](checkpoints/) · [Lịch sử 240 epoch](histories/) · [Chi tiết test](evaluation/) · [Phân tích kiến trúc và lỗi nhòe](analysis.md)

**V5 đạt 87,94% Accuracy trên Enriched, tăng 1,59 điểm phần trăm so với V4. Tổng cộng có 554/630 lượt đúng. Chỉ seed 42 vượt 90%. Để trung bình vượt 90% cần ít nhất 568 lượt đúng, còn thiếu 14 lượt.**

Ba seed học từ đầu trên cùng 6.600 mẫu trong 80 epoch, batch vật lý 32, FP16, Tesla T4, PyTorch 2.14.1+cu130 và timm 1.0.32. Giữ nguyên kiến trúc đa tỉ lệ + SE của V4. V5 thêm tăng cường trực tuyến trên train và trung bình trượt trọng số (EMA). Chọn checkpoint theo Macro-F1 trên 342 ảnh validation, ưu tiên loss thấp hơn khi hòa. Chỉ chấm test sau khi cả ba seed hoàn tất.

## Enriched theo seed

| Seed | Best epoch | Đúng V4 | Đúng V5 | Accuracy V5 (%) | Macro-F1 V5 (%) |
|---:|---:|---:|---:|---:|---:|
| 42 | 76 | 180/210 | 190/210 | 90,48 | 90,37 |
| 123 | 29 | 180/210 | 184/210 | 87,62 | 87,45 |
| 2026 | 47 | 184/210 | 180/210 | 85,71 | 85,61 |

So với V4, số lượt dự đoán đúng tăng 10 ở seed 42, tăng 4 ở seed 123 và giảm 4 ở seed 2026. Độ lệch chuẩn mẫu của Accuracy tăng từ 1,10 lên 2,40 điểm phần trăm. Vì cả ba seed cùng đánh giá 210 ảnh, 630 lượt dự đoán có liên hệ với nhau. Với ba seed, chưa đủ cơ sở khẳng định V5 luôn tốt hơn trên dữ liệu mới.

## Đối chiếu với V4

| Tập | Accuracy V4 (%) | Accuracy V5 (%) | Δ (điểm) | Macro-F1 V4 (%) | Macro-F1 V5 (%) | Δ (điểm) |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 96,39 ± 0,61 | 96,98 ± 0,61 | +0,58 | 96,39 ± 0,62 | 96,97 ± 0,62 | +0,58 |
| NEU Clean | 98,70 ± 0,42 | 99,63 ± 0,42 | +0,93 | 98,71 ± 0,42 | 99,63 ± 0,42 | +0,92 |
| Enriched | 86,35 ± 1,10 | 87,94 ± 2,40 | +1,59 | 86,23 ± 1,12 | 87,81 ± 2,40 | +1,58 |
| Motion Blur 7 px | 67,50 ± 2,82 | 83,89 ± 3,09 | +16,39 | 61,57 ± 3,80 | 82,10 ± 4,41 | +20,53 |
| Motion Blur 11 px | 51,67 ± 3,47 | 66,94 ± 2,82 | +15,28 | 44,31 ± 3,23 | 61,37 ± 2,60 | +17,06 |
| Motion Blur gộp | 59,58 ± 3,07 | 75,42 ± 2,29 | +15,83 | 53,25 ± 3,59 | 72,35 ± 2,80 | +19,10 |
| Glare | 95,28 ± 2,00 | 97,50 ± 1,67 | +2,22 | 95,32 ± 1,94 | 97,50 ± 1,67 | +2,17 |

Mức tăng lớn nhất về Macro-F1 nằm ở nhòe 7 px, từ 61,57% lên 82,10%. Khi gộp hai mức nhòe, Macro-F1 tăng 19,10 điểm. Ở nhòe 11 px, F1 của crazing vẫn chỉ đạt 1,09%, với 157/180 lượt bị nhầm sang rolled-in_scale. Việc thay đổi hướng và tỉ lệ khi học có thể giảm phụ thuộc vào kết cấu cục bộ. Cần tách riêng EMA và tăng cường dữ liệu để đo đóng góp của từng thay đổi.

Các bảng ghi trung bình ± độ lệch chuẩn mẫu. Chênh lệch tính từ số liệu đầy đủ trước khi làm tròn. Hai tập nhòe và Glare đều xuất phát từ NEU Clean. Motion Blur gộp chứa cả 7 px và 11 px. Không cộng các dòng này thành một điểm tổng.

## Lỗi từng lớp trên Enriched

| Lớp thật | Đúng V4 | Đúng V5 | F1 V5 (%) | Nhầm nhiều nhất ở V5 |
|---|---:|---:|---:|---|
| crazing | 100/105 | 101/105 | 90,64 | pitted_surface, scratches (2) |
| inclusion | 99/105 | 103/105 | 98,10 | rolled-in_scale (2) |
| patches | 83/105 | 86/105 | 84,57 | scratches (12) |
| pitted_surface | 80/105 | 81/105 | 80,15 | scratches (13) |
| rolled-in_scale | 105/105 | 105/105 | 99,06 | Không có |
| scratches | 77/105 | 78/105 | 74,32 | patches (12) |

Ba lớp scratches, pitted_surface và patches chiếm 70/76 lỗi trên Enriched. Tính cả hai chiều, scratches và patches bị nhầm lẫn 24 lượt, scratches và pitted_surface cũng bị nhầm lẫn 24 lượt. Mỗi lớp có 35 ảnh, tương ứng 105 lượt qua ba seed. Cần kiểm tra các cặp này trên train và validation khi xây dựng thử nghiệm mới.

![Ma trận nhầm lẫn Enriched](enriched_confusion.png)

![Loss và điểm validation](learning_curves.png)

## Tái lập và kiểm tra

[Notebook huấn luyện](07_Train_MobileViT_S_V5_Kaggle.ipynb) · [Mã EMA](src/engine/v5.py) · [Trainer](src/engine/trainer.py) · [Cấu hình](configs/mobilevit_s.yaml) · [Thử nghiệm suy luận V4](../v4_tta/README.md)

Để kiểm tra sau khi tải cả kho, cài môi trường ghi trong [environment.json](environment.json) và chạy `python experiments/v5/verify_v5.py` từ thư mục gốc. Script dùng CPU, kiểm tra SHA-256, ba checkpoint, lịch sử, epoch tốt nhất và tính lại Accuracy từ ma trận nhầm lẫn. Dữ liệu và checkpoint ở thư mục gốc kho thuộc V4. Các tệp V5 nằm riêng trong `experiments/v5/`.

## Thiết kế

Giữ kiến trúc MobileViT-S đa tỉ lệ + SE của V4. Tên kiến trúc trong checkpoint là `mobilevit_s_ms_se`, tên công thức huấn luyện là `v5_texture_ema`. Mỗi seed 42, 123 và 2026 khởi tạo từ đầu, chạy 80 epoch với AMP FP16, batch 32, AdamW, LR 0,001, weight decay 0,0005 và label smoothing 0,05. Warmup 5 epoch rồi cosine về 0,00001, không dừng sớm. Chỉ sau CUDA OOM mới dùng 2 vi lô 16 và ghi lại vì thống kê BatchNorm thay đổi.

- Giữ nguyên roi224-v1.0.0.zip, 6.600 ảnh train, 342 ảnh validation, chuẩn hóa theo train, fusion_3ch 224 × 224 và sáu lớp. Chỉ trong train, lật ngang, lật dọc và chuyển vị độc lập với xác suất 0,5. Xác suất cắt ảnh là 0,55 với cạnh từ 80% đến 100%, nội suy về 224. Thay đổi tương phản ±15%. Ba kênh cùng dùng một phép biến đổi hình học.
- Mục đích là giảm phụ thuộc vào vị trí, hướng và độ tương phản của khuyết tật. EMA làm trơn trọng số và thống kê BatchNorm sau mỗi bước AdamW thành công. Hệ số tại bước t là `min(0.995, (1+t)/(10+t))`. Checkpoint tốt nhất dùng Macro-F1 validation của EMA, khi hòa trong ngưỡng 0,00001 thì ưu tiên loss thấp hơn.
- Đánh giá các tập test khi cả ba seed hoàn tất. Mỗi ảnh chỉ được suy luận một lần cho mỗi seed. Vì thay đổi đồng thời tăng cường dữ liệu và EMA, kết quả đo tác dụng chung của hai thay đổi. Enriched từng được báo cáo cho V4 nên cần thêm tập độc lập để xác nhận khả năng tổng quát hóa ngoài benchmark.

## Chạy lại

1. Nhập notebook vào Kaggle, giữ riêng tư nếu sử dụng dữ liệu cá nhân. Chọn GPU T4 x2, bật Internet. Tiến trình chỉ nhìn thấy một T4. Chọn `TRAIN` trong một thư mục đầu ra mới, rồi Save Version → Save & Run All (Commit) → Run with GPU for this session. Không cần duy trì phiên tương tác.
2. Notebook cài torch 2.14.1+cu130, torchvision 0.29.1+cu130, timm 1.0.32 và thop. Mã nhúng dựa trên [bản nền 720c8cd](https://github.com/lemonsodacute/vision-attention-ml/tree/720c8cd4bfb916041e3d8418905500a202418869). SHA-256 gói V5 là `b7ac9ae54a50f3c9048b8d0ff90d265bead37823536f316a83ce8f15bb002f1e`. Notebook tải hai hình kiểm tra và ZIP ROI có SHA-256 cố định. Có thể gắn ZIP gốc qua Input. Các file Python rời ở đây chỉ trích phần thay đổi để đọc, mã đầy đủ nằm trong notebook.
3. Chạy thử lưu và khôi phục hai epoch rút gọn trong thư mục tạm. Lượt chính ghi vào `/kaggle/working/v5/seed{42,123,2026}/`. Mỗi seed có `last.pth` với cả hai bộ trọng số, optimizer, scheduler, AMP, RNG và DataLoader, `best.pth` với EMA tốt nhất, `epochs/epoch_NNN.json`, `history.json`, `config.json` và `evaluation.json` sau đánh giá.
4. Chỉ khi Kaggle đã lưu được đầu ra, có thể gắn lại thư mục `v5` làm Input, chọn `RESUME` và đặt `RESUME_DIR` trỏ tới thư mục chứa `transfer.json` và các thư mục seed. Bản chạy chưa xuất đầu ra có thể mất tiến độ nếu máy Kaggle gặp sự cố.
5. Kiểm tra `v5/all_epochs.json`, `v5/epochs_json.zip`, `v5/mobilevit_s_ms_se_bs32.zip` và `v5_enriched.json` trong Output. Tệp cuối kiểm tra lại Accuracy từ ma trận nhầm lẫn và tính trung bình trên ba seed, không lấy kết quả tốt nhất trong ba seed.
