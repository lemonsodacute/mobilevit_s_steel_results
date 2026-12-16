# MobileViT-S V6 · Hai trong ba tập vượt 90% Accuracy

[Notebook xem kết quả](10_Results_MobileViT_S_V6.ipynb) · [Báo cáo HTML](Bao_cao_MobileViT_S_V6.html) · [Checkpoint](checkpoints/) · [240 JSON](histories/) · [Bộ số liệu test](evaluation/) · [Phân tích mô hình](analysis.md)

**Accuracy trung bình qua ba seed đạt 99,26% trên Motion Blur 7 px và 98,89% trên Motion Blur 11 px. Enriched đạt 89,68%, tăng 1,75 điểm phần trăm so với V5. Tổng cộng đúng 565/630 lượt, còn thiếu 3 lượt để vượt 90%.**

V6 học từ đầu trên 6.600 mẫu, 80 epoch cho mỗi seed, batch vật lý 32 và AMP FP16 trên Tesla T4. Cả ba lượt dùng PyTorch 2.14.1+cu130 và timm 1.0.32. Chọn trọng số EMA bằng Macro-F1 trên 342 ảnh validation, ưu tiên loss thấp hơn khi hòa. Cả ba seed được chốt trước khi chấm test.

## Lượt đúng và Accuracy từng seed

| Seed | Best epoch | Enriched | Nhòe 7 px | Nhòe 11 px |
|---:|---:|---:|---:|---:|
| 42 | 66 | 189/210 (90,00%) | 358/360 (99,44%) | 357/360 (99,17%) |
| 123 | 70 | 188/210 (89,52%) | 358/360 (99,44%) | 356/360 (98,89%) |
| 2026 | 40 | 188/210 (89,52%) | 356/360 (98,89%) | 355/360 (98,61%) |

Mỗi ảnh được chấm độc lập bởi ba mô hình. Seed 42 đạt đúng 90% trên Enriched. Hai seed còn lại cùng đạt 89,52%. Độ lệch chuẩn mẫu trên Enriched giảm từ 2,40 xuống 0,27 điểm phần trăm. Ba seed dùng cùng 210 ảnh nên 630 lượt dự đoán có liên hệ với nhau.

## So sánh V5 và V6

| Tập | Accuracy V5 (%) | Accuracy V6 (%) | Δ (điểm) | Macro-F1 V5 (%) | Macro-F1 V6 (%) | Δ (điểm) |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 96,98 ± 0,61 | 97,95 ± 0,29 | +0,97 | 96,97 ± 0,62 | 97,95 ± 0,29 | +0,99 |
| NEU Clean | 99,63 ± 0,42 | 99,26 ± 0,16 | -0,37 | 99,63 ± 0,42 | 99,26 ± 0,16 | -0,37 |
| Enriched | 87,94 ± 2,40 | 89,68 ± 0,27 | +1,75 | 87,81 ± 2,40 | 89,55 ± 0,32 | +1,74 |
| Motion Blur 7 px | 83,89 ± 3,09 | 99,26 ± 0,32 | +15,37 | 82,10 ± 4,41 | 99,26 ± 0,32 | +17,16 |
| Motion Blur 11 px | 66,94 ± 2,82 | 98,89 ± 0,28 | +31,94 | 61,37 ± 2,60 | 98,89 ± 0,28 | +37,52 |
| Motion Blur gộp | 75,42 ± 2,29 | 99,07 ± 0,29 | +23,66 | 72,35 ± 2,80 | 99,07 ± 0,29 | +26,72 |
| Glare | 97,50 ± 1,67 | 97,41 ± 0,64 | -0,09 | 97,50 ± 1,67 | 97,41 ± 0,64 | -0,09 |

V6 đã học với nhòe 7 và 11 px tổng hợp từ ảnh train. Kết quả phản ánh khả năng xử lý dạng nhòe đã biết. Ở 11 px, số lượt nhận đúng crazing tăng từ 1/180 lên 180/180. So với V5, Accuracy trên NEU Clean giảm 0,37 điểm và Glare giảm 0,09 điểm. Nhiều yếu tố thay đổi cùng lúc nên chưa thể quy riêng mức tăng cho Coordinate Attention, kết hợp đặc trưng hay tăng cường dữ liệu.

Bảng dùng trung bình ± độ lệch chuẩn mẫu. Chênh lệch tính trước khi làm tròn. Tập nhòe gộp chứa cả 7 px và 11 px. Các tập nhòe và chói đều được tạo từ cùng 360 ảnh NEU Clean. Mô hình có 5,51 triệu tham số và 1,437 G MACs theo THOP, chưa tính đầy đủ các phép toán chức năng.

## Lỗi theo lớp trên Enriched

| Lớp thật | Đúng V5 | Đúng V6 | F1 V6 (%) | Nhầm nhiều nhất ở V6 |
|---|---:|---:|---:|---|
| crazing | 101/105 | 104/105 | 94,98 | pitted_surface (1) |
| inclusion | 103/105 | 102/105 | 97,16 | rolled-in_scale (3) |
| patches | 86/105 | 91/105 | 87,51 | scratches (9) |
| pitted_surface | 81/105 | 82/105 | 82,42 | scratches (15) |
| rolled-in_scale | 105/105 | 105/105 | 98,14 | Không có |
| scratches | 78/105 | 81/105 | 77,10 | patches (12) |

Ba lớp scratches, pitted_surface và patches chiếm 61/65 lượt sai trên Enriched. Có 15 lượt pitted_surface bị gán thành scratches và 9 lượt theo chiều ngược lại. Hai lớp patches và scratches bị nhầm lẫn tổng cộng 21 lượt. Mỗi lớp có 35 ảnh tương ứng 105 lượt dự đoán. Đây là các lỗi cần đối chiếu trên train và validation ở thí nghiệm tiếp theo.

![Ma trận nhầm lẫn](confusion.png)

![Quá trình huấn luyện](learning_curves.png)

## Kiểm tra tệp đã công bố

Sau khi tải nhánh này và cài các thư viện trong [environment.json](environment.json), chạy `python experiments/v6/verify_v6.py` từ thư mục gốc. Script kiểm tra SHA-256, nạp ba checkpoint trên CPU bằng `weights_only=True` và `strict=True`, xác nhận kích thước đầu ra, đối chiếu từng JSON với lịch sử và tính lại Accuracy từ ma trận nhầm lẫn. Thư mục `experiments/v6` chứa toàn bộ kết quả V6. Thư mục gốc vẫn giữ báo cáo V4.

Khi nạp checkpoint V6, sử dụng `src/models` trong thư mục V6 như trong [verify_v6.py](verify_v6.py). Mô hình V6 có thêm lớp nên cần mã V6 tương ứng.

## Thiết kế và cách tái lập

[Notebook train trên Kaggle](09_Train_MobileViT_S_V6_Kaggle.ipynb) · [Mô hình](src/models/mobilevit_s_variants.py) · [Tăng cường dữ liệu và EMA](src/engine/v6.py) · [Trainer](src/engine/trainer.py) · [Cấu hình cơ sở](configs/mobilevit_s.yaml) · [Đối chứng V5](../v5/README.md)

Mục tiêu là Accuracy trung bình qua ba seed vượt 90% trên **từng tập** Enriched, Motion Blur 7 px và Motion Blur 11 px. Ngưỡng tương ứng là 568/630, 973/1.080 và 973/1.080 lượt dự đoán đúng. Mỗi seed dự đoán độc lập trên cùng tập ảnh. Không gộp phiếu dự đoán giữa các seed.

### Thay đổi so với V5

- Giữ các nhánh depthwise 3 × 3 và 5 × 5 cùng SE. Sau mỗi khối ghép đặc trưng MobileViT, Coordinate Attention học cổng theo hai trục và có kết nối dư. Với các tầng 96, 128 và 160 kênh, mô hình ghép trung bình và độ lệch chuẩn theo không gian thành 768 giá trị. Phép chiếu về 640 chiều đóng góp hệ số 0,35 vào vector cuối. Phần phân loại trả về 6 logits.
- Với xác suất 36% trên mỗi mẫu train, làm nhòe ngang 7 hoặc 11 px với xác suất bằng nhau trên ảnh xám rồi tính lại CLAHE và Sobel. Sau đó dùng phép lật, chuyển vị, cắt ảnh và thay đổi tương phản của V5. Phép chuyển vị có thể đổi phương nhòe. Giữ nguyên chuẩn hóa ước lượng trên train trước khi thêm nhòe.
- Trong 6.600 mẫu train, NEU chiếm 4.168, Severstal 1.622 và X-SDD 810. Loss từng mẫu được nhân hệ số 1 với NEU và 1,7 với hai nguồn còn lại, rồi chia tổng theo tổng trọng số của batch. Mục đích là cân bằng đóng góp của hai nhóm nguồn. Khi đánh giá, mô hình chỉ nhận ba kênh ảnh.
- V6 đã tiếp xúc với dạng nhòe cùng độ dài trong huấn luyện. Báo cáo riêng V6 khi so sánh khả năng chống nhòe với mô hình chưa học dạng nhiễu này. Không dùng ảnh test để huấn luyện hay chọn checkpoint. V6 thay đổi nhiều yếu tố cùng lúc nên kết quả đo tác động chung. Các tập test này từng được xem ở V5, cần một tập độc lập nếu muốn kiểm chứng khả năng tổng quát hóa ngoài bộ chuẩn.

### Chạy lại trên Kaggle

1. Nhập notebook 09, chọn GPU T4 x2 và bật Internet. Tiến trình dùng một T4. Chọn `TRAIN` và Save Version → Save & Run All → Run with GPU for this session. Notebook tự tải ROI phiên bản 1.0.0 của Kiên và kiểm tra SHA-256. Có thể gắn ZIP gốc qua Input. Mã nguồn đóng gói ngay trong notebook dựa trên [bản nền 720c8cd](https://github.com/lemonsodacute/vision-attention-ml/tree/720c8cd4bfb916041e3d8418905500a202418869). Các file rời ở đây phục vụ đọc mã và nạp mô hình.
2. Sau hai epoch thử rút gọn ở thư mục riêng, mỗi seed 42, 123, 2026 học từ đầu 80 epoch. Ảnh 224 × 224, fusion_3ch, AMP FP16, batch 32, AdamW với LR 0,001, weight decay 0,0005, warmup 5 epoch và cosine về 0,00001. Label smoothing 0,05, không early stopping. Chỉ chuyển sang 16 × 2 nếu có CUDA OOM.
3. Chọn EMA theo Macro-F1 trên 342 ảnh validation, ưu tiên loss thấp hơn khi hòa. Mỗi epoch ghi nguyên tử `last.pth` và lịch sử, cập nhật `best.pth` khi tốt hơn rồi xuất JSON từng epoch. Chỉ sau 240 epoch mới đánh giá các tập test.
4. Để tiếp tục từ đầu ra V6 đã lưu, gắn thư mục `v6` vào Input, chọn `RESUME`, điền `RESUME_DIR` trỏ tới thư mục chứa `transfer.json` và thư mục seed. Cần `last.pth` có trọng số hiện tại, EMA, optimizer, scheduler, scaler và RNG. Một phiên Kaggle chưa lưu được đầu ra có thể mất tiến độ khi máy chủ gặp sự cố.
5. Trong Output, tải `V6_results.zip` để lấy ba checkpoint tốt nhất, lịch sử, kết quả test, biểu đồ và gói mã. Các checkpoint tiếp tục huấn luyện nằm riêng dưới `v6/seed*/last.pth` trên Kaggle.
