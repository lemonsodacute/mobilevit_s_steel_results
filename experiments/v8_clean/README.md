# MobileViT-S V8 Clean

[Notebook có sẵn kết quả](20_Results_MobileViT_S_V8_Clean.ipynb) · [HTML ngoại tuyến](Bao_cao_MobileViT_S_V8_Clean.html) · [Notebook train](19_MobileViT_S_V8_Clean_Kaggle.ipynb) · [Mô hình](trial/src/models/mobilevit_s_variants.py) · [Cấu hình](trial/configs/mobilevit_s.yaml)

[Checkpoint](results/checkpoints/) · [240 JSON](results/histories/) · [Đánh giá](results/evaluation/) · [Bốn tập](results/macro_f1.csv) · [Bảy tập](results/summary.csv) · [Theo seed](results/metrics.csv) · [Môi trường](results/environment.json) · [Kiểm tra dữ liệu](results/v8_data_audit.json)

## Kết quả trên Kaggle Tesla T4

Blur gộp đạt 64,14 ± 6,53% Macro-F1, chưa vượt mục tiêu trung bình 65%. So với V6 BlurPool, chênh lệch là +2,91 điểm phần trăm. Có 2/3 seed tăng điểm. Độ lệch chuẩn giữa các seed tăng từ 2,66 lên 6,53 điểm. Enriched giảm 1,19 điểm.

Macro-F1 (%) trên sáu lớp, trung bình ± độ lệch chuẩn mẫu (ddof=1). Mỗi seed huấn luyện từ đầu 80 epoch. Chọn trọng số có Macro-F1 validation cao nhất, ưu tiên validation loss thấp hơn khi hòa trong dung sai 0,00001 trên thang 0–1. Chốt cả ba checkpoint trước khi chấm test.

| Seed | Best epoch | Clean | Glare | Enriched | Blur |
|---|---:|---:|---:|---:|---:|
| 42 | 55 | 99,44 | 98,33 | 89,49 | 69,49 |
| 123 | 50 | 99,44 | 98,89 | 92,32 | 56,86 |
| 2026 | 25 | 98,88 | 97,78 | 86,94 | 66,07 |
| Mean ± Std | — | 99,26 ± 0,32 | 98,33 ± 0,55 | 89,58 ± 2,69 | 64,14 ± 6,53 |

## So sánh với V6 BlurPool

| Tập | Ảnh / seed | V6 BlurPool | V8 Clean | Δ (điểm %) |
|---|---:|---:|---:|---:|
| Validation | 342 | 98,05 ± 0,45 | 98,05 ± 0,16 | -0,0018 |
| Clean | 360 | 99,54 ± 0,32 | 99,26 ± 0,32 | -0,28 |
| Glare | 360 | 98,34 ± 0,27 | 98,33 ± 0,55 | -0,0021 |
| Enriched | 210 | 90,77 ± 1,79 | 89,58 ± 2,69 | -1,19 |
| Blur | 720 | 61,23 ± 2,66 | 64,14 ± 6,53 | +2,91 |
| Blur 7 px | 360 | 72,08 ± 4,41 | 73,87 ± 5,77 | +1,80 |
| Blur 11 px | 360 | 48,79 ± 2,88 | 53,46 ± 7,59 | +4,67 |

Blur gộp tính trên 720 dự đoán mỗi seed, gồm 360 ảnh 7 px và 360 ảnh 11 px. Hai mức nhòe và Glare cùng xuất phát từ Clean. Tính Macro-F1 sau khi gộp ma trận nhầm lẫn của hai mức nhòe. Tính mọi chênh lệch trước khi làm tròn.

Chênh lệch Blur theo thứ tự seed 42, 123 và 2026 là +10,35, -3,46, +1,84 điểm phần trăm. Thí nghiệm này được đề xuất sau khi đã xem kết quả V6 BlurPool và V7. Cỡ mẫu ba seed chỉ cho phép mô tả biến động quan sát được. V6 Clean vẫn là đối chứng đúng kiến trúc nhóm yêu cầu.

## Khi ảnh bị nhòe

Trong 360 lượt dự đoán crazing trên ảnh nhòe, mô hình nhận đúng 19 lượt. Lỗi thường gặp nhất của lớp này là nhầm sang rolled-in_scale (284 lượt). Mỗi ảnh được chấm bởi ba mô hình nên đây là số lượt dự đoán. Bảng dưới ghi F1 theo lớp, trung bình ba seed.

| Lớp | V6 BlurPool gộp | V8 gộp | Δ (điểm %) | V8 7 px | V8 11 px |
|---|---:|---:|---:|---:|---:|
| crazing | 16,60 | 9,79 | -6,81 | 18,26 | 0,00 |
| inclusion | 66,61 | 76,96 | +10,36 | 88,12 | 68,51 |
| patches | 61,68 | 74,47 | +12,78 | 87,27 | 57,75 |
| pitted_surface | 61,63 | 62,68 | +1,04 | 79,93 | 42,04 |
| rolled-in_scale | 65,07 | 65,20 | +0,13 | 72,19 | 58,49 |
| scratches | 95,80 | 95,75 | -0,05 | 97,46 | 94,00 |

Cả ba seed đều có F1 bằng 0 ở lớp crazing khi nhòe 11 px. Ở mức nhòe này, mô hình vẫn nhận ra scratches với F1 trung bình 94,00%. Các vết nứt nhỏ có thể mất chi tiết dễ hơn các vết xước dài. Cần thí nghiệm riêng để kiểm tra giả thuyết này.

So với V6 BlurPool, chênh lệch F1 trên Blur gộp theo lớp (điểm phần trăm) là inclusion +10,36, patches +12,78, pitted_surface +1,04. Mỗi lớp đóng góp một phần sáu vào Macro-F1. Độ chênh ở 7 px là +1,80 điểm và ở 11 px là +4,67 điểm.

![F1 theo lớp trên Blur gộp](blur.png)

F1 theo lớp trên Blur gộp.

## Quá trình học

Ở 10 epoch cuối, chênh lệch accuracy train trừ validation trung bình là 2,83 điểm phần trăm, so với 2,72 của V6 BlurPool. Macro-F1 validation cùng giai đoạn đạt 97,15% so với 97,25%. Epoch tốt nhất chỉ là mốc lựa chọn bằng validation. Chỉ riêng mốc này chưa chứng minh học thuộc hay rò rỉ dữ liệu.

![Dấu chấm chỉ checkpoint được chọn theo validation](learning.png)

Dấu chấm chỉ checkpoint được chọn theo validation.

## RepMSDW thay đổi điều gì?

V8 thay khối đa tỉ lệ của V6 BlurPool ở ba tầng MobileViT. Mỗi kênh có bốn tích chập riêng 3×3, 5×5, 1×5 và 5×1 cùng đường tắt. Mỗi nhánh có BatchNorm. Hai nhánh bất đối xứng học từ các vùng ngang và dọc, với mục tiêu nhận ra kết cấu khi chi tiết suy giảm.

V8 dùng RepMSDW của Kiên (codebypython, ddd364a), tắt kích hoạt bên trong để dùng BN và SiLU sẵn có ở phép chiếu. Thí nghiệm thay toàn bộ khối nên chưa tách được đóng góp riêng của hai nhánh bất đối xứng, BatchNorm và đường tắt.

Bộ lọc BlurPool đối xứng 5×5 ở stem, 3×3 ở bốn bước tiếp theo tác động trên bản đồ đặc trưng. Giữ nguyên SE, ResCA, ghép mean/std từ 768 về 640 chiều với hệ số 0,35. Không đưa ảnh nhòe chuyển động vào train.

Bảng chi phí và độ trễ dùng mô hình nhiều nhánh đã huấn luyện. Có thể gộp các nhánh tuyến tính thành một tích chập depthwise 5×5 khi suy luận. Chỉ thử gộp trên bản sao ở chế độ eval để kiểm tra tính tương đương.

THOP đo 5.5213 M tham số và 1.4873 G MACs, tính cả lọc theo kênh. V6 BlurPool dùng 1.4840 G MACs. Độ trễ trên Kaggle Tesla T4 là 12,70 ± 0,09 ms/ảnh với batch 1, 100 lượt làm nóng và 300 lượt đo mỗi seed. timm 1.0.32, PyTorch 2.14.1+cu130.

## Điều kiện thí nghiệm

ROI roi224-v1.0.0.zip, fusion_3ch, 224 × 224. Dùng đúng 6.600 dòng train_aug.csv đã tăng cường ngoại tuyến. Có một cặp ảnh patches giống nhau trong train. Kiểm tra theo mã ảnh gốc, pixel và phép biến đổi D4 không phát hiện trùng giữa các phân vùng train, validation và test gốc.

AdamW, LR 0,001, weight decay 0,0005, warmup 5 epoch rồi cosine với eta_min 0,00001. Batch 32, AMP FP16, dropout 0,20, CrossEntropyLoss với label smoothing 0,05, ba nguồn cùng trọng số 1. Tắt tăng cường trực tuyến, EMA và dừng sớm.

## Tái lập và kiểm tra

Từ gốc repo, chạy `python experiments/v8_clean/verify_results.py` để kiểm tra SHA-256, 240 JSON, lịch sử lựa chọn checkpoint, đầu ra mô hình và số liệu bảy tập. Dùng môi trường trong [environment.json](results/environment.json) và các thư viện liệt kê trong notebook 19. Tạo lại báo cáo bằng `python experiments/v8_clean/build_report.py` với matplotlib và nbformat.

Notebook 19 mặc định ở TRAIN. Muốn chạy lại, chọn Tesla T4, bật Internet để cài phụ thuộc và tải đúng ROI đã khóa SHA-256. Chọn Save Version → Save & Run All. RESUME cần thư mục v8_clean của chính phiên này với transfer.json và seed*/last.pth. Thư mục results chỉ chứa ba checkpoint tốt nhất để đánh giá.

Tham khảo [mã RepMSDW của Kiên](https://github.com/codebypython/vision-attention-ml/blob/ddd364af9cc894a3c84a6931490233762fcf962a/src/models/rep_ms_dw.py).
