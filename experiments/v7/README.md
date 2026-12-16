# MobileViT-S V7 Clean

[Notebook huấn luyện](12_Train_MobileViT_S_V7_Clean_Kaggle.ipynb) · [Mô hình](src/models/mobilevit_s_variants.py) · [Cấu hình](configs/mobilevit_s.yaml) · [Giao thức Clean](src/engine/v7.py) · [Kiểm tra kết quả](verify_clean.py)

Đây là thí nghiệm kiến trúc riêng của Lê Nguyễn Châu Anh. [V6 Clean](../v6/clean/) tại commit `2293f21` vẫn là mốc giữ nguyên kiến trúc theo yêu cầu của nhóm. V7 sử dụng cùng giao thức huấn luyện và đánh giá. Do hai thay đổi được thử cùng lúc, chỉ có thể so sánh hiệu quả chung của chúng.

## Hai thay đổi so với V6 Clean

1. Tại mỗi stage 2, 3, 4, bổ sung một nhánh tích chập depthwise 7×7 song song với hai nhánh 3×3 và 5×5. Mục đích là mở rộng vùng quan sát của đặc trưng. Phép toán thực hiện trong mạng, không tạo ảnh nhòe. Giữ SE và Residual Coordinate Attention.
2. Ghép mean và std của ba stage thành vector 768 chiều. Một lớp tuyến tính và sigmoid dự đoán 640 hệ số theo từng ảnh. Tính `deep + sigmoid(gate(features)) * fusion(features)`. Trọng số gate khởi tạo bằng 0, bias bằng logit(0,35) để hệ số ban đầu khớp V6. Các lớp chung giữ cùng cách khởi tạo ở từng seed.

## Giao thức và cách chạy

Mở notebook trên Kaggle, chọn GPU T4 x2, bật Internet rồi chọn **Save Version → Save & Run All** với GPU. Chỉ một T4 được dùng cho mô hình. Notebook có sẵn mã nguồn và manifest. Nó kiểm tra SHA-256 của ROI `roi224-v1.0.0.zip`, thử lưu và nạp lại hai epoch rút gọn trong thư mục tạm rồi huấn luyện chính thức từ đầu.

- Dùng đúng 6.600 dòng `train_aug.csv` đã tăng cường ngoại tuyến, 224×224, fusion_3ch, 6 lớp. Không chia lại, không thêm motion blur, flip, transpose, crop hay contrast lúc train. Trọng số ba nguồn đều bằng 1. Không EMA.
- Ba seed 42, 123 và 2026, mỗi seed 80 epoch, batch vật lý 32, AMP FP16, pretrained=False. AdamW, LR 0,001, weight decay 0,0005, warmup 5 epoch rồi cosine với eta_min 0,00001. CrossEntropyLoss với label smoothing 0,05. Không dừng sớm.
- Chọn trọng số trực tiếp theo Macro-F1 validation, ưu tiên validation loss thấp hơn khi hòa. Chỉ chấm test sau khi chốt cả ba checkpoint. Gộp dự đoán Blur 7 px và 11 px trước khi tính Macro-F1 trên 720 lượt. Tính trung bình và độ lệch chuẩn mẫu qua ba seed (ddof=1).
- Xuất `V7_clean_results.zip` gồm checkpoint tốt nhất, lịch sử, JSON từng epoch, đánh giá từng seed, bảng 7 tập, Params (M), MACs (G) theo THOP và độ trễ T4 batch 1. Giữ riêng `v7_clean/seed*/last.pth` trên Kaggle để tiếp tục nếu có bản lưu. Chỉ dùng checkpoint cùng phiên bản và cấu hình.
- Kiểm tra gói đã giải nén bằng `python verify_clean.py <thư_mục_kết_quả>` trong thư mục này. Dùng `MobileViTSVariant("mobilevit_s_v7")` và nạp `model_state_dict` với strict=True.

Phiên Kaggle riêng tư `383726117`. SHA-256 gói mã nhúng `250f56789b272b419ebf58bcffa59b89e4be25899a0edeb3ab5878e1f38fcc29`.
