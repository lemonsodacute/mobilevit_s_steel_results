# Kiểm tra suy luận trên V4

Đánh giá lại ba checkpoint V4 đã công bố. Chạy [notebook](Evaluate_V4_Enriched.ipynb) trên Kaggle T4 với kết nối Internet. [Quy tắc chọn](decision.json) được lưu trước khi đánh giá Enriched. Xem [số liệu từng seed](results.json) và [mã nguồn](evaluate.py).

So sánh năm phương pháp trên validation. Ưu tiên số lượt đúng trên 126 ảnh validation ngoài NEU, sau đó dùng toàn bộ 342 ảnh validation khi hòa. Phương pháp được chọn kết hợp dự đoán qua tám hướng ảnh và bộ phân loại đặc trưng kết cấu học từ train. So với suy luận gốc, số lượt đúng tăng từ 343 lên 348 trên 378 lượt validation ngoài NEU và từ 989 lên 996 trên 1.026 lượt validation đầy đủ.

| Suy luận trên Enriched | 42 | 123 | 2026 | Accuracy trung bình ± độ lệch chuẩn mẫu |
|---|---:|---:|---:|---:|
| V4 gốc | 180/210 | 180/210 | 184/210 | 86,35 ± 1,10% |
| d4_blend | 179/210 | 182/210 | 179/210 | 85,71 ± 0,82% |

Cả ba ma trận nhầm lẫn của V4 gốc khớp các tệp đánh giá trong kho. Cải thiện trên validation không lặp lại trên Enriched. Thử nghiệm này được lưu riêng. Kết quả gộp dự đoán trong JSON không tham gia tính Accuracy trung bình ba seed.
