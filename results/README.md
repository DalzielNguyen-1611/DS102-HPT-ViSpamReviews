# Kết quả và nhật ký huấn luyện

[Trang chính](../README.md) · [Hướng dẫn chạy](../docs/pipeline.md)

Các tệp dưới đây được sao chép từ những lần chạy đã lưu của nhóm HPT. Thư mục này chỉ chứa số liệu tổng hợp theo mô hình, cấu hình và fold.

## 1. PhoBERT trên 14.306 mẫu Train

| Cách chia dữ liệu | Kết quả | Nhật ký |
| --- | --- | --- |
| E15 · Phân tầng theo lớp | [Điểm 20 lượt chạy](phobert-e15/E15_fold_metrics.csv) · [Tổng hợp 4 cấu hình](phobert-e15/E15_aggregate_metrics.csv) | [20 tệp JSON](phobert-e15/logs/) |
| E17 · Chia nhóm theo tên sản phẩm | [Điểm 5 fold](phobert-e17/E17_PhoBERT_metrics.csv) · [Kiểm tra trùng sản phẩm](phobert-e17/group_cv_folds_audit.csv) | [5 tệp JSON](phobert-e17/logs/) |

Mỗi tệp JSON ghi cấu hình, fold, epoch tốt nhất, thời gian huấn luyện tính bằng giây, Macro-F1 và Accuracy trên phần dữ liệu giữ lại. Ví dụ, [E15-A, fold 1](phobert-e15/logs/log_A_fold1.json) chọn epoch 7, chạy trong 860,96 giây và đạt Macro-F1 0,7698. Có thể đối chiếu với dòng đầu của [CSV theo fold](phobert-e15/E15_fold_metrics.csv).

Nhóm dùng **E15-A và E17-A** trong bản nộp cuối. Cả hai chỉ đọc bình luận. E15-B, C và D là các cấu hình so sánh khi thêm siêu dữ liệu, TF-IDF hoặc cả hai.

- [Mã cấu hình](../src/Feature%20fusion/E15_PhoBERT_Fusion/config.py) · [Huấn luyện và ghi log](../src/Feature%20fusion/E15_PhoBERT_Fusion/train.py) · [Chia fold E17](../src/Ensemble/E16_E17_Pipeline/run_e17_groupcv.py)
- Thư mục gốc của các lần chạy là `res/Feature fusion/E15_PhoBERT_Fusion/` và `res/Ensemble/E17_GroupCV/`.

## 2. Stacking trên 15.896 mẫu Train và Dev

| Tệp | Nội dung |
| --- | --- |
| [oof_by_fold.csv](stacking/oof_by_fold.csv) | 40 dòng gồm 8 mô hình hoặc tổ hợp × 5 fold, với số mẫu, Macro-F1 và F1 từng lớp |
| [oof_summary.csv](stacking/oof_summary.csv) | Điểm trung bình, độ lệch chuẩn giữa các fold và kết quả gộp trên toàn bộ dự đoán ngoài fold (OOF) |

Bốn mô hình cơ sở là Linear SVM, Qwen3-4B, Gemma-3-4B và ViSoBERT. Các dòng còn lại ghi kết quả của ba mô hình tầng trên và tổ hợp của chúng. Nhánh này đánh số fold từ 0 đến 4, còn E15 và E17 dùng 1 đến 5.

[Mã đánh giá OOF](../src/Feature%20fusion/evaluate_meta_oof.py) ghi các bảng vào `res/Feature fusion/Final_Ensemble_15896/meta_oof_evaluation/`. [Mã stacking và ghép bản nộp](../src/Feature%20fusion/step4_final_stack_and_blend.py) mô tả các bước tiếp theo.

## 3. Cách đọc kết quả

**0,79698** là Macro-F1 gộp của tổ hợp stacking trước khi điều chỉnh điểm lớp trên dữ liệu có nhãn. **0,80773** là Public Macro-F1 của bản nộp cuối sau khi ghép ba nhánh và áp dụng anchor trên phần Test công khai. Hai điểm được đo trên hai tập khác nhau.

Các tệp lưu lại quá trình huấn luyện PhoBERT và kết quả đánh giá theo fold. Chúng không xác minh độc lập tác giả hay điểm Public. Nhóm giữ riêng dữ liệu gốc, dự đoán từng mẫu và checkpoint. Xem [giới hạn khi dựng lại nhãn Master](../docs/pipeline.md#a) trước khi tái lập.
