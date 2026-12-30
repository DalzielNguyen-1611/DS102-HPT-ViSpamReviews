# Kết quả và nhật ký huấn luyện

[Trang chính](../README.md) · [Hướng dẫn chạy](../docs/pipeline.md) · [Siêu tham số mô hình đơn](Single%20models/) · [Trọng số ensemble](Ensemble/)

[Kiểm tra kết quả bằng NumPy](verification/) · [28 cấu hình trên Dev](verification/dev_comparison.csv) · [174 lượt Optuna của 6 mô hình đơn](verification/single_optuna.csv)

Chạy `python src/tools/verify.py` từ thư mục gốc để đối chiếu 3.974 dự đoán cuối. Thêm `--data dataset` để tính lại điểm Dev và OOF từ Train và Dev của môn học. **9/28 cấu hình Dev** cho điểm khác báo cáo từng lần chạy. [Bảng đối chiếu](verification/dev_comparison.csv) giữ cả hai bộ số liệu.

## 1. PhoBERT trên 14.306 mẫu Train

| Cách chia dữ liệu | Kết quả | Nhật ký |
| --- | --- | --- |
| E15 · Phân tầng theo lớp | [Điểm 20 lượt chạy](phobert-e15/E15_fold_metrics.csv) · [Tổng hợp 4 cấu hình](phobert-e15/E15_aggregate_metrics.csv) | [20 tệp JSON](phobert-e15/logs/) |
| E17 · Chia nhóm theo tên sản phẩm | [Điểm 5 fold](phobert-e17/E17_PhoBERT_metrics.csv) · [Kiểm tra trùng sản phẩm](phobert-e17/group_cv_folds_audit.csv) | [5 tệp JSON](phobert-e17/logs/) |

Mỗi tệp JSON ghi cấu hình, fold, epoch tốt nhất, thời gian huấn luyện tính bằng giây, Macro-F1 và Accuracy trên phần dữ liệu giữ lại. Ví dụ, [E15-A, fold 1](phobert-e15/logs/log_A_fold1.json) chọn epoch 7, chạy trong 860,96 giây và đạt Macro-F1 0,7698. Có thể đối chiếu với dòng đầu của [CSV theo fold](phobert-e15/E15_fold_metrics.csv).

Nhóm dùng **E15-A và E17-A** trong bản nộp cuối. Cả hai chỉ đọc bình luận. E15-B, C và D là các cấu hình so sánh khi thêm siêu dữ liệu, TF-IDF hoặc cả hai.

- [Mã cấu hình](../src/Feature%20fusion/E15_PhoBERT_Fusion/config.py) · [Huấn luyện và ghi log](../src/Feature%20fusion/E15_PhoBERT_Fusion/train.py) · [Chia fold E17](../src/Ensemble/E16_E17_Pipeline/run_e17_groupcv.py)
- Thư mục gốc của các lần chạy là `results/Feature fusion/E15_PhoBERT_Fusion/` và `results/Ensemble/E17_GroupCV/`.

## 2. Stacking trên 15.896 mẫu Train và Dev

| Tệp | Nội dung |
| --- | --- |
| [oof_by_fold.csv](stacking/oof_by_fold.csv) | 40 dòng gồm 8 mô hình hoặc tổ hợp × 5 fold, với số mẫu, Macro-F1 và F1 từng lớp |
| [oof_summary.csv](stacking/oof_summary.csv) | Điểm trung bình, độ lệch chuẩn giữa các fold và kết quả gộp trên toàn bộ dự đoán ngoài fold (OOF) |

Bốn mô hình cơ sở là Linear SVM, Qwen3-4B, Gemma-3-4B và ViSoBERT. Các dòng còn lại ghi kết quả của ba mô hình tầng trên và tổ hợp của chúng. Nhánh này đánh số fold từ 0 đến 4, còn E15 và E17 dùng 1 đến 5.

[Mã đánh giá OOF](../src/Feature%20fusion/evaluate_meta_oof.py) ghi các bảng vào `results/Feature fusion/Final_Ensemble_15896/meta_oof_evaluation/`. [Mã stacking và ghép bản nộp](../src/Feature%20fusion/step4_final_stack_and_blend.py) mô tả các bước tiếp theo.

### Qwen3-4B, Gemma-3-4B và ViSoBERT

Bảng dưới đây trích Macro-F1 từ [kết quả OOF theo fold](stacking/oof_by_fold.csv). Nhấn vào tên mô hình để xem mã huấn luyện.

| Mô hình | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3-4B](../src/Feature%20fusion/step2_train_qwen3_4b_qlora.py) | 0,78906 | 0,78263 | 0,76322 | 0,74987 | 0,76022 |
| [Gemma-3-4B](../src/Feature%20fusion/step3_train_gemma3_4b_qlora.py) | 0,76888 | 0,77077 | 0,77768 | 0,75224 | 0,74556 |
| [ViSoBERT](../src/Feature%20fusion/step4_train_visobert.py) | 0,75016 | 0,74833 | 0,76222 | 0,75754 | 0,75275 |

Sau mỗi fold, cả ba script in điểm ra màn hình, lưu xác suất dự đoán rồi xóa thư mục checkpoint tạm. Các tệp đã lưu của đợt huấn luyện 5 fold không chứa loss hay điểm đánh giá theo epoch.

### Lịch sử tinh chỉnh ViSoBERT

[CSV lịch sử Optuna](visobert/optuna_trials.csv) trích từ `optuna_visobert.db` của nhóm. [Script tinh chỉnh](../src/Feature%20fusion/tune_visobert_optuna.py) đặt mục tiêu 40 lượt và dùng fold 0 để đánh giá. Cơ sở dữ liệu lưu 29 lượt, gồm 28 lượt hoàn tất và 1 lượt thất bại (lượt 28, để trống điểm).

Mỗi dòng ghi thời gian bắt đầu và kết thúc, trạng thái, siêu tham số và Macro-F1 trên fold 0. Cột `configured_epochs` là số epoch dự kiến. Lượt 14 đạt điểm cao nhất trong các lượt đã lưu (**0,77115**). Điểm này chỉ dùng để so sánh các cấu hình trong đợt tinh chỉnh riêng.

## 3. Cách đọc kết quả

**0,79698** là Macro-F1 gộp của tổ hợp stacking trước khi điều chỉnh điểm lớp trên dữ liệu có nhãn. **0,80773** là Public Macro-F1 của bản nộp cuối sau khi ghép ba nhánh và áp dụng anchor trên phần Test công khai. Hai điểm được đo trên hai tập khác nhau.

Các tệp lưu lại quá trình huấn luyện PhoBERT, lịch sử tinh chỉnh ViSoBERT và kết quả đánh giá theo fold. Chúng không xác minh độc lập tác giả hay điểm Public. Nhóm chỉ công bố các mảng dự đoán cần cho việc kiểm tra và giữ riêng dữ liệu gốc, ID, nhãn thật cùng checkpoint. Xem [giới hạn khi dựng lại nhãn Master](../docs/pipeline.md#a) trước khi tái lập.
