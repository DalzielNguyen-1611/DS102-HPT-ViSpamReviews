# Kiểm tra kết quả từ xác suất đã lưu

[Trang chính](../../README.md) · [Điểm và nhật ký](../) · [Mã kiểm tra](../../src/tools/verify.py)

## 1. Kiểm tra ngay sau khi tải repo

Chạy tại thư mục gốc với Python 3.11 và NumPy. Các bước này chạy trên CPU, không tải mô hình và không huấn luyện lại.

```bash
python -m pip install numpy
python src/tools/verify.py
```

Kết quả dự kiến là `Test OK | 3974 predictions | anchor 159 | changed 56`. Script ghép xác suất của ba nhánh rồi so sánh mã SHA-256 của chuỗi nhãn dự đoán với [mã đối chiếu](reference.json) tính từ CSV nộp gốc. **Public Macro-F1 0,80773** do hệ thống môn học chấm. Muốn kiểm tra độc lập điểm này cần hệ thống chấm hoặc nhãn Test tương ứng.

## 2. Tính lại điểm từ nhãn của môn học

Đặt `ds102_train.csv` và `ds102_dev.csv` vào `dataset/` theo đúng thứ tự dòng gốc, giữ cột `spam_label`. Có thể thay `dataset` bằng đường dẫn thư mục chứa hai tệp.

```bash
python src/tools/verify.py --data dataset
```

| Tệp | Dữ liệu đánh giá | Đối chiếu |
| --- | --- | --- |
| [single_dev.npz](single_dev.npz) | 1.590 mẫu Dev, 15 mô hình trước tinh chỉnh, 12 bản tinh chỉnh và CNN-LSTM | [28 cặp điểm Macro-F1 và Accuracy](dev_comparison.csv) |
| [six_dev.npz](six_dev.npz) | 6 thành phần riêng của nhánh A trên Dev | [Trọng số đã lưu](../Ensemble/Mega_Blend/mega_blend_results.json) cho Macro-F1 0,73544 |
| [phobert_oof.npz](phobert_oof.npz) | 14.306 mẫu Train, 5 fold cho từng cấu hình | 20 dòng [E15](../phobert-e15/E15_fold_metrics.csv) và 5 dòng [E17](../phobert-e17/E17_PhoBERT_metrics.csv) |
| [stack_oof.npz](stack_oof.npz) | 15.896 mẫu theo thứ tự Train rồi Dev, 4 mô hình cơ sở và 4 đầu ra tầng meta | [40 dòng theo fold](../stacking/oof_by_fold.csv) và [8 dòng tổng hợp](../stacking/oof_summary.csv), Macro-F1 gộp của tổ hợp là **0,79698** |

Mỗi ma trận có bốn cột xác suất theo thứ tự lớp 0, 1, 2, 3. Dự đoán là lớp có xác suất lớn nhất. Với dự đoán ngoài fold (OOF), mỗi dòng dùng mô hình được huấn luyện trên các fold còn lại. Dùng `folds` (0–4) trong tệp stacking hoặc `E15_folds` và `E17_folds` (1–5) trong tệp PhoBERT để lọc theo fold. Điểm gộp tính trên toàn bộ dự đoán OOF có thể khác trung bình năm điểm.

### Đọc các chênh lệch ở mô hình đơn

[dev_comparison.csv](dev_comparison.csv) giữ nguyên tên trong `cached_probs_28models.npz`. Cột `cache_*` tính từ xác suất Dev. Cột `metrics_json_*` trích từ các lần chạy riêng trong `results/Single models/` và `results/Feature fusion/CNN-LSTM/`. Script kiểm tra cả điểm tính lại lẫn trạng thái so sánh với số liệu lịch sử, có tính đến làm tròn 4 chữ số.

- **19/28** cấu hình khớp cả hai chỉ số. **9/28** có chênh lệch, gồm CNB, Linear SVM, Logistic Regression, Random Forest, Bi-GRU, TextCNN, ALBERT, DenyBert ở nhóm `Pre` và Random Forest ở nhóm `Tuned`.
- Tên `Pre` trong cache không đảm bảo đúng checkpoint trước tinh chỉnh. [Script tạo cache ban đầu](../../src/Ensemble/benchmark_all_8178_ensembles.py) ưu tiên checkpoint đã tinh chỉnh cho GRU và CNN. Hai phiên bản của từng mô hình này cho cùng nhãn trên Dev. Hai ma trận Dev của DenyBert trùng hoàn toàn.
- Khi tạo cache 28 cấu hình, Random Forest đã tinh chỉnh dùng chung ma trận đặc trưng với Logistic Regression. [Script tinh chỉnh riêng](../../src/Single%20models/Random%20Forest/tune.py) tạo TF-IDF với tối đa 5.000 đặc trưng. Chưa xác định được nguyên nhân cho mọi dòng lệch. Không dùng các dòng này để kết luận mức cải thiện trước và sau tinh chỉnh.

[Nhật ký Optuna](single_optuna.csv) trích 174 lượt từ 6 cơ sở dữ liệu của BERT, CatBoost, DenyBert, LightGBM, LSTM và RoBERTa (PhoBERT). Có 169 lượt hoàn tất và 5 lượt DenyBert thất bại để trống điểm. Cột `parameters` chứa giá trị siêu tham số thực. Điểm mục tiêu của một lượt có thể khác điểm của lần huấn luyện cuối. Xem riêng [Optuna ViSoBERT](../visobert/optuna_trials.csv).

## 3. Xuất lại CSV nộp bài

Lấy `ds102_samplesubmission.csv` từ môn học để cung cấp cột `ID`. Script kiểm tra thứ tự và từng cặp ID, nhãn qua mã đối chiếu trước khi tạo tệp mới. Bỏ `--out` nếu chỉ cần kiểm tra.

```bash
python src/tools/verify.py --template dataset/ds102_samplesubmission.csv --out outputs/replayed.csv
```

[final_test.npz](final_test.npz) chứa xác suất stacking, hai cấu hình PhoBERT, sáu thành phần nhánh A, hệ số lớp và 159 nhãn anchor **do nhóm dự đoán** theo thứ tự các dòng được kích hoạt. Script trộn stacking, trung bình hai PhoBERT và tổ hợp sáu mô hình theo tỷ lệ 72/14/14. Nếu xác suất cao nhất dưới 0,55, nhãn anchor nhận trọng số 0,25. Sau khi nhân hệ số lớp và chọn lớp có điểm cao nhất, 56 dự đoán thay đổi.

Gói này kiểm tra từ các đầu ra đã lưu, bao gồm anchor lịch sử. [Giới hạn khi tái tạo nhãn Master](../../docs/pipeline.md#a) vẫn áp dụng nếu chạy lại các bước trước đó. Mã đối chiếu thứ nhất dùng 3.974 nhãn dạng `uint8`. Mã thứ hai dùng UTF-8 cho từng dòng `ID,spam_label\n` theo giá trị thực, không có tiêu đề. Cả hai mã chỉ kiểm tra tính nhất quán với bản lưu của nhóm.

Các tệp NPZ chỉ chứa mảng số, đọc bằng `np.load(path, allow_pickle=False)`. Nhóm đã loại bỏ ID, nhãn thật, văn bản, checkpoint và các dự đoán Test không cần cho bước ghép cuối.
