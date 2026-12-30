# Từ dữ liệu đến bản nộp của HPT

[Quay lại README](../README.md) · [Ghép từ cache](#replay) · [Nhánh A](#a) · [Nhánh B](#b) · [Nhánh C](#c) · [Xuất CSV](#export)

[![Sơ đồ ba nhánh tạo bản nộp của nhóm HPT](images/pipeline.png)](images/pipeline.png)

[Xem kết quả theo fold và nhật ký huấn luyện](../results/)

**Kiểm tra nhanh từ GitHub** bằng `python src/tools/verify.py` với NumPy. [Gói kiểm tra](../results/verification/) đã có các xác suất cần thiết. Có thể tính lại điểm Dev và OOF bằng dữ liệu môn học hoặc dựng CSV từ tệp nộp mẫu. Phần bên dưới dành cho quy trình dùng cache gốc trên máy nhóm.

<a id="replay"></a>
## Ghép từ cache có sẵn

Cài các thư viện bằng `python -m pip install -r src/tools/requirements-replay.txt`. Tệp JSON đã có trong Git. Đặt dữ liệu và các tệp còn lại theo cấu trúc dưới đây. Nếu dùng bản lưu cũ, chép các tệp cần thiết từ `res/` sang `results/` và giữ nguyên cấu trúc bên trong.

```text
dataset/ds102_test.csv
results/
├── Ensemble/
│   ├── E17_GroupCV/e17_a_test_probs.npz
│   ├── Mega_Blend/
│   │   ├── cached_mega_probs.npz
│   │   └── mega_blend_results.json
│   └── step2_anchor_080214_e15_override_075.csv
└── Feature fusion/
    ├── E15_PhoBERT_Fusion/e15_a_test_probs.npz
    └── Final_Ensemble_15896/final_stack_probs.npz
```

Dùng `python src/tools/submission.py replay` khi đã có đủ các tệp trên. Tiện ích mới này dùng lại các hàm đọc xác suất, kiểm tra ID và kiểm tra CSV trong [script cuối](../src/Feature%20fusion/step4_final_stack_and_blend.py). Nó đọc `P_stack_test` và `m_final` đã lưu. Cache stack không chứa ID, vì vậy phải giữ nguyên thứ tự Test khi tạo và khi đọc cache. Chỉ dùng tệp đáng tin cậy vì một số cache lịch sử chứa mảng đối tượng và được đọc với `allow_pickle=True`.

## Chuẩn bị cho huấn luyện

Dùng Python 3.11 và môi trường riêng. Cài PyTorch tương thích với GPU trước khi cài các gói còn lại. Hai script QLoRA dùng CUDA, BF16 và lượng tử hóa 4 bit. Cần quyền tải các mô hình Hugging Face tương ứng, bao gồm `google/gemma-3-4b-it`. Nếu cần xác thực, cấu hình `HF_TOKEN` qua môi trường. Các khoảng phiên bản trong requirements là gợi ý cài đặt vì nhật ký không ghi đủ phiên bản của từng lần chạy.

```bash
python -m venv .venv
# PowerShell trên Windows
.\.venv\Scripts\Activate.ps1
# Linux dùng lệnh source .venv/bin/activate
python -m pip install -r requirements.txt
```

| Tệp | Dòng | Mục đích |
|---|---:|---|
| `dataset/ds102_train.csv` | 14.306 | Huấn luyện A, B và một phần C |
| `dataset/ds102_dev.csv` | 1.590 | Chọn mô hình A, gộp cùng Train ở C |
| `dataset/ds102_test.csv` | 3.974 | Suy luận và giữ đúng thứ tự ID |
| `dataset/ds102_samplesubmission.csv` | 3.974 | Đối chiếu định dạng của cuộc thi |

Giữ các trường gốc `id`, `comment`, `rating`, `num_sold`, `num_review`, `category`, `product_name`, `description` và nhãn `spam_label` trên Train/Dev. Các script gốc có thể ghi đè đầu ra hoặc sử dụng lại cache cũ. Khi huấn luyện lại, dùng thư mục làm việc tách biệt với các kết quả lịch sử.

<a id="a"></a>
## A. Tổ hợp sáu mô hình và nhãn tham chiếu

1. [Các thư mục mô hình đơn](../src/Single%20models/) chứa `train.py` và `tune.py`. Huấn luyện trước rồi tinh chỉnh khi cần. Tên thư mục `RoBERTa` dùng cho PhoBERT-base-v2, `DenyBert` dùng cho mDeBERTa-v3-base. Ví dụ bên dưới minh họa một mô hình. Cần chuẩn bị các checkpoint còn lại theo đường dẫn trong [script tạo cache](../src/Ensemble/benchmark_all_8178_ensembles.py).
2. Tạo `cached_probs.npz`, xếp hạng các tổ hợp trên Dev rồi tinh chỉnh trọng số. Master dùng ba tổ hợp đầu trong [JSON đã lưu](../results/Ensemble/tuned_top_5_percent_ensembles.json) với tỷ lệ 45/35/20. Hai script tìm kiếm có thể thay thế JSON này.
3. Tạo bộ sáu mô hình và cache của nó. [Trọng số lưu sẵn](../results/Ensemble/Mega_Blend/mega_blend_results.json) thuộc khóa `ultra_mega_blend_6`. Hai bước này cần checkpoint PhoBERT đã tinh chỉnh, siêu tham số SVM và cache của các mô hình đơn.

```bash
python "src/Single models/RoBERTa/train.py"
python "src/Single models/RoBERTa/tune.py"
# Sau khi đã chuẩn bị các mô hình đơn còn lại
python src/Ensemble/benchmark_all_8178_ensembles.py
python src/Ensemble/benchmark_32k_and_get_top_5pct.py
python src/Ensemble/tune_top_5_percent_ensembles.py
python src/Ensemble/train_mega_blend.py
python src/Ensemble/optimize_ultra_mega_thresholds.py
```

**Nhãn nền** do đồng đội cung cấp trong `results/Ensemble/submission_blend_5way_f1_7616.csv`. [Script Team Blend gốc](../src/Ensemble/team_blend_top1.py) xuất các ngưỡng 0.75 và 0.80. Lệnh `team072` bổ sung cách áp cùng quy tắc ở ngưỡng 0.72 để tạo `submission_blend_target_080_thresh_072.csv`. Sau đó Master cập nhật các dự đoán bất đồng ở ngưỡng 0.76.

```bash
python src/tools/submission.py team072
python src/Ensemble/generate_target_080_fine_thresholds.py
```

**Lưu ý** bước thứ hai ghi vào `results/Ensemble/Mega_Blend/submission_target_080_thresh_76.csv`. Bản dựng lại từng lệch 19 nhãn. Muốn bám sát kết quả gốc, giữ CSV lịch sử tại đường dẫn này và bỏ qua bước dựng Master. [Script cập nhật DenyBert](../src/Ensemble/run_e2e_deny_and_conquer_top1.py) được lưu để đối chiếu vì có thể thay đổi `cached_probs.npz`.

<a id="b"></a>
## B. PhoBERT và bước cuối của anchor

E15-A chia năm fold theo lớp trên Train. E17-A dùng nhóm `product_name` để giữ các đánh giá cùng tên sản phẩm trong một fold. Cả hai chỉ đọc bình luận, dùng cấu hình [PhoBERT đã lưu](../results/Single%20models/RoBERTa/tuning/best_params.json).

```bash
python "src/Feature fusion/E15_PhoBERT_Fusion/run_experiment.py" --config A
python src/Ensemble/E16_E17_Pipeline/run_e17_groupcv.py --run-phobert
python src/Ensemble/step2_e15_test_anchor_override.py --export-probs e15
python src/Ensemble/step2_e15_test_anchor_override.py --export-probs e17
python src/Ensemble/step2_e15_test_anchor_override.py
```

Hai lệnh xuất xác suất cần đủ năm checkpoint cho mỗi biến thể và PhoBERT có sẵn trên máy. Lệnh cuối dùng riêng E15-A và nhãn Master. Với mẫu còn là Genuine, xác suất Fake hoặc Brand-only đạt ít nhất 0.75 có thể đổi nhãn. Đầu ra là `step2_anchor_080214_e15_override_075.csv`. Nhánh xác suất dùng trung bình cả E15-A và E17-A.

<a id="c"></a>
## C. Bốn mô hình và tầng stacking

```bash
python "src/Feature fusion/step1_prepare_folds_and_svm.py"
python "src/Feature fusion/step2_train_qwen3_4b_qlora.py" --fold -1
python "src/Feature fusion/step3_train_gemma3_4b_qlora.py" --fold -1
python "src/Feature fusion/step4_train_visobert.py" --fold -1 --lr 2.13e-5 --epochs 3
```

Bước đầu gộp Train và Dev, tạo `dataset/folds_15896.csv` với seed 42 và huấn luyện LinearSVC. Ba mô hình còn lại dùng cùng năm fold. Đối với ViSoBERT, lệnh trên dùng thông số báo cáo từ quá trình tìm kiếm. Mặc định script là 4 epoch và learning rate 2e-5. Lệnh gốc chính xác chưa được xác minh.

| Mô hình | Đầu vào | Đường dẫn dưới `results/Feature fusion/` |
|---|---|---|
| Linear SVM | TF-IDF từ và ký tự cùng 11 đặc trưng số | `LinearSVM_15896/svm_5fold_probs.npz` |
| Qwen3-4B | Bình luận kèm metadata dạng chữ | `Qwen3_4B_QLoRA/qwen3_4b_5fold_probs.npz` |
| Gemma-3-4B-IT | Cùng mẫu văn bản với Qwen3 | `Gemma3_4B_QLoRA/gemma3_4b_5fold_probs.npz` |
| ViSoBERT | Cùng sáu trường văn bản | `ViSoBERT_15896/visobert_5fold_probs.npz` |

Qwen3 và Gemma dùng `AutoModelForSequenceClassification` với `num_labels=4`. Đầu phân loại ánh xạ hidden state 2.560 chiều thành bốn logits và lấy kết quả ở token cuối khác padding. Script áp softmax theo chiều lớp trước khi lấy trung bình giữa các fold.

<a id="export"></a>
## Xuất ba bản nộp từ tầng stacking

Cần các cache của A, B, C, CSV anchor và `results/Feature fusion/Qwen3_4B_QLoRA/sub_qwen3_4b_5fold.csv` để đối chiếu. Kiểm tra cả hai cache PhoBERT và cache sáu mô hình trước khi chạy. Script gốc có thể bỏ qua nhánh bị thiếu và chuẩn hóa lại trọng số.

```bash
python "src/Feature fusion/step4_final_stack_and_blend.py" --e15-e17 "results/Feature fusion/E15_PhoBERT_Fusion/e15_a_test_probs.npz" "results/Ensemble/E17_GroupCV/e17_a_test_probs.npz"
```

Hai meta-learner Logistic Regression và CatBoost dùng 60 đặc trưng gồm 16 đặc trưng văn bản và sản phẩm, 16 xác suất, 16 log xác suất, 4 entropy và 8 thống kê theo lớp. Thành phần thứ ba học một tổ hợp lồi từ 16 xác suất. Cấu hình đã chọn trong lần chạy báo cáo trộn ba thành phần theo tỷ lệ 35/35/30. Một số đặc trưng văn bản được tính trên cả lô Test không nhãn.

Thư mục `results/Feature fusion/Final_Ensemble_15896/` nhận `final_stack_probs.npz` và ba CSV. Bản dùng để báo cáo là **`sub_final_3_blend_anchor_tiebreak.csv`**. Nếu đã có cache stack, dùng [chế độ replay](#replay) để tránh huấn luyện lại tầng meta.
