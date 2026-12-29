# DS102 · HPT · ViSpamReviews

Phân loại đánh giá thương mại điện tử tiếng Việt thành bốn lớp bằng stacking và anchor blending. Nhóm HPT sử dụng phiên bản ViSpamReviews do cuộc thi DS102 cung cấp, có thêm thông tin sản phẩm và cách chia dữ liệu riêng.

**Public Macro-F1 cao nhất của nhóm là 0.80773.** Điểm này do hệ thống cuộc thi trả về trên phần Test công khai. Nhóm không có nhãn Test.

| Bản nộp | Public Macro-F1 |
|---|---:|
| Qwen3-4B | 0.79489 |
| Stacking bốn mô hình | 0.79874 |
| Trộn xác suất ba nhánh | 0.80293 |
| Thêm nhãn tham chiếu khi độ tin cậy thấp | **0.80773** |

## Ba nhánh tạo bản nộp

| Nhánh | Mã nguồn | Đầu ra |
|---|---|---|
| A | [Các mô hình đơn](src/Single%20models/) và [tổ hợp sáu mô hình](src/Ensemble/train_mega_blend.py) | Xác suất **U** và các bước xây dựng nhãn tham chiếu |
| B | [PhoBERT E15-A](src/Feature%20fusion/E15_PhoBERT_Fusion/) và [E17-A](src/Ensemble/E16_E17_Pipeline/run_e17_groupcv.py) | **P**, trung bình hai cách chia fold theo lớp và theo nhóm sản phẩm |
| C | [SVM, Qwen3, Gemma 3, ViSoBERT](src/Feature%20fusion/) và [tầng stacking](src/Feature%20fusion/step4_final_stack_and_blend.py) | Xác suất **S** và bốn hệ số điều chỉnh lớp **m** |

Mỗi dòng có bốn xác suất theo thứ tự `0 Genuine`, `1 Fake`, `2 Brand-only`, `3 Non-review`. Nhãn tham chiếu (anchor) là một nhãn dự đoán cho mỗi ID.

```python
# Một đánh giá. S, P, U và m là các vector bốn phần tử.
blend = 0.72 * S + 0.14 * P + 0.14 * U
if blend.max() < 0.55:
    blend = 0.75 * blend + 0.25 * one_hot(anchor)
label = (blend * m).argmax()
```

Ngưỡng áp dụng **trước** khi nhân hệ số lớp. Trong bản nộp của nhóm, 159 trong 3.974 đánh giá kích hoạt anchor và 56 đánh giá đổi nhãn so với bản chỉ trộn xác suất.

## Cách sử dụng

- **Đọc và chạy từng bước** theo [hướng dẫn huấn luyện và tạo bản nộp](docs/pipeline.md). Chạy lệnh từ thư mục gốc của repo.
- **Đã có các tệp xác suất của nhóm** thì dùng [tiện ích ghép CSV](tools/submission.py) mà không cần huấn luyện lại.
- **Chỉ có mã nguồn** thì có thể kiểm tra danh sách đầu vào còn thiếu bằng `python tools/submission.py replay --check`. Lệnh này chỉ kiểm tra đường dẫn.

```bash
python -m pip install -r requirements-replay.txt
python tools/submission.py replay --check
python tools/submission.py replay
```

Tiện ích tạo `outputs/sub_final_3_blend_anchor_tiebreak.csv` với hai cột `ID,spam_label`. Nếu đã có tệp trùng tên, dùng `--out` để chọn đường dẫn mới. Tiện ích dừng khi thiếu bất kỳ nhánh nào của cấu hình cuối.

## Phạm vi tái lập

Repo chứa mã nguồn, siêu tham số và trọng số tổ hợp. Dữ liệu cuộc thi, nhãn dự đoán của đồng đội, cache xác suất, checkpoint và file nộp được giữ riêng. Các tệp cần thiết được liệt kê trong [danh sách đầu vào](docs/pipeline.md#replay).

Nhóm nhận nhãn nền từ một bản nộp năm mô hình. Cấu hình nội bộ của bản đó chưa được xác minh. Khi dựng lại bước Master bằng cache hiện có, 19 trong 3.974 nhãn khác CSV trung gian đã nộp. Các bước sau dùng CSV lịch sử. Việc ghép các xác suất đã lưu và việc huấn luyện lại từ đầu có phạm vi kiểm chứng khác nhau. Điểm Public cũng đã ảnh hưởng đến lựa chọn một số ngưỡng trung gian.
