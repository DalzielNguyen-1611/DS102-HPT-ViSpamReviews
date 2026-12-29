<!-- Header / Banner UIT -->
<p align="center">
  <a href="https://www.uit.edu.vn/" title="Trường Đại học Công nghệ Thông tin - ĐHQG TP.HCM">
    <img src="docs/images/uit.png" alt="Trường Đại học Công nghệ Thông tin | University of Information Technology" width="540">
  </a>
</p>

<h1 align="center">HỌC MÁY THỐNG KÊ<br>STATISTICAL MACHINE LEARNING</h1>

<h2 align="center">🛒 Phân loại review spam tiếng Việt bằng Stacking và Anchor Blending</h2>
<h3 align="center"><i>Vietnamese E-commerce Review Classification with Stacking and Confidence-Gated Anchor Blending</i></h3>

<p align="center">
  <i>Đồ án cuối kỳ của nhóm HPT trên bộ dữ liệu ViSpamReviews trong cuộc thi DS102.</i>
</p>

<p align="center">
  <a href="https://github.com/DalzielNguyen-1611/DS102-HPT-ViSpamReviews"><img src="https://img.shields.io/badge/Course-DS102-0077b6?style=for-the-badge&amp;logo=googlescholar&amp;logoColor=white" alt="DS102"></a>
  <img src="https://img.shields.io/badge/Semester-HK1%20(2026--2027)-0096c7?style=for-the-badge&amp;logo=clockify&amp;logoColor=white" alt="Học kỳ 1 năm học 2026–2027">
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white" alt="Python 3.11"></a>
  <a href="#results"><img src="https://img.shields.io/badge/Public%20Macro--F1-0.80773-087F72?style=for-the-badge" alt="Public Macro-F1 0.80773"></a>
</p>

<p align="center">
  <a href="#team">Nhóm HPT</a> ·
  <a href="#structure">Cấu trúc repo</a> ·
  <a href="#pipeline">Phương pháp</a> ·
  <a href="#results">Kết quả</a> ·
  <a href="#setup">Cài đặt</a> ·
  <a href="docs/pipeline.md">Hướng dẫn chạy</a>
</p>

---

## 📌 1. THÔNG TIN HỌC PHẦN & ĐỒ ÁN

| Thuộc tính | Chi tiết |
| :--- | :--- |
| **Tên môn học** | Học máy thống kê — Statistical Machine Learning |
| **Mã môn học** | DS102 |
| **Lớp học phần** | DS102.R11.CNVN |
| **Học kỳ / Năm học** | Học kỳ 1 — Năm học 2026–2027 |
| **Khoa / Trường** | Khoa Khoa học và Kỹ thuật Thông tin — Trường Đại học Công nghệ Thông tin, ĐHQG-HCM |
| **Đề tài** | Phân loại review spam tiếng Việt bằng Stacking và Anchor Blending |
| **Bộ dữ liệu** | ViSpamReviews, phiên bản cuộc thi DS102 có bổ sung thông tin sản phẩm |
| **Công nghệ** | Python, scikit-learn, PyTorch, Hugging Face Transformers, PEFT, CatBoost, LightGBM và Optuna |

---

## 👨‍🏫 2. GIẢNG VIÊN HƯỚNG DẪN

**TS. Lưu Thanh Sơn** — Trường Đại học Công nghệ Thông tin, ĐHQG-HCM

---

<a id="team"></a>
## 👨‍🎓 3. THÀNH VIÊN NHÓM HPT

| STT | Họ và tên | MSSV | GitHub | Email |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **Nguyễn Đoàn Đức Hiếu** | 24520500 | [@DalzielNguyen-1611](https://github.com/DalzielNguyen-1611) | [24520500@gm.uit.edu.vn](mailto:24520500@gm.uit.edu.vn) |
| 2 | **Nguyễn Văn Phát** | 24521314 | — | [24521314@gm.uit.edu.vn](mailto:24521314@gm.uit.edu.vn) |

---

<a id="structure"></a>
## 📂 4. CẤU TRÚC KHO LƯU TRỮ

```text
DS102-HPT-ViSpamReviews/
├── src/
│   ├── Single models/            # Huấn luyện và tinh chỉnh các mô hình đơn
│   ├── Ensemble/                 # Tổ hợp mô hình, chia fold theo sản phẩm và tạo anchor
│   └── Feature fusion/           # PhoBERT, SVM, QLoRA, ViSoBERT và tầng stacking
├── res/
│   ├── Single models/            # Siêu tham số của từng mô hình
│   ├── Ensemble/                 # Cấu hình Master và trọng số tổ hợp sáu mô hình
│   └── update_summary.py         # Tổng hợp kết quả các lần chạy
├── tools/
│   └── submission.py             # Kiểm tra đầu vào và tạo CSV từ xác suất đã lưu
├── docs/
│   ├── images/                   # Banner UIT và sơ đồ phương pháp
│   └── pipeline.md               # Hướng dẫn chạy từng nhánh
├── requirements.txt              # Thư viện huấn luyện
├── requirements-replay.txt       # Thư viện ghép lại bản nộp từ cache
└── README.md
```

---

<a id="pipeline"></a>
## 🧠 5. BÀI TOÁN & PHƯƠNG PHÁP

### 5.1. Dữ liệu và nhãn

Một bình luận khen thương hiệu có thể không nói gì về sản phẩm người mua đã nhận. Đồ án cần phân biệt trường hợp này với đánh giá thực sự về sản phẩm, đồng thời nhận diện đánh giá giả và nội dung không phải đánh giá.

Cuộc thi cung cấp **14.306 mẫu Train**, **1.590 mẫu Dev** và **3.974 mẫu Test**. Bảng dưới đây chỉ thống kê 15.896 mẫu có nhãn trong Train và Dev.

| Nhãn | Lớp | Ý nghĩa | Số mẫu | Tỷ lệ |
| :---: | :--- | :--- | ---: | ---: |
| `0` | Genuine | Đánh giá thật về sản phẩm | 11.695 | 73,57% |
| `1` | Fake | Đánh giá giả | 228 | 1,43% |
| `2` | Brand-only | Chỉ nhận xét thương hiệu | 1.223 | 7,69% |
| `3` | Non-review | Nội dung không phải đánh giá | 2.750 | 17,30% |

Cuộc thi dùng **Macro-F1**, trung bình cộng F1 của bốn lớp. Vì vậy, lớp Fake có cùng trọng số với lớp Genuine dù chỉ chiếm 1,43% dữ liệu có nhãn.

### 5.2. Ba nhánh tạo dự đoán

[![Sơ đồ ba nhánh từ dữ liệu đầu vào đến bản nộp đạt Public Macro-F1 0.80773](docs/images/pipeline.png)](docs/images/pipeline.png)

| Nhánh | Cách thực hiện | Đầu ra |
| :---: | :--- | :--- |
| [**A**](docs/pipeline.md#a) | Trộn xác suất của [sáu mô hình](src/Ensemble/train_mega_blend.py). Dùng tổ hợp này và Master để cập nhật nhãn nền do đồng đội cung cấp. | Xác suất `U` và nhãn trung gian cho bước tạo anchor |
| [**B**](docs/pipeline.md#b) | Huấn luyện PhoBERT theo hai cách chia fold, [phân tầng theo lớp](src/Feature%20fusion/E15_PhoBERT_Fusion/) và [nhóm theo sản phẩm](src/Ensemble/E16_E17_Pipeline/run_e17_groupcv.py). | Xác suất trung bình `P`. Riêng bản phân tầng theo lớp được dùng để [hoàn thiện anchor](src/Ensemble/step2_e15_test_anchor_override.py). |
| [**C**](docs/pipeline.md#c) | [Stacking](src/Feature%20fusion/step4_final_stack_and_blend.py) dựa trên dự đoán ngoài fold (OOF) của Linear SVM, Qwen3-4B, Gemma-3-4B-IT và ViSoBERT. | Xác suất `S` và bốn hệ số điều chỉnh lớp `m` |

**Qwen3 và Gemma phân loại như thế nào?** Cả hai dùng `AutoModelForSequenceClassification` với `num_labels=4`. Đầu phân loại tuyến tính ánh xạ trạng thái ẩn 2.560 chiều thành bốn logits tại mỗi vị trí. Mô hình chọn logits của token cuối không phải padding, sau đó mã suy luận áp dụng softmax để lấy bốn xác suất.

### 5.3. Từ xác suất đến nhãn cuối

Anchor là nhãn tham chiếu do nhóm dự đoán cho từng ID. Nhóm chỉ dùng anchor khi xác suất lớn nhất của hỗn hợp **nhỏ hơn 0,55**. Việc kiểm tra ngưỡng diễn ra trước khi nhân hệ số lớp.

```python
import numpy as np

def predict_label(S, P, U, m, anchor):
    blend = 0.72 * S + 0.14 * P + 0.14 * U
    if blend.max() < 0.55:
        blend = 0.75 * blend + 0.25 * np.eye(4)[anchor]
    return int(np.argmax(blend * m))
```

Đoạn mã minh họa cho một đánh giá với `S`, `P`, `U` và `m` là các mảng NumPy gồm bốn phần tử. Xem [mã xuất bản nộp](src/Feature%20fusion/step4_final_stack_and_blend.py) để biết cách xử lý toàn bộ tập Test.

---

<a id="results"></a>
## 📊 6. KẾT QUẢ TRÊN BẢNG XẾP HẠNG CÔNG KHAI

| Bản nộp | Public Macro-F1 | Mức tăng so với dòng trước |
| :--- | ---: | ---: |
| Qwen3-4B — mô hình đơn tốt nhất | 0.79489 | — |
| Stacking bốn mô hình | 0.79874 | +0.00385 |
| Trộn xác suất ba nhánh | 0.80293 | +0.00419 |
| **Trộn xác suất kết hợp anchor** | **0.80773** | **+0.00480** |

Trong **159** đánh giá có độ tin cậy dưới ngưỡng, anchor trùng với dự đoán ban đầu ở 101 mẫu. Trong 58 mẫu còn lại, **56 mẫu đổi nhãn** sau khi trộn. Hệ thống cuộc thi chỉ trả điểm tổng hợp trên phần Test công khai, nên nhóm chưa thể xác định từng lần đổi nhãn đúng hay sai.

---

<a id="setup"></a>
## 🛠️ 7. CÀI ĐẶT & TÁI LẬP KẾT QUẢ

### 7.1. Tải mã nguồn và kiểm tra đầu vào

```bash
git clone https://github.com/DalzielNguyen-1611/DS102-HPT-ViSpamReviews.git
cd DS102-HPT-ViSpamReviews
python tools/submission.py replay --check
```

Lệnh `--check` chỉ kiểm tra đường dẫn. Sau khi mới clone, bạn sẽ thấy danh sách tệp cần bổ sung vì nhóm giữ riêng dữ liệu cuộc thi, checkpoint, xác suất và CSV dự đoán. Xem [danh sách đầu vào và vị trí đặt tệp](docs/pipeline.md#replay).

### 7.2. Tạo bản nộp từ xác suất đã lưu

Khi đã có đủ đầu vào, chạy các lệnh sau từ thư mục gốc trong môi trường Python 3.11.

```bash
python -m pip install -r requirements-replay.txt
python tools/submission.py replay
```

[Tiện ích tạo bản nộp](tools/submission.py) xuất `outputs/sub_final_3_blend_anchor_tiebreak.csv` với hai cột `ID,spam_label`. Nếu tệp đã tồn tại, dùng `--out` để chọn đường dẫn khác. Tiện ích dừng nếu thiếu một nhánh của cấu hình cuối.

### 7.3. Huấn luyện từ đầu

Cài PyTorch phù hợp với GPU và các thư viện trong [requirements.txt](requirements.txt). Hai mô hình QLoRA cần CUDA, BF16 và quyền tải checkpoint tương ứng. Làm theo [hướng dẫn huấn luyện từng nhánh](docs/pipeline.md) rồi [xuất ba bản nộp từ tầng stacking](docs/pipeline.md#export).

> **Giới hạn tái lập.** Nhóm nhận nhãn nền dưới dạng CSV từ đồng đội và chưa xác minh được trọng số của tổ hợp năm mô hình này. Khi dựng lại bước Master bằng cache hiện có, 19 trong 3.974 nhãn khác với CSV trung gian đã nộp. Nhóm dùng CSV lịch sử cho các bước tiếp theo. Điểm Public đã ảnh hưởng đến việc chọn một số ngưỡng trung gian, nên cần kiểm chứng mức tăng trên dữ liệu độc lập.
