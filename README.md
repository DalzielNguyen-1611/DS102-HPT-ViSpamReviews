<!-- Header / Banner UIT -->
<p align="center">
  <a href="https://www.uit.edu.vn/" title="Trường Đại học Công nghệ Thông tin - ĐHQG TP.HCM">
    <img src="docs/images/uit.png" alt="Trường Đại học Công nghệ Thông tin | University of Information Technology" width="540">
  </a>
</p>

<h1 align="center">HỌC MÁY THỐNG KÊ<br>STATISTICAL MACHINE LEARNING</h1>

<h2 align="center">🛒 Phân loại review spam tiếng Việt bằng Stacking và Anchor Blending</h2>

<p align="center"><i>Đồ án cuối kỳ môn Học máy thống kê (DS102) của nhóm HPT</i></p>

<p align="center">
  <a href="https://github.com/DalzielNguyen-1611/DS102-HPT-ViSpamReviews"><img src="https://img.shields.io/badge/Course-DS102-0077b6?style=for-the-badge&amp;logo=googlescholar&amp;logoColor=white" alt="DS102"></a>
  <img src="https://img.shields.io/badge/Semester-HK1%20(2026--2027)-0096c7?style=for-the-badge&amp;logo=clockify&amp;logoColor=white" alt="Học kỳ 1 năm học 2026–2027">
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white" alt="Python 3.11"></a>
  <a href="results/"><img src="https://img.shields.io/badge/Public%20Macro--F1-0.80773-087F72?style=for-the-badge" alt="Public Macro-F1 0.80773"></a>
</p>

<p align="center">
  <a href="docs/DS102_Article_HPT_3.pdf">Bài báo (PDF)</a> ·
  <a href="src/">Mã nguồn</a> ·
  <a href="results/verification/">Kiểm tra kết quả không cần huấn luyện lại</a> ·
  <a href="docs/pipeline.md">Hướng dẫn chạy</a> ·
  <a href="results/">Kết quả và nhật ký huấn luyện</a>
</p>

---

## 📌 Thông tin môn học

| Học phần | Thông tin |
| :--- | :--- |
| **Lớp** | DS102.R11.CNVN · Học kỳ 1, năm học 2026–2027 |
| **Giảng viên hướng dẫn** | TS. Lưu Thanh Sơn |
| **Khoa** | Khoa học và Kỹ thuật Thông tin |
| **Trường** | Đại học Công nghệ Thông tin, ĐHQG-HCM |

## 👨‍🎓 Nhóm HPT

| STT | Họ và tên | MSSV | GitHub | Email |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **Nguyễn Đoàn Đức Hiếu** | 24520500 | [@DalzielNguyen-1611](https://github.com/DalzielNguyen-1611) | [24520500@gm.uit.edu.vn](mailto:24520500@gm.uit.edu.vn) |
| 2 | **Nguyễn Văn Phát** | 24521314 | — | [24521314@gm.uit.edu.vn](mailto:24521314@gm.uit.edu.vn) |

## 🧠 Tổng quan đồ án

Với bộ dữ liệu **ViSpamReviews** do môn học cung cấp, nhóm phân loại bình luận tiếng Việt thành bốn lớp gồm đánh giá thật, đánh giá giả, bình luận chỉ về thương hiệu và nội dung không phải đánh giá.

Hệ thống kết hợp dự đoán của nhiều mô hình bằng **stacking**. Khi độ tin cậy thấp, nhóm bổ sung một nhãn tham chiếu bằng **anchor blending**. Bản nộp cuối đạt **Public Macro-F1 0.80773**, tăng 0.01284 so với Qwen3-4B, mô hình đơn tốt nhất của nhóm.

[Xem sơ đồ phương pháp](docs/images/pipeline.png) · [Điểm từng fold](results/stacking/oof_by_fold.csv) · [Nhật ký PhoBERT](results/phobert-e15/logs/) · [Optuna ViSoBERT](results/visobert/optuna_trials.csv)
