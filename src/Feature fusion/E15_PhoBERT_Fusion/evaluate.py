"""Aggregate OOF predictions, compute metrics, and generate Vietnamese report for E15."""

import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score, confusion_matrix

from config import CONFIGS, N_FOLDS, RES_DIR


def aggregate_all():
    oof_dir = RES_DIR / "oof"
    metrics_dir = RES_DIR / "metrics"
    reports_dir = RES_DIR / "reports"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    per_class_rows = []
    completed_runs = 0

    for code, cfg in CONFIGS.items():
        fold_files = [oof_dir / f"oof_{code}_fold{f}.npz" for f in range(1, N_FOLDS + 1)]
        if not all(p.exists() for p in fold_files):
            summary_rows.append({"Cau_hinh": cfg.name, "Trang_thai": "Chưa hoàn thành 5 fold", "Macro_F1": None, "Accuracy": None, "Weighted_F1": None})
            continue

        completed_runs += N_FOLDS
        all_idx, all_yt, all_yp, all_probs, all_folds = [], [], [], [], []
        for p in fold_files:
            d = np.load(p)
            all_idx.append(d["row_idx"])
            all_yt.append(d["y_true"])
            all_yp.append(d["y_pred"])
            all_probs.append(d["probs"])
            all_folds.append(d["fold"])

        idx = np.concatenate(all_idx)
        yt = np.concatenate(all_yt)
        yp = np.concatenate(all_yp)
        probs = np.concatenate(all_probs)
        folds = np.concatenate(all_folds)

        order = np.argsort(idx)
        oof_df = pd.DataFrame({
            "Row_idx": idx[order],
            "Fold": folds[order],
            "Nhan_thuc_te": yt[order],
            "Nhan_du_doan": yp[order],
            "Prob_0": probs[order, 0],
            "Prob_1": probs[order, 1],
            "Prob_2": probs[order, 2],
            "Prob_3": probs[order, 3],
        })
        oof_df.to_csv(oof_dir / f"oof_{code}_full.csv", index=False, encoding="utf-8-sig")

        macro_f1 = f1_score(yt, yp, average="macro", zero_division=0)
        weighted_f1 = f1_score(yt, yp, average="weighted", zero_division=0)
        acc = accuracy_score(yt, yp)
        summary_rows.append({
            "Cau_hinh": cfg.name,
            "Trang_thai": "Hoàn thành",
            "Macro_F1": round(float(macro_f1), 4),
            "Accuracy": round(float(acc), 4),
            "Weighted_F1": round(float(weighted_f1), 4),
        })

        p_cls, r_cls, f_cls, _ = precision_recall_fscore_support(yt, yp, labels=[0, 1, 2, 3], zero_division=0)
        for c in range(4):
            per_class_rows.append({
                "Cau_hinh": cfg.name,
                "Lop": c,
                "Precision": round(float(p_cls[c]), 4),
                "Recall": round(float(r_cls[c]), 4),
                "F1": round(float(f_cls[c]), 4),
            })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(metrics_dir / "e15_summary.csv", index=False, encoding="utf-8-sig")
    if per_class_rows:
        pd.DataFrame(per_class_rows).to_csv(metrics_dir / "e15_per_class.csv", index=False, encoding="utf-8-sig")

    report_lines = [
        "# Báo Cáo Kết Quả E15 — PhoBERT & Kết Hợp Đa Đặc Trưng",
        "",
        f"**Trạng thái thực thi:** {completed_runs}/20 lượt chạy hoàn thành.",
        "",
        "## 1. Mục Tiêu Thực Nghiệm",
        "Đánh giá hiệu năng độc lập của PhoBERT-base và các biến thể kết hợp Metadata/TF-IDF, đồng thời kiểm tra tính bổ trợ với baseline E11-D.",
        "",
        "## 2. Thiết Kế 5-Fold Cross-Validation & Kiểm Soát Data Leakage",
        "- Sử dụng `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` cố định trên `ds102_train.csv`.",
        "- Mọi tiền xử lý (`StandardScaler`, `TfidfVectorizer`, `TruncatedSVD`) và early stopping chỉ fit trên tập huấn luyện của từng fold.",
        "",
        "## 3. Kết Quả Tổng Thể",
        sum_df.to_markdown(index=False),
        "",
        "## 4. Ghi Chú",
        "Các mục phân tích chi tiết (theo lớp, phân tích lỗi, so sánh E11-D, complementarity) sẽ được cập nhật đầy đủ sau khi hoàn thành cả 20 lượt chạy.",
    ]
    (reports_dir / "E15_Bao_cao_ket_qua.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("Saved E15 summary & report.")
