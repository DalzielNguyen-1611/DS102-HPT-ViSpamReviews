import os
import sys
import json
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score

# Paths
BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "dataset"
RES_DIR = BASE_DIR / "results" / "Single models" / "Complement Naive Bayes"
MODEL_NAME = "Complement Naive Bayes"

def load_data():
    print("📥 Đang tải dữ liệu...")
    df_train = pd.read_csv(DATA_DIR / "ds102_train.csv")
    df_dev = pd.read_csv(DATA_DIR / "ds102_dev.csv")
    df_test = pd.read_csv(DATA_DIR / "ds102_test.csv")

    # Fill missing values if any
    X_train = df_train['comment'].fillna("").astype(str)
    y_train = df_train['spam_label'].astype(int)

    X_dev = df_dev['comment'].fillna("").astype(str)
    y_dev = df_dev['spam_label'].astype(int)

    X_test = df_test['comment'].fillna("").astype(str)
    test_ids = df_test['id'].astype(str)

    return X_train, y_train, X_dev, y_dev, X_test, test_ids

def run_pretrain():
    print("\n🚀 [STAGE: PRE-TUNING / DRY-RUN] Bắt đầu thử nghiệm Complement Naive Bayes...")
    X_train, y_train, X_dev, y_dev, X_test, test_ids = load_data()

    # 1. Feature Extraction (TF-IDF)
    print("⚙️ Đang trích xuất đặc trưng TF-IDF (unigram + bigram)...")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_dev_vec = vectorizer.transform(X_dev)
    X_test_vec = vectorizer.transform(X_test)
    print(f"   Kích thước từ vựng TF-IDF: {X_train_vec.shape[1]} đặc trưng.")

    # 2. Train model với tham số phổ biến mặc định
    print("🧠 Đang huấn luyện Complement Naive Bayes (alpha=1.0, norm=False)...")
    print("   ⏳ [Bước 1/2] Thống kê ma trận tần suất theo từng lớp bù (Complement)...")
    model = ComplementNB(alpha=1.0, norm=False)
    model.fit(X_train_vec, y_train)
    print("   ✅ [Bước 2/2] Hoàn tất khớp trọng số mô hình.")

    # 3. Đánh giá trên tập Dev
    y_dev_pred = model.predict(X_dev_vec)
    f1_macro = f1_score(y_dev, y_dev_pred, average='macro')
    acc = accuracy_score(y_dev, y_dev_pred)
    prec_macro = precision_score(y_dev, y_dev_pred, average='macro')
    rec_macro = recall_score(y_dev, y_dev_pred, average='macro')

    print("\n📊 KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP DEV:")
    print(f"   • F1-macro : {f1_macro*100:.2f}% ({f1_macro:.4f})")
    print(f"   • Accuracy : {acc*100:.2f}% ({acc:.4f})")
    print(f"   • Precision: {prec_macro*100:.2f}% ({prec_macro:.4f})")
    print(f"   • Recall   : {rec_macro*100:.2f}% ({rec_macro:.4f})")
    print("\nChi tiết từng lớp (Classification Report):")
    print(classification_report(y_dev, y_dev_pred, digits=4))

    # 4. Dự đoán trên tập Test và xuất file submission
    print("📤 Đang sinh dự đoán trên tập kiểm thử (Test)...")
    y_test_pred = model.predict(X_test_vec)

    out_dir = RES_DIR / "pretuning"
    out_dir.mkdir(parents=True, exist_ok=True)

    sub_df = pd.DataFrame({
        'ID': test_ids,
        'spam_label': y_test_pred
    })
    sub_filename = f"pretuning_{MODEL_NAME.replace(' ', '_')}.csv"
    sub_path = out_dir / sub_filename
    sub_df.to_csv(sub_path, index=False)
    print(f"   ✅ Đã lưu file nộp bài: {sub_path} ({len(sub_df)+1} dòng)")

    # 5. Lưu metrics.json
    metrics_data = {
        "model_name": "Complement Naive Bayes",
        "stage": "pretuning",
        "f1_macro": round(float(f1_macro), 4),
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(prec_macro), 4),
        "recall_macro": round(float(rec_macro), 4),
        "kaggle_public_lb": None,
        "status": "✅ Completed"
    }
    metric_path = out_dir / "metrics.json"
    with open(metric_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=4, ensure_ascii=False)
    print(f"   ✅ Đã lưu chỉ số đánh giá: {metric_path}")
    print("🎉 Hoàn thành giai đoạn Pre-tuning của Complement Naive Bayes!\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="pretuning", choices=["pretuning", "tuning"])
    args = parser.parse_args()

    if args.stage == "pretuning":
        run_pretrain()
    else:
        print("Giai đoạn Tuning sẽ được cấu hình sau khi hoàn tất pre-tuning!")
