import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score

# Paths
BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "dataset"
RES_DIR = BASE_DIR / "results" / "Single models" / "CatBoost"
MODEL_NAME = "CatBoost"

def load_data():
    print("📥 Đang tải dữ liệu...")
    df_train = pd.read_csv(DATA_DIR / "ds102_train.csv")
    df_dev = pd.read_csv(DATA_DIR / "ds102_dev.csv")
    df_test = pd.read_csv(DATA_DIR / "ds102_test.csv")

    X_train = df_train['comment'].fillna("").astype(str)
    y_train = df_train['spam_label'].astype(int)

    X_dev = df_dev['comment'].fillna("").astype(str)
    y_dev = df_dev['spam_label'].astype(int)

    X_test = df_test['comment'].fillna("").astype(str)
    test_ids = df_test['id'].astype(str) if 'id' in df_test.columns else df_test['ID'].astype(str)

    return X_train, y_train, X_dev, y_dev, X_test, test_ids

def extract_meta_features(texts):
    features = []
    for t in texts:
        s = str(t)
        n_char = len(s)
        words = s.split()
        n_word = len(words)
        n_upper = sum(1 for c in s if c.isupper())
        n_digit = sum(1 for c in s if c.isdigit())
        n_excl = s.count('!')
        n_quest = s.count('?')
        avg_len = n_char / max(n_word, 1)
        features.append([n_char, n_word, n_upper, n_digit, n_excl, n_quest, avg_len])
    return np.array(features, dtype=np.float32)

def run_pretrain():
    print(f"\n🚀 [STAGE: PRE-TUNING] Bắt đầu huấn luyện baseline {MODEL_NAME}...")
    X_train, y_train, X_dev, y_dev, X_test, test_ids = load_data()

    # 1. Trích xuất đặc trưng TF-IDF + TruncatedSVD
    print("⚙️ Trích xuất đặc trưng TF-IDF (15000 features, n-gram 1-2)...")
    tfidf = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)
    Xtr_tfidf = tfidf.fit_transform(X_train)
    Xde_tfidf = tfidf.transform(X_dev)
    Xte_tfidf = tfidf.transform(X_test)

    print("⚙️ Giảm chiều SVD (n_components=128)...")
    svd = TruncatedSVD(n_components=128, random_state=42)
    Xtr_svd = svd.fit_transform(Xtr_tfidf)
    Xde_svd = svd.transform(Xde_tfidf)
    Xte_svd = svd.transform(Xte_tfidf)

    # 2. Bổ sung Meta-features
    print("⚙️ Trích xuất 7 đặc trưng cấu trúc văn bản (độ dài, in hoa, số, ký tự đặc biệt)...")
    meta_tr = extract_meta_features(X_train)
    meta_de = extract_meta_features(X_dev)
    meta_te = extract_meta_features(X_test)

    X_train_feat = np.hstack([Xtr_svd, meta_tr])
    X_dev_feat = np.hstack([Xde_svd, meta_de])
    X_test_feat = np.hstack([Xte_svd, meta_te])
    print(f"   Tổng số đặc trưng: {X_train_feat.shape[1]}")

    # 3. Huấn luyện CatBoost
    print("🧠 Đang huấn luyện CatBoost (iterations=350, learning_rate=0.05, depth=6)...")
    model = CatBoostClassifier(
        iterations=350,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3.0,
        random_seed=42,
        thread_count=-1,
        verbose=50
    )
    model.fit(X_train_feat, y_train, eval_set=(X_dev_feat, y_dev), early_stopping_rounds=30)

    # 4. Đánh giá trên tập Dev
    y_dev_pred = np.array(model.predict(X_dev_feat)).ravel()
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

    # 5. Dự đoán tập Test & Lưu submission
    out_dir = RES_DIR / "pretuning"
    out_dir.mkdir(parents=True, exist_ok=True)

    y_test_pred = np.array(model.predict(X_test_feat)).ravel()
    sub_df = pd.DataFrame({
        'ID': test_ids,
        'spam_label': y_test_pred
    })
    sub_filename = f"pretuning_{MODEL_NAME}.csv"
    sub_path = out_dir / sub_filename
    sub_df.to_csv(sub_path, index=False)
    print(f"   ✅ Đã lưu file nộp bài: {sub_path} ({len(sub_df)+1} dòng)")

    # Lưu xác suất phục vụ Ensemble Blending
    dev_probs = model.predict_proba(X_dev_feat)
    test_probs = model.predict_proba(X_test_feat)
    prob_path = out_dir / f"probs_{MODEL_NAME}.npz"
    np.savez_compressed(prob_path, dev_probs=dev_probs, test_probs=test_probs)
    print(f"   ✅ Đã lưu xác suất dự đoán: {prob_path}")

    # 6. Lưu metrics.json
    metrics_data = {
        "model_name": MODEL_NAME,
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
    print(f"🎉 Hoàn thành giai đoạn Pre-tuning của {MODEL_NAME}!\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="pretuning", choices=["pretuning", "tuning"])
    args = parser.parse_args()

    if args.stage == "pretuning":
        run_pretrain()
    else:
        print("Vui lòng chạy script tune.py để tối ưu hóa siêu tham số bằng Optuna!")
