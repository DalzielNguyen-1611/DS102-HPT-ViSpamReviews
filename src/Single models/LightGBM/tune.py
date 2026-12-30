import os
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import lightgbm as lgb
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Paths
BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "dataset"
RES_DIR = BASE_DIR / "results" / "Single models" / "LightGBM" / "tuning"
RES_DIR.mkdir(parents=True, exist_ok=True)
MODEL_NAME = "LightGBM"

def load_data():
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30, help="Số trials tối ưu hóa Optuna")
    args = parser.parse_args()

    print("=" * 70)
    print(f"🚀 BẮT ĐẦU TUNING: {MODEL_NAME} ({args.trials} TRIALS OPTUNA)")
    print("=" * 70)

    X_train, y_train, X_dev, y_dev, X_test, test_ids = load_data()

    # Trích xuất đặc trưng
    print("⚙️ Trích xuất đặc trưng TF-IDF + SVD + Meta Features...")
    tfidf = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)
    Xtr_tfidf = tfidf.fit_transform(X_train)
    Xde_tfidf = tfidf.transform(X_dev)
    Xte_tfidf = tfidf.transform(X_test)

    svd = TruncatedSVD(n_components=128, random_state=42)
    Xtr_svd = svd.fit_transform(Xtr_tfidf)
    Xde_svd = svd.transform(Xde_tfidf)
    Xte_svd = svd.transform(Xte_tfidf)

    meta_tr = extract_meta_features(X_train)
    meta_de = extract_meta_features(X_dev)
    meta_te = extract_meta_features(X_test)

    X_train_feat = np.hstack([Xtr_svd, meta_tr])
    X_dev_feat = np.hstack([Xde_svd, meta_de])
    X_test_feat = np.hstack([Xte_svd, meta_te])

    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500, step=50),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 15, 127),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1
        }

        clf = lgb.LGBMClassifier(**params)
        clf.fit(X_train_feat, y_train)
        preds = clf.predict(X_dev_feat)
        return f1_score(y_dev, preds, average='macro')

    storage_path = f"sqlite:///{RES_DIR / 'optuna_study.db'}"
    study = optuna.create_study(
        study_name="LightGBM_tuning",
        direction="maximize",
        storage=storage_path,
        load_if_exists=True
    )

    study.optimize(objective, n_trials=args.trials, show_progress_bar=True)

    print(f"\n🏆 KẾT QUẢ TUNING TỐT NHẤT:")
    print(f"   • Best Dev Macro F1: {study.best_value*100:.2f}% ({study.best_value:.4f})")
    print(f"   • Best Params: {json.dumps(study.best_params, indent=2)}")

    # Lưu best_params.json
    best_params_path = RES_DIR / "best_params.json"
    with open(best_params_path, "w", encoding="utf-8") as f:
        json.dump(study.best_params, f, indent=4)
    print(f"   ✅ Đã lưu tham số tối ưu vào: {best_params_path}")

    # Huấn luyện lại với best params và sinh dự đoán
    print("\n🧠 Huấn luyện lại mô hình với Best Parameters...")
    best_clf = lgb.LGBMClassifier(**study.best_params, random_state=42, n_jobs=-1, verbose=-1)
    best_clf.fit(X_train_feat, y_train)

    y_dev_pred = best_clf.predict(X_dev_feat)
    f1_macro = f1_score(y_dev, y_dev_pred, average='macro')
    acc = accuracy_score(y_dev, y_dev_pred)
    prec_macro = precision_score(y_dev, y_dev_pred, average='macro')
    rec_macro = recall_score(y_dev, y_dev_pred, average='macro')

    print(f"   • Final Tuned Dev F1: {f1_macro*100:.2f}% | Acc: {acc*100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_dev, y_dev_pred, digits=4))

    # Sinh file nộp bài
    y_test_pred = best_clf.predict(X_test_feat)
    sub_df = pd.DataFrame({
        'ID': test_ids,
        'spam_label': y_test_pred
    })
    sub_path = RES_DIR / f"tuning_{MODEL_NAME}.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"   ✅ Đã lưu file nộp bài: {sub_path}")

    # Lưu xác suất phục vụ Ensemble Blending
    dev_probs = best_clf.predict_proba(X_dev_feat)
    test_probs = best_clf.predict_proba(X_test_feat)
    prob_path = RES_DIR / f"probs_{MODEL_NAME}.npz"
    np.savez_compressed(prob_path, dev_probs=dev_probs, test_probs=test_probs)
    print(f"   ✅ Đã lưu xác suất dự đoán: {prob_path}")

    # Lưu metrics.json
    metrics_data = {
        "model_name": MODEL_NAME,
        "stage": "tuning",
        "best_params": study.best_params,
        "f1_macro": round(float(f1_macro), 4),
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(prec_macro), 4),
        "recall_macro": round(float(rec_macro), 4),
        "kaggle_public_lb": None,
        "status": "✅ Completed"
    }
    with open(RES_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=4, ensure_ascii=False)
    print(f"   ✅ Đã lưu metrics.json: {RES_DIR / 'metrics.json'}")
    print(f"🎉 Hoàn thành tuning cho {MODEL_NAME}!")

if __name__ == "__main__":
    main()
