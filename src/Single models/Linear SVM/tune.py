import os
import json
import optuna
import pandas as pd
from pathlib import Path
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, classification_report
import subprocess

optuna.logging.set_verbosity(optuna.logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "dataset"
RES_DIR = PROJECT_ROOT / "results" / "Single models" / "Linear SVM" / "tuning"
RES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "Linear SVM"
N_TRIALS = 40

def main():
    print("=" * 60)
    print(f"🚀 BẮT ĐẦU TUNING: {MODEL_NAME} ({N_TRIALS} TRIALS)")
    print("=" * 60)

    # 1. Load data
    train_df = pd.read_csv(DATA_DIR / "ds102_train.csv")
    dev_df = pd.read_csv(DATA_DIR / "ds102_dev.csv")
    test_df = pd.read_csv(DATA_DIR / "ds102_test.csv")

    X_train = train_df['comment'].fillna("").astype(str).tolist()
    y_train = train_df['spam_label'].values
    X_dev = dev_df['comment'].fillna("").astype(str).tolist()
    y_dev = dev_df['spam_label'].values
    X_test = test_df['comment'].fillna("").astype(str).tolist()
    test_ids = test_df['id'].values if 'id' in test_df.columns else test_df['ID'].values

    # 2. Định nghĩa hàm tối ưu
    def objective(trial):
        C = trial.suggest_float("C", 0.05, 10.0, log=True)
        loss = trial.suggest_categorical("loss", ["squared_hinge", "hinge"])
        class_weight = trial.suggest_categorical("class_weight", [None, "balanced"])
        word_ngram_max = trial.suggest_categorical("word_ngram_max", [2, 3])
        char_ngram_max = trial.suggest_categorical("char_ngram_max", [4, 5, 6])
        sublinear_tf = trial.suggest_categorical("sublinear_tf", [True, False])

        # Dual condition for LinearSVC: hinge only supports dual=True
        dual = "auto" if loss == "squared_hinge" else True

        union = FeatureUnion([
            ('word_tfidf', TfidfVectorizer(
                analyzer='word',
                ngram_range=(1, word_ngram_max),
                min_df=2,
                sublinear_tf=sublinear_tf
            )),
            ('char_tfidf', TfidfVectorizer(
                analyzer='char',
                ngram_range=(2, char_ngram_max),
                min_df=3,
                sublinear_tf=sublinear_tf
            ))
        ])

        X_tr = union.fit_transform(X_train)
        X_de = union.transform(X_dev)

        clf = LinearSVC(
            C=C,
            loss=loss,
            class_weight=class_weight,
            dual=dual,
            random_state=42,
            max_iter=3000
        )
        clf.fit(X_tr, y_train)
        preds = clf.predict(X_de)
        return f1_score(y_dev, preds, average='macro')

    def logging_callback(study, trial):
        trial_num = trial.number + 1
        val = trial.value if trial.value is not None else 0.0
        best_val = study.best_value
        is_best = "🔥 [BEST MỚI]" if val == best_val else ""
        print(f"   👉 [Trial {trial_num:02d}/{N_TRIALS:02d}] Hoàn thành | Dev F1-macro: {val*100:.2f}% | Best F1: {best_val*100:.2f}% {is_best}")

    # 3. Chạy Optuna
    study = optuna.create_study(direction="maximize")
    print(f"🔄 Đang tối ưu hóa siêu tham số ({N_TRIALS} trials)...")
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[logging_callback])

    best_trial = study.best_trial
    best_params = best_trial.params
    print("\n🏆 KẾT QUẢ TỐI ƯU NHẤT (BEST TRIAL):")
    print(f"   • Best Dev F1-macro: {best_trial.value * 100:.2f}% ({best_trial.value:.4f})")
    print(f"   • Best Parameters  : {best_params}")

    # 4. Huấn luyện lại mô hình tối ưu
    union = FeatureUnion([
        ('word_tfidf', TfidfVectorizer(
            analyzer='word',
            ngram_range=(1, best_params["word_ngram_max"]),
            min_df=2,
            sublinear_tf=best_params["sublinear_tf"]
        )),
        ('char_tfidf', TfidfVectorizer(
            analyzer='char',
            ngram_range=(2, best_params["char_ngram_max"]),
            min_df=3,
            sublinear_tf=best_params["sublinear_tf"]
        ))
    ])

    X_tr = union.fit_transform(X_train)
    X_de = union.transform(X_dev)
    X_te = union.transform(X_test)

    dual = "auto" if best_params["loss"] == "squared_hinge" else True
    best_clf = LinearSVC(
        C=best_params["C"],
        loss=best_params["loss"],
        class_weight=best_params["class_weight"],
        dual=dual,
        random_state=42,
        max_iter=5000
    )
    best_clf.fit(X_tr, y_train)

    dev_preds = best_clf.predict(X_de)
    test_preds = best_clf.predict(X_te)

    f1_m = f1_score(y_dev, dev_preds, average='macro')
    acc = accuracy_score(y_dev, dev_preds)
    prec_m = precision_score(y_dev, dev_preds, average='macro')
    rec_m = recall_score(y_dev, dev_preds, average='macro')

    print("\n📊 ĐÁNH GIÁ CHI TIẾT TRÊN TẬP DEV (SAU KHI TUNING):")
    print(f"   • F1-macro : {f1_m * 100:.2f}% ({f1_m:.4f})")
    print(f"   • Accuracy : {acc * 100:.2f}% ({acc:.4f})")
    print(f"   • Precision: {prec_m * 100:.2f}% ({prec_m:.4f})")
    print(f"   • Recall   : {rec_m * 100:.2f}% ({rec_m:.4f})")
    print("\nClassification Report:")
    print(classification_report(y_dev, dev_preds, digits=4))

    # 5. Lưu kết quả
    sub_df = pd.DataFrame({"ID": test_ids, "spam_label": test_preds})
    sub_filename = f"tuning_{MODEL_NAME.replace(' ', '_')}.csv"
    sub_df.to_csv(RES_DIR / sub_filename, index=False)
    print(f"   ✅ Đã lưu file nộp bài: {RES_DIR / sub_filename}")

    metrics_data = {
        "model_name": MODEL_NAME,
        "stage": "tuning",
        "n_trials": N_TRIALS,
        "f1_macro": round(float(f1_m), 4),
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(prec_m), 4),
        "recall_macro": round(float(rec_m), 4),
        "kaggle_public_lb": None,
        "status": "✅ Completed",
        "best_params": best_params
    }
    with open(RES_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=4, ensure_ascii=False)
    with open(RES_DIR / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4, ensure_ascii=False)
    print(f"   ✅ Đã lưu metrics & best_params vào: {RES_DIR}")

    # 6. Cập nhật bảng tổng hợp
    update_script = PROJECT_ROOT / "src" / "tools" / "update_summary.py"
    if update_script.exists():
        subprocess.run(["python", str(update_script)], check=False)
        print("   ✅ Đã tự động cập nhật bảng tổng hợp kết quả (results_summary.md)!")

if __name__ == "__main__":
    main()
