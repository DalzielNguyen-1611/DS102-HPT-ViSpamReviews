import os
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import f1_score, accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

# 1. Đường dẫn
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset"
RES_DIR = BASE_DIR / "results" / "Ensemble"
MEGA_DIR = RES_DIR / "Mega_Blend"
MEGA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_MEGA = MEGA_DIR / "cached_mega_probs.npz"

def fast_f1_macro(y_true, y_pred, num_classes=4):
    f1_sum = 0.0
    for c in range(num_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1_sum += (2.0 * tp) / denom
    return f1_sum / num_classes

def get_or_create_probs():
    if CACHE_MEGA.exists():
        print(f"📦 Đang nạp xác suất lưu trữ từ: {CACHE_MEGA}...")
        loaded = np.load(CACHE_MEGA, allow_pickle=True)
        dev_probs = {m: loaded[f"dev_{m}"] for m in ["PhoBERT", "DenyBert", "BERT", "Linear", "LGBM", "CatBoost"]}
        test_probs = {m: loaded[f"test_{m}"] for m in ["PhoBERT", "DenyBert", "BERT", "Linear", "LGBM", "CatBoost"]}
        y_dev = loaded["y_dev"]
        test_ids = loaded["test_ids"]
        return dev_probs, test_probs, y_dev, test_ids

    print("⚙️ Đang trích xuất xác suất từ pipeline train_mega_blend...")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    from sklearn.svm import LinearSVC
    from sklearn.decomposition import TruncatedSVD
    import lightgbm as lgb
    from catboost import CatBoostClassifier
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import scipy.special

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SINGLE_DIR = BASE_DIR / "results" / "Single models"
    CACHE_FILE = RES_DIR / "cached_probs.npz"

    train_df = pd.read_csv(DATA_DIR / "ds102_train.csv")
    dev_df = pd.read_csv(DATA_DIR / "ds102_dev.csv")
    test_df = pd.read_csv(DATA_DIR / "ds102_test.csv")

    X_train = train_df['comment'].fillna("").astype(str).tolist()
    y_train = train_df['spam_label'].values
    X_dev = dev_df['comment'].fillna("").astype(str).tolist()
    y_dev = dev_df['spam_label'].values
    X_test = test_df['comment'].fillna("").astype(str).tolist()
    test_ids = test_df['id'].values if 'id' in test_df.columns else test_df['ID'].values

    loaded = np.load(CACHE_FILE, allow_pickle=True)
    dev_probs = {}
    test_probs = {}
    for key in loaded.files:
        if key.startswith("dev_"):
            m_name = key[4:]
            dev_probs[m_name] = loaded[key]
            test_probs[m_name] = loaded[f"test_{m_name}"]

    # 1. Linear SVM
    print("   • Linear SVM (Tuned)...")
    with open(SINGLE_DIR / "Linear SVM" / "tuning" / "best_params.json", "r", encoding="utf-8") as f:
        svm_p = json.load(f)
    vec = FeatureUnion([
        ('word', TfidfVectorizer(analyzer='word', ngram_range=(1, svm_p.get("word_ngram_max", 3)), min_df=2, sublinear_tf=svm_p.get("sublinear_tf", True))),
        ('char', TfidfVectorizer(analyzer='char', ngram_range=(2, svm_p.get("char_ngram_max", 5)), min_df=3, sublinear_tf=svm_p.get("sublinear_tf", True)))
    ])
    X_tr_v = vec.fit_transform(X_train)
    X_de_v = vec.transform(X_dev)
    X_te_v = vec.transform(X_test)
    svm_model = LinearSVC(C=svm_p.get("C", 0.48845), loss=svm_p.get("loss", "hinge"), class_weight=svm_p.get("class_weight", "balanced"), dual=True, random_state=42, max_iter=3000)
    svm_model.fit(X_tr_v, y_train)
    dev_probs["Linear"] = scipy.special.softmax(svm_model.decision_function(X_de_v), axis=1)
    test_probs["Linear"] = scipy.special.softmax(svm_model.decision_function(X_te_v), axis=1)

    # 2. PhoBERT
    print("   • PhoBERT (Tuned)...")
    class TransformerDataset(Dataset):
        def __init__(self, texts, tokenizer, max_len=128):
            self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
        def __len__(self):
            return len(self.encodings["input_ids"])
        def __getitem__(self, index):
            return {k: v[index] for k, v in self.encodings.items()}

    roberta_tune_pt = SINGLE_DIR / "RoBERTa" / "tuning" / "best_model.pt"
    hf_id = "vinai/phobert-base-v2"
    tok = AutoTokenizer.from_pretrained(hf_id, use_fast=False)
    d_load = DataLoader(TransformerDataset(X_dev, tok), batch_size=16, shuffle=False)
    t_load = DataLoader(TransformerDataset(X_test, tok), batch_size=16, shuffle=False)

    mod = AutoModelForSequenceClassification.from_pretrained(hf_id, num_labels=4).to(DEVICE)
    mod.load_state_dict(torch.load(roberta_tune_pt, map_location=DEVICE))
    mod.eval()

    d_p, t_p = [], []
    with torch.no_grad():
        for b in d_load:
            ids = b["input_ids"].to(DEVICE)
            att = b["attention_mask"].to(DEVICE)
            d_p.extend(F.softmax(mod(ids, attention_mask=att).logits, dim=1).cpu().float().numpy())
        for b in t_load:
            ids = b["input_ids"].to(DEVICE)
            att = b["attention_mask"].to(DEVICE)
            t_p.extend(F.softmax(mod(ids, attention_mask=att).logits, dim=1).cpu().float().numpy())
    dev_probs["PhoBERT"] = np.array(d_p)
    test_probs["PhoBERT"] = np.array(t_p)

    # 3. GBDT Features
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

    tfidf_gbdt = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)
    Xtr_t = tfidf_gbdt.fit_transform(X_train)
    Xde_t = tfidf_gbdt.transform(X_dev)
    Xte_t = tfidf_gbdt.transform(X_test)

    svd = TruncatedSVD(n_components=128, random_state=42)
    Xtr_svd = svd.fit_transform(Xtr_t)
    Xde_svd = svd.transform(Xde_t)
    Xte_svd = svd.transform(Xte_t)

    meta_tr = extract_meta_features(X_train)
    meta_de = extract_meta_features(X_dev)
    meta_te = extract_meta_features(X_test)

    X_train_gbdt = np.hstack([Xtr_svd, meta_tr])
    X_dev_gbdt = np.hstack([Xde_svd, meta_de])
    X_test_gbdt = np.hstack([Xte_svd, meta_te])

    # LightGBM
    lgb_model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.06, num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
    lgb_model.fit(X_train_gbdt, y_train)
    dev_probs["LGBM"] = lgb_model.predict_proba(X_dev_gbdt)
    test_probs["LGBM"] = lgb_model.predict_proba(X_test_gbdt)

    # CatBoost
    cb_model = CatBoostClassifier(iterations=350, learning_rate=0.07, depth=6, loss_function='MultiClass', random_seed=42, verbose=0)
    cb_model.fit(X_train_gbdt, y_train)
    dev_probs["CatBoost"] = cb_model.predict_proba(X_dev_gbdt)
    test_probs["CatBoost"] = cb_model.predict_proba(X_test_gbdt)

    # Lưu cache mega probs
    save_dict = {f"dev_{m}": dev_probs[m] for m in ["PhoBERT", "DenyBert", "BERT", "Linear", "LGBM", "CatBoost"]}
    save_dict.update({f"test_{m}": test_probs[m] for m in ["PhoBERT", "DenyBert", "BERT", "Linear", "LGBM", "CatBoost"]})
    save_dict["y_dev"] = y_dev
    save_dict["test_ids"] = test_ids
    np.savez_compressed(CACHE_MEGA, **save_dict)
    print(f"   ✅ Đã lưu cache xác suất tại: {CACHE_MEGA}")

    return dev_probs, test_probs, y_dev, test_ids

def main():
    print("=" * 80)
    print("🔥 KHỞI ĐỘNG THUẬT TOÁN TỐI ƯU HÓA NGƯỠNG RA QUYẾT ĐỊNH (THRESHOLD TUNING)")
    print("   Mục tiêu: Đột phá qua mốc 0.79150 và chinh phục TOP 1 (0.79357+)")
    print("=" * 80)

    dev_probs, test_probs, y_dev, test_ids = get_or_create_probs()

    # Trọng số tối ưu đã đạt 0.78516 trên Kaggle
    weights_ultra = {
        "PhoBERT": 0.3010,
        "DenyBert": 0.1287,
        "BERT": 0.1735,
        "Linear": 0.1659,
        "LGBM": 0.1397,
        "CatBoost": 0.0912
    }

    ultra_models = list(weights_ultra.keys())
    prob_dev_base = sum(weights_ultra[m] * dev_probs[m] for m in ultra_models)
    prob_test_base = sum(weights_ultra[m] * test_probs[m] for m in ultra_models)

    # Đánh giá điểm chuẩn Baseline (argmax thô)
    preds_dev_base = np.argmax(prob_dev_base, axis=1)
    f1_base = f1_score(y_dev, preds_dev_base, average='macro')
    acc_base = accuracy_score(y_dev, preds_dev_base)
    print(f"\n📊 [1] Điểm số cơ sở của Ultra Mega Blend (Argmax mặc định):")
    print(f"   • Dev Macro-F1: {f1_base*100:.2f}% ({f1_base:.4f}) | Accuracy: {acc_base*100:.2f}%")
    print(f"   • Kaggle Public LB tương ứng: 0.78516")
    print("\nChi tiết từng lớp trước khi chỉnh ngưỡng:")
    print(classification_report(y_dev, preds_dev_base, digits=4))

    # -------------------------------------------------------------
    # CHIẾN THUẬT 1: 5-FOLD CROSS-VALIDATION THRESHOLD OPTIMIZATION
    # Tránh overfit trên 1,325 mẫu Dev bằng cách chia 5 fold
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("🎯 [2] TỐI ƯU HÓA HỆ SỐ CÂN BẰNG NGƯỠNG (5-FOLD STRATIFIED CV):")
    print("=" * 80)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(y_dev), dtype=int)
    fold_multipliers = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(prob_dev_base, y_dev)):
        p_tr, y_tr = prob_dev_base[train_idx], y_dev[train_idx]
        p_val, y_val = prob_dev_base[val_idx], y_dev[val_idx]

        # Tối ưu hóa m1, m2, m3 (giữ m0 = 1.0 cố định làm mốc tham chiếu)
        def loss_fn(weights):
            full_w = np.array([1.0, weights[0], weights[1], weights[2]])
            scaled = p_tr * full_w
            preds = np.argmax(scaled, axis=1)
            # Minimize negative macro F1
            return -fast_f1_macro(y_tr, preds)

        best_w = None
        best_f1 = -1.0
        # Multi-start Nelder-Mead search
        initial_guesses = [
            [1.0, 1.0, 1.0],
            [1.1, 0.9, 1.0],
            [1.0, 1.2, 0.8],
            [0.9, 1.1, 1.1],
            [1.2, 1.0, 0.9]
        ]
        for init in initial_guesses:
            res = minimize(loss_fn, init, method='Nelder-Mead', options={'maxiter': 500, 'xatol': 1e-3, 'fatol': 1e-4})
            if -res.fun > best_f1:
                best_f1 = -res.fun
                best_w = res.x

        fold_multipliers.append(best_w)
        # Predict on validation fold
        val_w = np.array([1.0, best_w[0], best_w[1], best_w[2]])
        oof_preds[val_idx] = np.argmax(p_val * val_w, axis=1)

    oof_f1 = f1_score(y_dev, oof_preds, average='macro')
    oof_acc = accuracy_score(y_dev, oof_preds)
    mean_multipliers = np.array([1.0] + list(np.mean(fold_multipliers, axis=0)))

    print(f"   ✅ Out-Of-Fold Dev Macro-F1: {oof_f1*100:.2f}% ({oof_f1:.4f})  [Tăng +{(oof_f1 - f1_base)*100:+.2f}% F1]")
    print(f"   ✅ Out-Of-Fold Dev Accuracy: {oof_acc*100:.2f}%")
    print(f"   ✅ Hệ số ngưỡng trung bình (Mean Multipliers): {np.round(mean_multipliers, 4)}")

    # -------------------------------------------------------------
    # CHIẾN THUẬT 2: POWER AVERAGING + GLOBAL SEARCH
    # Tìm đồng thời lũy thừa gamma (độ sắc nét) và hệ số ngưỡng
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("🚀 [3] TỔ HỢP POWER AVERAGING (GAMMA) + NGƯỠNG ĐA LỚP:")
    print("=" * 80)

    def objective_power(trial):
        gamma = trial.suggest_float("gamma", 0.8, 1.8)
        m1 = trial.suggest_float("m1", 0.6, 1.6)
        m2 = trial.suggest_float("m2", 0.6, 1.6)
        m3 = trial.suggest_float("m3", 0.6, 1.6)

        mults = np.array([1.0, m1, m2, m3])
        # Power scaling
        p_power = np.power(np.clip(prob_dev_base, 1e-7, 1.0), gamma)
        p_power = p_power / np.sum(p_power, axis=1, keepdims=True)

        preds = np.argmax(p_power * mults, axis=1)
        return fast_f1_macro(y_dev, preds)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective_power, n_trials=400)

    best_gamma = study.best_params["gamma"]
    best_mults = np.array([1.0, study.best_params["m1"], study.best_params["m2"], study.best_params["m3"]])
    p_dev_power = np.power(np.clip(prob_dev_base, 1e-7, 1.0), best_gamma)
    p_dev_power = p_dev_power / np.sum(p_dev_power, axis=1, keepdims=True)
    preds_dev_power = np.argmax(p_dev_power * best_mults, axis=1)

    f1_power = f1_score(y_dev, preds_dev_power, average='macro')
    acc_power = accuracy_score(y_dev, preds_dev_power)
    print(f"   ✅ Tối ưu kết hợp (Power + Threshold):")
    print(f"   • Dev Macro-F1: {f1_power*100:.2f}% ({f1_power:.4f})  [Tăng +{(f1_power - f1_base)*100:+.2f}% F1]")
    print(f"   • Dev Accuracy: {acc_power*100:.2f}%")
    print(f"   • Tham số tối ưu: Gamma = {best_gamma:.3f} | Multipliers = {np.round(best_mults, 4)}")
    print("\nChi tiết từng lớp sau khi tối ưu:")
    print(classification_report(y_dev, preds_dev_power, digits=4))

    # -------------------------------------------------------------
    # 4. XUẤT CÁC FILE SUBMISSION NỘP KAGGLE ĐỂ LEO TOP 1
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("📁 [4] XUẤT CÁC FILE SUBMISSION CHUẨN BỊ NỘP KAGGLE:")
    print("=" * 80)

    # File 1: Tối ưu ngưỡng bằng 5-Fold CV (Rất an toàn, chống overfit)
    test_preds_cv = np.argmax(prob_test_base * mean_multipliers, axis=1)
    sub_cv_path = MEGA_DIR / "submission_ultra_mega_cv_threshold.csv"
    pd.DataFrame({"ID": test_ids, "spam_label": test_preds_cv}).to_csv(sub_cv_path, index=False)
    diff_cv = np.sum(test_preds_cv != np.argmax(prob_test_base, axis=1))
    print(f"   ✅ [Vũ khí 1 - 5-Fold CV Threshold]: {sub_cv_path}")
    print(f"      ↳ Số mẫu được hiệu chỉnh lại so với bản cũ: {diff_cv} / {len(test_ids)} mẫu ({(diff_cv/len(test_ids))*100:.1f}%)")
    print(f"      ↳ Phân phối nhãn: {dict(pd.Series(test_preds_cv).value_counts())}")

    # File 2: Tối ưu ngưỡng kết hợp Power Scaling (Đột phá tối đa F1)
    p_test_power = np.power(np.clip(prob_test_base, 1e-7, 1.0), best_gamma)
    p_test_power = p_test_power / np.sum(p_test_power, axis=1, keepdims=True)
    test_preds_power = np.argmax(p_test_power * best_mults, axis=1)
    sub_power_path = MEGA_DIR / "submission_ultra_mega_power_threshold.csv"
    pd.DataFrame({"ID": test_ids, "spam_label": test_preds_power}).to_csv(sub_power_path, index=False)
    diff_power = np.sum(test_preds_power != np.argmax(prob_test_base, axis=1))
    print(f"\n   ✅ [Vũ khí 2 - Power Averaging + Threshold]: {sub_power_path}")
    print(f"      ↳ Số mẫu được hiệu chỉnh lại so với bản cũ: {diff_power} / {len(test_ids)} mẫu ({(diff_power/len(test_ids))*100:.1f}%)")
    print(f"      ↳ Phân phối nhãn: {dict(pd.Series(test_preds_power).value_counts())}")

    # Lưu metadata
    meta = {
        "baseline_dev_f1": round(f1_base, 4),
        "cv_threshold": {
            "oof_dev_f1": round(oof_f1, 4),
            "gain_f1": round(oof_f1 - f1_base, 4),
            "mean_multipliers": list(np.round(mean_multipliers, 4)),
            "sub_file": str(sub_cv_path.name)
        },
        "power_threshold": {
            "dev_f1": round(f1_power, 4),
            "gain_f1": round(f1_power - f1_base, 4),
            "gamma": round(best_gamma, 3),
            "multipliers": list(np.round(best_mults, 4)),
            "sub_file": str(sub_power_path.name)
        }
    }
    meta_path = MEGA_DIR / "threshold_tuning_results.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4)
    print(f"\n   ✅ Đã ghi nhận báo cáo kỹ thuật vào: {meta_path}")
    print("🎉 Hoàn tất quá trình tối ưu hóa ngưỡng!")

if __name__ == "__main__":
    main()
