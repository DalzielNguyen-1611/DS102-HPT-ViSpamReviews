import os
import json
import time
from pathlib import Path
import pandas as pd
import numpy as np
import scipy.special
import optuna
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import lightgbm as lgb
from catboost import CatBoostClassifier
from transformers import AutoTokenizer, AutoModelForSequenceClassification

optuna.logging.set_verbosity(optuna.logging.WARNING)

# 1. Đường dẫn
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset"
RES_DIR = BASE_DIR / "results" / "Ensemble"
CACHE_FILE = RES_DIR / "cached_probs.npz"
SINGLE_DIR = BASE_DIR / "results" / "Single models"
MEGA_DIR = RES_DIR / "Mega_Blend"
MEGA_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def fast_f1_macro(y_true, y_pred, num_classes=4):
    f1_sum = 0.0
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1_sum += (2.0 * tp) / denom
    return f1_sum / num_classes

class TransformerDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=128):
        self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
    def __len__(self):
        return len(self.encodings["input_ids"])
    def __getitem__(self, index):
        return {k: v[index] for k, v in self.encodings.items()}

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
        avg_len = (n_char / max(n_word, 1))
        features.append([n_char, n_word, n_upper, n_digit, n_excl, n_quest, avg_len])
    return np.array(features, dtype=np.float32)

def main():
    print("=" * 85)
    print("🏆 BẮT ĐẦU HUẤN LUYỆN VÀ TỐI ƯU HÓA: MEGA BLEND (PhoBERT + Linear + LGBM + CatBoost)")
    print("=" * 85)

    # 1. Load Data
    train_df = pd.read_csv(DATA_DIR / "ds102_train.csv")
    dev_df = pd.read_csv(DATA_DIR / "ds102_dev.csv")
    test_df = pd.read_csv(DATA_DIR / "ds102_test.csv")

    X_train = train_df['comment'].fillna("").astype(str).tolist()
    y_train = train_df['spam_label'].values
    X_dev = dev_df['comment'].fillna("").astype(str).tolist()
    y_dev = dev_df['spam_label'].values
    X_test = test_df['comment'].fillna("").astype(str).tolist()
    test_ids = test_df['id'].values if 'id' in test_df.columns else test_df['ID'].values

    # 2. Load cache
    loaded = np.load(CACHE_FILE, allow_pickle=True)
    dev_probs = {}
    test_probs = {}
    for key in loaded.files:
        if key.startswith("dev_"):
            m_name = key[4:]
            dev_probs[m_name] = loaded[key]
            test_probs[m_name] = loaded[f"test_{m_name}"]

    # -------------------------------------------------------------
    # 3. TRÍCH XUẤT 4 MÔ HÌNH TRỤ CỘT CHO MEGA BLEND
    # -------------------------------------------------------------
    print("\n📦 [1/4] Chuẩn bị xác suất của 4 mô hình trụ cột:")

    # [1] Linear SVM (Tuned)
    print("   • [1/4] Huấn luyện Linear SVM (Tuned)...")
    svm_params_path = SINGLE_DIR / "Linear SVM" / "tuning" / "best_params.json"
    with open(svm_params_path, "r", encoding="utf-8") as f:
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
    print(f"     ✅ Linear Dev F1: {f1_score(y_dev, np.argmax(dev_probs['Linear'], axis=1), average='macro')*100:.2f}%")

    # [2] PhoBERT-base (Tuned)
    print("   • [2/4] Nạp PhoBERT-base (Tuned)...")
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
    print(f"     ✅ PhoBERT Dev F1: {f1_score(y_dev, np.argmax(dev_probs['PhoBERT'], axis=1), average='macro')*100:.2f}% | Acc: {accuracy_score(y_dev, np.argmax(dev_probs['PhoBERT'], axis=1))*100:.2f}%")

    # [3] Feature Engineering cho GBDT (LGBM & CatBoost)
    print("\n   • Tạo đặc trưng n-gram SVD + Meta Features cho GBDT (LGBM & CatBoost)...")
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

    # [4] LightGBM
    print("   • [3/4] Huấn luyện LightGBM...")
    lgb_model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.06,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )
    lgb_model.fit(X_train_gbdt, y_train)
    dev_probs["LGBM"] = lgb_model.predict_proba(X_dev_gbdt)
    test_probs["LGBM"] = lgb_model.predict_proba(X_test_gbdt)
    print(f"     ✅ LightGBM Dev F1: {f1_score(y_dev, np.argmax(dev_probs['LGBM'], axis=1), average='macro')*100:.2f}%")

    # [5] CatBoost
    print("   • [4/4] Huấn luyện CatBoost...")
    cb_model = CatBoostClassifier(
        iterations=350,
        learning_rate=0.07,
        depth=6,
        loss_function='MultiClass',
        random_seed=42,
        verbose=0
    )
    cb_model.fit(X_train_gbdt, y_train)
    dev_probs["CatBoost"] = cb_model.predict_proba(X_dev_gbdt)
    test_probs["CatBoost"] = cb_model.predict_proba(X_test_gbdt)
    print(f"     ✅ CatBoost Dev F1: {f1_score(y_dev, np.argmax(dev_probs['CatBoost'], axis=1), average='macro')*100:.2f}%")

    # -------------------------------------------------------------
    # 4. TỐI ƯU HÓA MEGA BLEND (PHOBERT + LINEAR + LGBM + CATBOOST)
    # -------------------------------------------------------------
    print("\n" + "=" * 85)
    print("🎯 [2/4] TỐI ƯU HÓA MEGA BLEND (PHOBERT + LINEAR + LGBM + CATBOOST)")
    print("=" * 85)

    mega_models = ["PhoBERT", "Linear", "LGBM", "CatBoost"]
    d_mega = [dev_probs[m] for m in mega_models]
    t_mega = [test_probs[m] for m in mega_models]

    def objective_mega(trial):
        w_pho = trial.suggest_float("w_pho", 0.30, 0.70)
        w_lin = trial.suggest_float("w_lin", 0.05, 0.30)
        w_lgb = trial.suggest_float("w_lgb", 0.05, 0.25)
        w_cat = trial.suggest_float("w_cat", 0.05, 0.25)

        raw = [w_pho, w_lin, w_lgb, w_cat]
        norm = [w / sum(raw) for w in raw]

        blended = norm[0] * d_mega[0] + norm[1] * d_mega[1] + norm[2] * d_mega[2] + norm[3] * d_mega[3]
        preds = np.argmax(blended, axis=1)
        return fast_f1_macro(y_dev, preds)

    study_mega = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study_mega.optimize(objective_mega, n_trials=300)

    raw_m = [study_mega.best_params[f"w_{x}"] for x in ["pho", "lin", "lgb", "cat"]]
    weights_mega = {mega_models[i]: round(raw_m[i] / sum(raw_m), 4) for i in range(4)}

    prob_dev_mega = sum(weights_mega[mega_models[i]] * d_mega[i] for i in range(4))
    prob_test_mega = sum(weights_mega[mega_models[i]] * t_mega[i] for i in range(4))
    preds_dev_mega = np.argmax(prob_dev_mega, axis=1)
    preds_test_mega = np.argmax(prob_test_mega, axis=1)

    f1_mega = f1_score(y_dev, preds_dev_mega, average='macro')
    acc_mega = accuracy_score(y_dev, preds_dev_mega)
    print(f"   • Dev F1-macro : {f1_mega*100:.2f}% | Dev Accuracy: {acc_mega*100:.2f}%")
    print(f"   • Trọng số tối ưu : {weights_mega}")

    # -------------------------------------------------------------
    # 5. TỔ HỢP MỞ RỘNG: ULTRA MEGA BLEND (+ mDeBERTa & BERT)
    # -------------------------------------------------------------
    print("\n" + "=" * 85)
    print("🚀 [3/4] TỔ HỢP ĐỈNH CAO: ULTRA MEGA BLEND (THÊM mDeBERTa & BERT ĐA NGỮ)")
    print("=" * 85)

    ultra_models = ["PhoBERT", "DenyBert", "BERT", "Linear", "LGBM", "CatBoost"]
    d_ultra = [dev_probs["PhoBERT"], dev_probs["DenyBert"], dev_probs["BERT"], dev_probs["Linear"], dev_probs["LGBM"], dev_probs["CatBoost"]]
    t_ultra = [test_probs["PhoBERT"], test_probs["DenyBert"], test_probs["BERT"], test_probs["Linear"], test_probs["LGBM"], test_probs["CatBoost"]]

    def objective_ultra(trial):
        w_pho = trial.suggest_float("w_pho", 0.20, 0.45)
        w_deny = trial.suggest_float("w_deny", 0.15, 0.35)
        w_bert = trial.suggest_float("w_bert", 0.10, 0.25)
        w_lin = trial.suggest_float("w_lin", 0.05, 0.20)
        w_lgb = trial.suggest_float("w_lgb", 0.05, 0.18)
        w_cat = trial.suggest_float("w_cat", 0.05, 0.18)

        raw = [w_pho, w_deny, w_bert, w_lin, w_lgb, w_cat]
        norm = [w / sum(raw) for w in raw]

        blended = np.zeros_like(d_ultra[0])
        for i, nw in enumerate(norm):
            blended += nw * d_ultra[i]

        preds = np.argmax(blended, axis=1)
        return fast_f1_macro(y_dev, preds)

    study_ultra = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study_ultra.optimize(objective_ultra, n_trials=350)

    raw_u = [study_ultra.best_params[f"w_{x}"] for x in ["pho", "deny", "bert", "lin", "lgb", "cat"]]
    weights_ultra = {ultra_models[i]: round(raw_u[i] / sum(raw_u), 4) for i in range(6)}

    prob_dev_ultra = sum(weights_ultra[ultra_models[i]] * d_ultra[i] for i in range(6))
    prob_test_ultra = sum(weights_ultra[ultra_models[i]] * t_ultra[i] for i in range(6))
    preds_dev_ultra = np.argmax(prob_dev_ultra, axis=1)
    preds_test_ultra = np.argmax(prob_test_ultra, axis=1)

    f1_ultra = f1_score(y_dev, preds_dev_ultra, average='macro')
    acc_ultra = accuracy_score(y_dev, preds_dev_ultra)
    print(f"   • Dev F1-macro : {f1_ultra*100:.2f}% | Dev Accuracy: {acc_ultra*100:.2f}%")
    print(f"   • Trọng số tối ưu : {weights_ultra}")
    print(f"   • Tỷ trọng Transformers: {(weights_ultra['PhoBERT'] + weights_ultra['DenyBert'] + weights_ultra['BERT'])*100:.1f}%")

    # -------------------------------------------------------------
    # 6. XUẤT CÁC FILE NỘP BÀI KAGGLE
    # -------------------------------------------------------------
    print("\n" + "=" * 85)
    print("📁 [4/4] XUẤT CÁC FILE NỘP BÀI KAGGLE:")
    print("=" * 85)

    # 1. Mega Blend (PhoBERT + Linear + LGBM + CatBoost) - Giống hệt bạn của bạn
    sub_mega_df = pd.DataFrame({"ID": test_ids, "spam_label": preds_test_mega})
    mega_sub_path = MEGA_DIR / "submission_mega_blend_phobert_linear_lgbm_catboost.csv"
    sub_mega_df.to_csv(mega_sub_path, index=False)
    print(f"   ✅ [Mega Blend 4 Mô hình]: {mega_sub_path}")
    print(f"      ↳ Phân phối nhãn: {dict(sub_mega_df['spam_label'].value_counts())}")

    # 2. Ultra Mega Blend (Thêm mDeBERTa & BERT)
    sub_ultra_df = pd.DataFrame({"ID": test_ids, "spam_label": preds_test_ultra})
    ultra_sub_path = MEGA_DIR / "submission_ultra_mega_blend_with_all_transformers.csv"
    sub_ultra_df.to_csv(ultra_sub_path, index=False)
    print(f"   ✅ [Ultra Mega Blend 6 Mô hình]: {ultra_sub_path}")
    print(f"      ↳ Phân phối nhãn: {dict(sub_ultra_df['spam_label'].value_counts())}")

    # Metadata
    meta_result = {
        "mega_blend_4": {
            "models": mega_models,
            "weights": weights_mega,
            "dev_f1": round(f1_mega, 4),
            "dev_acc": round(acc_mega, 4)
        },
        "ultra_mega_blend_6": {
            "models": ultra_models,
            "weights": weights_ultra,
            "dev_f1": round(f1_ultra, 4),
            "dev_acc": round(acc_ultra, 4)
        }
    }
    with open(MEGA_DIR / "mega_blend_results.json", "w", encoding="utf-8") as f:
        json.dump(meta_result, f, indent=4, ensure_ascii=False)
    print(f"   ✅ Đã lưu kết quả cấu hình: {MEGA_DIR / 'mega_blend_results.json'}")

if __name__ == "__main__":
    main()
