import os
import re
import json
import time
import itertools
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.naive_bayes import ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 1. Cấu hình đường dẫn
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset"
RES_DIR = BASE_DIR / "results" / "Ensemble"
CACHE_FILE = RES_DIR / "cached_probs.npz"
OUT_JSON = RES_DIR / "top_10_ensemble_combinations.json"
OUT_CSV = RES_DIR / "best_ensemble_submission.csv"
RES_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 128
VOCAB_SIZE = 30000

# 2. Tokenizer & Dataset cho DL (LSTM, GRU, CNN)
def tokenize(text):
    return re.findall(r'\w+', str(text).lower())

def build_vocab(texts, max_vocab=VOCAB_SIZE):
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, _ in counter.most_common(max_vocab - 2):
        vocab[word] = len(vocab)
    return vocab

def text_to_indices(text, vocab, max_len=MAX_LEN):
    tokens = tokenize(text)
    indices = [vocab.get(tok, vocab["<unk>"]) for tok in tokens[:max_len]]
    if len(indices) < max_len:
        indices += [vocab["<pad>"]] * (max_len - len(indices))
    return indices

class SeqDataset(Dataset):
    def __init__(self, texts, vocab=None, max_len=MAX_LEN):
        self.data = [text_to_indices(t, vocab, max_len) for t in texts]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return torch.tensor(self.data[index], dtype=torch.long)

class TransformerDataset(Dataset):
    def __init__(self, texts, tokenizer=None, max_len=MAX_LEN):
        assert tokenizer is not None, "Tokenizer must be provided"
        self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt")

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, index):
        return {key: val[index] for key, val in self.encodings.items()}

# 3. Kiến trúc mô hình Deep Learning
class BiLSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_layers=2, num_classes=4, dropout=0.3):
        super(BiLSTMModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        out, _ = self.lstm(self.embedding(x))
        pooled = torch.max(out, dim=1)[0]
        return self.fc(self.dropout(pooled))

class BiGRUModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, num_layers=2, num_classes=4, dropout=0.3):
        super(BiGRUModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        out, _ = self.gru(self.embedding(x))
        pooled = torch.max(out, dim=1)[0]
        return self.fc(self.dropout(pooled))

class TextCNNModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, num_filters=256, filter_sizes=[2, 3, 4], num_classes=4, dropout=0.2):
        super(TextCNNModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=fs)
            for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)

    def forward(self, x):
        emb = self.embedding(x).permute(0, 2, 1)
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(emb))
            p = F.adaptive_max_pool1d(c, 1).squeeze(2)
            pooled.append(p)
        cat = torch.cat(pooled, dim=1)
        return self.fc(self.dropout(cat))

# 4. Trích xuất xác suất cho 13 mô hình
def extract_all_probabilities():
    print("=" * 70)
    print("📥 ĐANG TRÍCH XUẤT XÁC SUẤT DỰ ĐOÁN CỦA CẢ 13 MÔ HÌNH...")
    print("=" * 70)

    train_df = pd.read_csv(DATA_DIR / "ds102_train.csv")
    dev_df = pd.read_csv(DATA_DIR / "ds102_dev.csv")
    test_df = pd.read_csv(DATA_DIR / "ds102_test.csv")

    X_train = train_df['comment'].fillna("").astype(str).tolist()
    y_train = train_df['spam_label'].values
    X_dev = dev_df['comment'].fillna("").astype(str).tolist()
    y_dev = dev_df['spam_label'].values
    X_test = test_df['comment'].fillna("").astype(str).tolist()
    test_ids = test_df['id'].values if 'id' in test_df.columns else test_df['ID'].values

    dev_probs = {}
    test_probs = {}

    # --- NHÓM 1: 4 MÔ HÌNH MACHINE LEARNING CỔ ĐIỂN ---
    print("\n[1/4] Đang huấn luyện & suy luận 4 mô hình Machine Learning...")
    vectorizer = FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25000, sublinear_tf=True)),
        ('char', TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=3, max_features=25000, sublinear_tf=True))
    ])
    X_tr = vectorizer.fit_transform(X_train)
    X_de = vectorizer.transform(X_dev)
    X_te = vectorizer.transform(X_test)

    # 1. Complement Naive Bayes
    print("   • [1/13] Complement Naive Bayes...")
    cnb = ComplementNB()
    cnb.fit(X_tr, y_train)
    dev_probs["Complement Naive Bayes"] = cnb.predict_proba(X_de)
    test_probs["Complement Naive Bayes"] = cnb.predict_proba(X_te)

    # 2. Logistic Regression
    print("   • [2/13] Logistic Regression...")
    lr = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    lr.fit(X_tr, y_train)
    dev_probs["Logistic Regression"] = lr.predict_proba(X_de)
    test_probs["Logistic Regression"] = lr.predict_proba(X_te)

    # 3. Linear SVM (Calibrated)
    print("   • [3/13] Linear SVM (Calibrated)...")
    base_svm = LinearSVC(C=1.0, random_state=42, max_iter=3000)
    svm = CalibratedClassifierCV(estimator=base_svm, cv=3)
    svm.fit(X_tr, y_train)
    dev_probs["Linear SVM"] = svm.predict_proba(X_de)
    test_probs["Linear SVM"] = svm.predict_proba(X_te)

    # 4. Random Forest
    print("   • [4/13] Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=30, n_jobs=-1, random_state=42)
    rf.fit(X_tr, y_train)
    dev_probs["Random Forest"] = rf.predict_proba(X_de)
    test_probs["Random Forest"] = rf.predict_proba(X_te)

    # --- NHÓM 2: 3 MÔ HÌNH DEEP LEARNING (DL) ---
    print("\n[2/4] Đang suy luận 3 mô hình Deep Learning (PyTorch)...")
    vocab = build_vocab(X_train, max_vocab=VOCAB_SIZE)
    dev_dl_loader = DataLoader(SeqDataset(X_dev, vocab), batch_size=64, shuffle=False)
    test_dl_loader = DataLoader(SeqDataset(X_test, vocab), batch_size=64, shuffle=False)

    def run_dl_inference(model):
        model.eval()
        d_p, t_p = [], []
        with torch.no_grad():
            for x in dev_dl_loader:
                logits = model(x.to(DEVICE))
                d_p.extend(F.softmax(logits, dim=1).cpu().numpy())
            for x in test_dl_loader:
                logits = model(x.to(DEVICE))
                t_p.extend(F.softmax(logits, dim=1).cpu().numpy())
        return np.array(d_p), np.array(t_p)

    # 5. LSTM
    print("   • [5/13] Bi-LSTM...")
    lstm_m = BiLSTMModel(len(vocab)).to(DEVICE)
    lstm_pt = BASE_DIR / "results" / "Single models" / "LSTM" / "pretuning" / "best_model.pt"
    if not lstm_pt.exists():
        lstm_pt = BASE_DIR / "results" / "Single models" / "LSTM" / "tuning" / "best_model.pt"
    lstm_m.load_state_dict(torch.load(lstm_pt, map_location=DEVICE))
    dev_probs["LSTM"], test_probs["LSTM"] = run_dl_inference(lstm_m)

    # 6. GRU
    print("   • [6/13] Bi-GRU...")
    gru_pt = BASE_DIR / "results" / "Single models" / "GRU" / "tuning" / "best_model.pt"
    if gru_pt.exists():
        gru_m = BiGRUModel(len(vocab), embed_dim=128, hidden_dim=256, num_layers=2, dropout=0.3).to(DEVICE)
        gru_m.load_state_dict(torch.load(gru_pt, map_location=DEVICE))
    else:
        gru_pt = BASE_DIR / "results" / "Single models" / "GRU" / "pretuning" / "best_model.pt"
        gru_m = BiGRUModel(len(vocab)).to(DEVICE)
        gru_m.load_state_dict(torch.load(gru_pt, map_location=DEVICE))
    dev_probs["GRU"], test_probs["GRU"] = run_dl_inference(gru_m)

    # 7. CNN
    print("   • [7/13] TextCNN...")
    cnn_pt = BASE_DIR / "results" / "Single models" / "CNN" / "tuning" / "best_model.pt"
    if cnn_pt.exists():
        cnn_m = TextCNNModel(len(vocab), embed_dim=256, num_filters=256, filter_sizes=[2, 3, 4], dropout=0.2).to(DEVICE)
        cnn_m.load_state_dict(torch.load(cnn_pt, map_location=DEVICE))
    else:
        cnn_pt = BASE_DIR / "results" / "Single models" / "CNN" / "pretuning" / "best_model.pt"
        cnn_m = TextCNNModel(len(vocab)).to(DEVICE)
        cnn_m.load_state_dict(torch.load(cnn_pt, map_location=DEVICE))
    dev_probs["CNN"], test_probs["CNN"] = run_dl_inference(cnn_m)

    # --- NHÓM 3: 6 MÔ HÌNH TRANSFORMER ---
    print("\n[3/4] Đang suy luận 6 mô hình Pretrained Transformer trên GPU...")
    transformers_meta = [
        ("BERT", "bert-base-multilingual-cased", BASE_DIR / "results" / "Single models" / "BERT" / "pretuning" / "best_model.pt"),
        ("RoBERTa", "vinai/phobert-base-v2", BASE_DIR / "results" / "Single models" / "RoBERTa" / "pretuning" / "best_model.pt"),
        ("DistilBERT", "distilbert-base-multilingual-cased", BASE_DIR / "results" / "Single models" / "DistilBERT" / "pretuning" / "best_model.pt"),
        ("ALBERT", "albert-base-v2", BASE_DIR / "results" / "Single models" / "ALBERT" / "pretuning" / "best_model.pt"),
        ("XLNet", "xlnet-base-cased", BASE_DIR / "results" / "Single models" / "XLNet" / "pretuning" / "best_model.pt"),
        ("DenyBert", "microsoft/mdeberta-v3-base", BASE_DIR / "results" / "Single models" / "DenyBert" / "pretuning" / "best_model.pt"),
    ]

    for idx, (m_key, hf_id, weight_path) in enumerate(transformers_meta, start=8):
        print(f"   • [{idx}/13] {m_key} ({hf_id})...")
        tok = AutoTokenizer.from_pretrained(hf_id, use_fast=False if "phobert" in hf_id else True)
        d_load = DataLoader(TransformerDataset(X_dev, tok), batch_size=32, shuffle=False)
        t_load = DataLoader(TransformerDataset(X_test, tok), batch_size=32, shuffle=False)

        mod = AutoModelForSequenceClassification.from_pretrained(hf_id, num_labels=4).to(DEVICE)
        mod.load_state_dict(torch.load(weight_path, map_location=DEVICE))
        mod.eval()

        d_p, t_p = [], []
        with torch.no_grad():
            for b in d_load:
                ids = b["input_ids"].to(DEVICE)
                att = b["attention_mask"].to(DEVICE)
                with torch.cuda.amp.autocast():
                    out = mod(ids, attention_mask=att)
                d_p.extend(F.softmax(out.logits, dim=1).cpu().float().numpy())
            for b in t_load:
                ids = b["input_ids"].to(DEVICE)
                att = b["attention_mask"].to(DEVICE)
                with torch.cuda.amp.autocast():
                    out = mod(ids, attention_mask=att)
                t_p.extend(F.softmax(out.logits, dim=1).cpu().float().numpy())

        dev_probs[m_key] = np.array(d_p)
        test_probs[m_key] = np.array(t_p)

    # Lưu cache vào file .npz
    save_dict = {"y_dev": np.asarray(y_dev), "test_ids": np.asarray(test_ids)}
    for k in dev_probs:
        save_dict[f"dev_{k}"] = dev_probs[k]
        save_dict[f"test_{k}"] = test_probs[k]
    np.savez_compressed(CACHE_FILE, **save_dict)
    print(f"\n✅ Đã lưu cache toàn bộ 13 ma trận xác suất vào: {CACHE_FILE}")
    return dev_probs, test_probs, y_dev, test_ids

# 5. Hàm tính F1 macro siêu tốc với NumPy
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

def main():
    start_total_time = time.time()

    # Kiểm tra hoặc trích xuất cache
    if CACHE_FILE.exists():
        print(f"📦 Đã tìm thấy cache xác suất: {CACHE_FILE}")
        print("⚡ Đang nạp ma trận xác suất vào RAM...")
        loaded = np.load(CACHE_FILE, allow_pickle=True)
        y_dev = loaded["y_dev"]
        test_ids = loaded["test_ids"]
        dev_probs = {}
        test_probs = {}
        for key in loaded.files:
            if key.startswith("dev_"):
                m_name = key[4:]
                dev_probs[m_name] = loaded[key]
                test_probs[m_name] = loaded[f"test_{m_name}"]
    else:
        dev_probs, test_probs, y_dev, test_ids = extract_all_probabilities()

    model_names = list(dev_probs.keys())
    n_models = len(model_names)
    print("\n" + "=" * 70)
    print(f"🔍 BẮT ĐẦU QUÉT TOÀN BỘ 8.178 TỔ HỢP ENSEMBLE ({n_models} MÔ HÌNH)...")
    print(f"   Danh sách mô hình ({n_models}): {', '.join(model_names)}")
    print("=" * 70)

    # Hiển thị F1 đơn lẻ của từng mô hình
    print("\n📊 ĐIỂM F1-MACRO TỪNG MÔ HÌNH ĐƠN LẺ:")
    single_f1s = {}
    for m in model_names:
        preds = np.argmax(dev_probs[m], axis=1)
        f1 = fast_f1_macro(y_dev, preds)
        single_f1s[m] = f1
        print(f"   • {m:<25}: {f1 * 100:.2f}%")

    # Lưu kết quả
    best_overall_f1 = -1.0
    best_overall_combo = None
    all_results = []
    best_per_k = {}

    search_start = time.time()
    total_combos = 0

    # Chuyển đổi xác suất sang list các array để duyệt nhanh
    dev_array_list = [dev_probs[m] for m in model_names]
    test_array_list = [test_probs[m] for m in model_names]

    # Duyệt từ k=2 đến k=13
    for k in range(2, n_models + 1):
        best_k_f1 = -1.0
        best_k_combo = None

        combos_k = list(itertools.combinations(range(n_models), k))
        total_combos += len(combos_k)

        for combo_indices in combos_k:
            # Tính trung bình xác suất
            sum_prob = np.zeros_like(dev_array_list[0])
            for idx in combo_indices:
                sum_prob += dev_array_list[idx]
            preds = np.argmax(sum_prob, axis=1)
            f1 = fast_f1_macro(y_dev, preds)

            combo_names = [model_names[i] for i in combo_indices]

            if f1 > best_k_f1:
                best_k_f1 = f1
                best_k_combo = combo_names

            if f1 > best_overall_f1:
                best_overall_f1 = f1
                best_overall_combo = combo_names

            all_results.append({
                "k": k,
                "models": combo_names,
                "f1_macro": f1
            })

        best_per_k[k] = {"f1": best_k_f1, "combo": best_k_combo}

    search_elapsed = time.time() - search_start

    print(f"\n⚡ ĐÃ HOÀN TẤT QUÉT {total_combos} TỔ HỢP TRONG {search_elapsed:.2f} GIÂY! ({total_combos/search_elapsed:.0f} tổ hợp/giây)")
    print("=" * 70)

    # Sắp xếp để chọn ra Top 10 tốt nhất
    all_results.sort(key=lambda x: x["f1_macro"], reverse=True)
    top_10 = all_results[:10]

    print("\n🏆 TOP 10 TỔ HỢP ENSEMBLE XUẤT SẮC NHẤT LỊCH SỬ:")
    print("-" * 75)
    print(f"{'Hạng':<5} | {'Số Model':<8} | {'Dev F1-Macro':<14} | Các mô hình thành phần")
    print("-" * 75)
    for rank, item in enumerate(top_10, 1):
        names_str = " + ".join(item["models"])
        print(f"#{rank:<4} | k={item['k']:<6} | {item['f1_macro']*100:.2f}% ({item['f1_macro']:.4f}) | {names_str}")
    print("-" * 75)

    print("\n🌟 KỶ LỤC TỐT NHẤT THEO TỪNG KÍCH THƯỚC (k = 2..13):")
    print("-" * 75)
    for k in range(2, n_models + 1):
        f1_k = best_per_k[k]["f1"]
        combo_str = " + ".join(best_per_k[k]["combo"])
        print(f"   • k={k:02d} models: {f1_k*100:.2f}% | {combo_str}")
    print("-" * 75)

    # Lưu Top 10 vào JSON
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(top_10, f, indent=4, ensure_ascii=False)
    print(f"\n✅ Đã lưu Top 10 tổ hợp tốt nhất vào: {OUT_JSON}")

    # Tạo submission CSV cho tổ hợp #1 Vô địch
    winner = top_10[0]
    winner_indices = [model_names.index(m) for m in winner["models"]]
    test_sum_prob = np.zeros_like(test_array_list[0])
    for idx in winner_indices:
        test_sum_prob += test_array_list[idx]
    winner_test_preds = np.argmax(test_sum_prob, axis=1)

    sub_df = pd.DataFrame({"ID": test_ids, "spam_label": winner_test_preds})
    sub_df.to_csv(OUT_CSV, index=False)
    print(f"🔥 ĐÃ XUẤT FILE NỘP BÀI KAGLE CHO TỔ HỢP VÔ ĐỊCH: {OUT_CSV}")
    print(f"   • Tên tổ hợp: {' + '.join(winner['models'])}")
    print(f"   • Dev F1-macro: {winner['f1_macro']*100:.2f}%")
    print(f"   • Số dòng test: {len(sub_df)}")
    print(f"\n⏱️ Tổng thời gian thực thi toàn bộ: {time.time() - start_total_time:.1f}s")

if __name__ == "__main__":
    main()
