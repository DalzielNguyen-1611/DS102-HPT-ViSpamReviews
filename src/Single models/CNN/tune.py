import os
import re
import json
import copy
import time
import subprocess
from collections import Counter
from pathlib import Path
import pandas as pd
import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score

optuna.logging.set_verbosity(optuna.logging.WARNING)

# 1. Cấu hình đường dẫn và hằng số
BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "dataset"
RES_DIR = BASE_DIR / "results" / "Single models" / "CNN"
OUT_DIR = RES_DIR / "tuning"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "TextCNN"
N_TRIALS = 50
VOCAB_SIZE = 30000
MAX_LEN = 128
FILTER_SIZES = [2, 3, 4]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Xử lý văn bản và Dataset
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

class ReviewDataset(Dataset):
    def __init__(self, texts, labels=None, vocab=None, max_len=MAX_LEN):
        self.data = [text_to_indices(t, vocab, max_len) for t in texts]
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        x = torch.tensor(self.data[index], dtype=torch.long)
        if self.labels is not None:
            y = torch.tensor(self.labels[index], dtype=torch.long)
            return x, y
        return x

# 3. Kiến trúc mô hình TextCNN
class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_filters, filter_sizes, num_classes=4, dropout=0.3):
        super(TextCNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=fs)
            for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)

    def forward(self, x):
        emb = self.embedding(x).permute(0, 2, 1)  # [batch_size, embed_dim, seq_len]
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(emb))
            p = F.adaptive_max_pool1d(c, 1).squeeze(2)
            pooled.append(p)
        cat = torch.cat(pooled, dim=1)
        out = self.fc(self.dropout(cat))
        return out

def main():
    print("=" * 65)
    print(f"🚀 [STAGE: HYPERPARAMETER TUNING] BẮT ĐẦU: {MODEL_NAME} ({N_TRIALS} TRIALS)")
    print(f"⚡ Thiết bị sử dụng: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 65)

    # 1. Load data
    train_df = pd.read_csv(DATA_DIR / "ds102_train.csv")
    dev_df = pd.read_csv(DATA_DIR / "ds102_dev.csv")
    test_df = pd.read_csv(DATA_DIR / "ds102_test.csv")

    X_train_raw = train_df['comment'].fillna("").astype(str).tolist()
    y_train = train_df['spam_label'].values
    X_dev_raw = dev_df['comment'].fillna("").astype(str).tolist()
    y_dev = dev_df['spam_label'].values
    X_test_raw = test_df['comment'].fillna("").astype(str).tolist()
    test_ids = test_df['id'].values if 'id' in test_df.columns else test_df['ID'].values

    vocab = build_vocab(X_train_raw, max_vocab=VOCAB_SIZE)
    vocab_size = len(vocab)
    print(f"📥 Dữ liệu: Train={len(X_train_raw)}, Dev={len(X_dev_raw)}, Test={len(X_test_raw)} | Vocab: {vocab_size} từ.")

    # 2. Định nghĩa hàm tối ưu hóa Optuna
    def objective(trial):
        embed_dim = trial.suggest_categorical("embed_dim", [128, 256, 300])
        num_filters = trial.suggest_categorical("num_filters", [64, 128, 256])
        dropout = trial.suggest_float("dropout", 0.2, 0.5, step=0.1)
        lr = trial.suggest_float("lr", 1e-4, 1e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [32, 64])

        train_loader = DataLoader(ReviewDataset(X_train_raw, y_train, vocab), batch_size=batch_size, shuffle=True)
        dev_loader = DataLoader(ReviewDataset(X_dev_raw, y_dev, vocab), batch_size=batch_size, shuffle=False)

        model = TextCNN(vocab_size, embed_dim, num_filters, FILTER_SIZES, num_classes=4, dropout=dropout).to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        completed_so_far = len([t for t in trial.study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        trial_num = completed_so_far + 1
        print(f"\n   🔹 [Trial {trial_num:02d}/{N_TRIALS:02d}] Bắt đầu: embed={embed_dim}, filters={num_filters}, lr={lr:.1e}, bs={batch_size}, drop={dropout}")

        best_dev_f1 = 0.0
        patience = 7
        no_improve = 0
        trial_epochs = 1000

        for epoch in range(1, trial_epochs + 1):
            t0 = time.time()
            model.train()
            total_loss = 0.0
            for x_b, y_b in train_loader:
                x_b, y_b = x_b.to(DEVICE), y_b.to(DEVICE)
                optimizer.zero_grad()
                logits = model(x_b)
                loss = criterion(logits, y_b)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(y_b)

            train_loss = total_loss / len(X_train_raw)

            # Dev evaluation
            model.eval()
            dev_preds = []
            with torch.no_grad():
                for x_b, _ in dev_loader:
                    x_b = x_b.to(DEVICE)
                    logits = model(x_b)
                    dev_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())

            f1 = f1_score(y_dev, dev_preds, average='macro')
            sec = time.time() - t0

            if f1 > best_dev_f1:
                best_dev_f1 = f1
                no_improve = 0
                flag = f"🔥 [Kỷ lục trial: {f1*100:.2f}%]"
            else:
                no_improve += 1
                flag = f"(Patience: {no_improve}/{patience})"

            print(f"      ↳ [Ep {epoch:03d}/{trial_epochs:03d}] Train Loss: {train_loss:.4f} | Dev F1: {f1*100:.2f}% ({sec:.1f}s) {flag}")

            if no_improve >= patience:
                break

        return best_dev_f1

    def logging_callback(study, trial):
        trial_num = trial.number + 1
        val = trial.value if trial.value is not None else 0.0
        best_val = study.best_value
    def logging_callback(study, trial):
        completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        val = trial.value if trial.value is not None else 0.0
        best_val = study.best_value
        is_best = "🔥 [BEST MỚI]" if val == best_val else ""
        print(f"   👉 [Trial {completed:02d}/{N_TRIALS:02d}] Hoàn thành | Dev F1: {val*100:.2f}% | Best F1: {best_val*100:.2f}% {is_best}")
        if val == best_val:
            with open(OUT_DIR / "best_params.json", "w", encoding="utf-8") as f:
                json.dump(study.best_trial.params, f, indent=4, ensure_ascii=False)

    # 3. Chạy Optuna với SQLite Storage (Hỗ trợ khôi phục khi gặp sự cố)
    import sqlite3
    db_path = OUT_DIR / "optuna_study.db"
    if db_path.exists():
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='trials'")
        if cur.fetchone():
            cur.execute("SELECT trial_id, number FROM trials WHERE state != 'COMPLETE'")
            bad_trials = cur.fetchall()
            if bad_trials:
                print(f"🧹 Dọn dẹp {len(bad_trials)} trial(s) bị gián đoạn/crash trước đó: {[f'Trial {b[1]+1:02d}' for b in bad_trials]}")
                for bid, bnum in bad_trials:
                    for tbl in ['trial_params', 'trial_values', 'trial_intermediate_values', 'trial_user_attributes', 'trial_system_attributes', 'trial_heartbeats']:
                        try:
                            cur.execute(f"DELETE FROM {tbl} WHERE trial_id = ?", (bid,))
                        except Exception:
                            pass
                    cur.execute("DELETE FROM trials WHERE trial_id = ?", (bid,))
                conn.commit()
        conn.close()

    storage_url = f"sqlite:///{db_path.as_posix()}"
    study = optuna.create_study(
        study_name=MODEL_NAME,
        storage=storage_url,
        load_if_exists=True,
        direction="maximize"
    )

    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    n_completed = len(completed_trials)

    if n_completed >= N_TRIALS:
        print(f"\n✅ Đã có sẵn dữ liệu {n_completed}/{N_TRIALS} trials hoàn thành trong SQLite database!")
    else:
        if n_completed > 0:
            print(f"\n🔄 PHÁT HIỆN TIẾN TRÌNH CŨ: Đã hoàn tất {n_completed}/{N_TRIALS} trials.")
            print(f"▶️ Tự động khôi phục và tiếp tục chạy lại từ Trial {n_completed + 1:02d}...")
        else:
            print(f"\n🔄 Bắt đầu tối ưu hóa siêu tham số ({N_TRIALS} trials)...")

        remaining = N_TRIALS - n_completed
        study.optimize(objective, n_trials=remaining, callbacks=[logging_callback])

    best_trial = study.best_trial
    best_params = best_trial.params
    best_val = best_trial.value if best_trial.value is not None else 0.0
    print("\n🏆 KẾT QUẢ TỐI ƯU NHẤT (BEST TRIAL):")
    print(f"   • Best Dev F1-macro: {best_val * 100:.2f}% ({best_val:.4f})")
    print(f"   • Best Parameters  : {best_params}")

    with open(OUT_DIR / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4, ensure_ascii=False)

    # 4. Huấn luyện lại mô hình tốt nhất với Max Epochs = 1000 và Patience = 7
    print("\n" + "=" * 65)
    print("🧠 HUẤN LUYỆN LẠI MÔ HÌNH TỐI ƯU (FINAL RE-TRAIN: MAX_EPOCHS=1000, PATIENCE=7)")
    print("=" * 65)

    batch_size = best_params["batch_size"]
    train_loader = DataLoader(ReviewDataset(X_train_raw, y_train, vocab), batch_size=batch_size, shuffle=True)
    dev_loader = DataLoader(ReviewDataset(X_dev_raw, y_dev, vocab), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(ReviewDataset(X_test_raw, vocab=vocab), batch_size=batch_size, shuffle=False)

    final_model = TextCNN(
        vocab_size,
        best_params["embed_dim"],
        best_params["num_filters"],
        FILTER_SIZES,
        num_classes=4,
        dropout=best_params["dropout"]
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=best_params["lr"], weight_decay=best_params["weight_decay"])

    best_f1 = -1.0
    best_weights = None
    no_improve_epochs = 0
    max_epochs = 1000
    patience = 7

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        final_model.train()
        total_loss = 0.0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            logits = final_model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_b)

        train_loss = total_loss / len(X_train_raw)

        # Eval
        final_model.eval()
        dev_loss = 0.0
        dev_preds = []
        with torch.no_grad():
            for x_b, y_b in dev_loader:
                x_b, y_b = x_b.to(DEVICE), y_b.to(DEVICE)
                logits = final_model(x_b)
                dev_loss += criterion(logits, y_b).item() * len(y_b)
                dev_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())

        dev_loss = dev_loss / len(X_dev_raw)
        dev_f1 = f1_score(y_dev, dev_preds, average='macro')
        sec = time.time() - t0

        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_weights = copy.deepcopy(final_model.state_dict())
            no_improve_epochs = 0
            flag = f"🔥 [KỶ LỤC MỚI: {dev_f1*100:.2f}%]"
        else:
            no_improve_epochs += 1
            flag = f"| Patience: {no_improve_epochs}/{patience}"

        now_str = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"   [{now_str}] [Epoch {epoch:03d}/{max_epochs}] Train Loss: {train_loss:.4f} | Dev Loss: {dev_loss:.4f} | Dev F1: {dev_f1*100:.2f}% ({sec:.1f}s) {flag}")

        if no_improve_epochs >= patience:
            print(f"\n⛔ Early Stopping tại Epoch {epoch}! (Best Dev F1: {best_f1*100:.2f}%).")
            break

    # Restore best weights
    if best_weights is not None:
        final_model.load_state_dict(best_weights)
        torch.save(best_weights, OUT_DIR / "best_model.pt")

    # Evaluate
    final_model.eval()
    final_preds = []
    with torch.no_grad():
        for x_b, _ in dev_loader:
            x_b = x_b.to(DEVICE)
            final_preds.extend(torch.argmax(final_model(x_b), dim=1).cpu().numpy())

    f1_m = f1_score(y_dev, final_preds, average='macro')
    acc = accuracy_score(y_dev, final_preds)
    prec_m = precision_score(y_dev, final_preds, average='macro')
    rec_m = recall_score(y_dev, final_preds, average='macro')

    print("\n📊 KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP DEV (BEST TUNED MODEL):")
    print(f"   • F1-macro : {f1_m * 100:.2f}% ({f1_m:.4f})")
    print(f"   • Accuracy : {acc * 100:.2f}% ({acc:.4f})")
    print(f"   • Precision: {prec_m * 100:.2f}% ({prec_m:.4f})")
    print(f"   • Recall   : {rec_m * 100:.2f}% ({rec_m:.4f})")
    print("\nClassification Report:")
    print(classification_report(y_dev, final_preds, digits=4))

    # Test predictions
    print("📤 Đang sinh dự đoán trên tập kiểm thử (Test)...")
    test_preds = []
    with torch.no_grad():
        for x_b in test_loader:
            x_b = x_b.to(DEVICE)
            test_preds.extend(torch.argmax(final_model(x_b), dim=1).cpu().numpy())

    sub_df = pd.DataFrame({"ID": test_ids, "spam_label": test_preds})
    sub_filename = f"tuning_{MODEL_NAME}.csv"
    sub_df.to_csv(OUT_DIR / sub_filename, index=False)
    print(f"   ✅ Đã lưu file nộp bài: {OUT_DIR / sub_filename} ({len(sub_df)+1} dòng)")

    metrics_data = {
        "model_name": MODEL_NAME,
        "stage": "tuning",
        "f1_macro": round(float(f1_m), 4),
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(prec_m), 4),
        "recall_macro": round(float(rec_m), 4),
        "kaggle_public_lb": None,
        "status": "✅ Completed"
    }
    with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=4, ensure_ascii=False)
    print(f"   ✅ Đã lưu metrics vào: {OUT_DIR / 'metrics.json'}")

    # Tự động cập nhật summary
    update_script = BASE_DIR / "src" / "tools" / "update_summary.py"
    if update_script.exists():
        subprocess.run(["python", str(update_script)], check=False)
        print("   ✅ Đã tự động cập nhật bảng tổng kết (results_summary.md)!")

if __name__ == "__main__":
    main()
