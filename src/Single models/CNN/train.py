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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score

# 1. Cấu hình đường dẫn và hằng số
BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "dataset"
RES_DIR = BASE_DIR / "results" / "Single models" / "CNN"
OUT_DIR = RES_DIR / "pretuning"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "TextCNN"
VOCAB_SIZE = 30000
MAX_LEN = 128
EMBED_DIM = 128
NUM_FILTERS = 128
FILTER_SIZES = [2, 3, 4]
BATCH_SIZE = 64
LR = 1e-3
MAX_EPOCHS = 1000
PATIENCE = 7

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Xử lý văn bản và xây dựng từ vựng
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
        # x: [batch_size, seq_len]
        emb = self.embedding(x).permute(0, 2, 1)  # [batch_size, embed_dim, seq_len]
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(emb))  # [batch_size, num_filters, seq_len - fs + 1]
            p = F.adaptive_max_pool1d(c, 1).squeeze(2)  # [batch_size, num_filters]
            pooled.append(p)
        cat = torch.cat(pooled, dim=1)  # [batch_size, num_filters * len(filter_sizes)]
        out = self.fc(self.dropout(cat))
        return out

def main():
    print("=" * 65)
    print(f"🚀 [STAGE: PRE-TUNING / DRY-RUN] BẮT ĐẦU: {MODEL_NAME}")
    print(f"⚡ Thiết bị sử dụng: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 65)

    # Load data
    train_df = pd.read_csv(DATA_DIR / "ds102_train.csv")
    dev_df = pd.read_csv(DATA_DIR / "ds102_dev.csv")
    test_df = pd.read_csv(DATA_DIR / "ds102_test.csv")

    X_train_raw = train_df['comment'].fillna("").astype(str).tolist()
    y_train = train_df['spam_label'].values
    X_dev_raw = dev_df['comment'].fillna("").astype(str).tolist()
    y_dev = dev_df['spam_label'].values
    X_test_raw = test_df['comment'].fillna("").astype(str).tolist()
    test_ids = test_df['id'].values if 'id' in test_df.columns else test_df['ID'].values

    print(f"📥 Dữ liệu: Train={len(X_train_raw)}, Dev={len(X_dev_raw)}, Test={len(X_test_raw)}")
    print("⚙️ Đang xây dựng bộ từ vựng (Vocabulary)...")
    vocab = build_vocab(X_train_raw, max_vocab=VOCAB_SIZE)
    print(f"   Kích thước từ vựng thực tế: {len(vocab)} từ.")

    train_loader = DataLoader(ReviewDataset(X_train_raw, y_train, vocab), batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(ReviewDataset(X_dev_raw, y_dev, vocab), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(ReviewDataset(X_test_raw, vocab=vocab), batch_size=BATCH_SIZE, shuffle=False)

    model = TextCNN(len(vocab), EMBED_DIM, NUM_FILTERS, FILTER_SIZES, num_classes=4, dropout=0.3).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    start_epoch = 1
    best_f1 = -1.0
    best_weights = None
    no_improve_epochs = 0
    checkpoint_file = OUT_DIR / "last_checkpoint.pt"

    if checkpoint_file.exists():
        try:
            ckpt = torch.load(checkpoint_file, map_location=DEVICE)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            best_f1 = ckpt["best_f1"]
            best_weights = copy.deepcopy(model.state_dict())
            no_improve_epochs = ckpt["no_improve_epochs"]
            print(f"🔄 Đã phát hiện checkpoint! Tự động tiếp tục từ Epoch {start_epoch} (Kỷ lục trước đó: {best_f1*100:.2f}%)...\n")
        except Exception as e:
            print(f"⚠️ Không thể đọc checkpoint ({e}), bắt đầu huấn luyện từ đầu...\n")

    print(f"🧠 Bắt đầu huấn luyện (Epoch {start_epoch}->{MAX_EPOCHS}, Early Stopping Patience: {PATIENCE})...\n")

    try:
        for epoch in range(start_epoch, MAX_EPOCHS + 1):
            start_time = time.time()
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

            # Đánh giá trên tập Dev
            model.eval()
            dev_loss = 0.0
            dev_preds = []
            with torch.no_grad():
                for x_b, y_b in dev_loader:
                    x_b, y_b = x_b.to(DEVICE), y_b.to(DEVICE)
                    logits = model(x_b)
                    loss = criterion(logits, y_b)
                    dev_loss += loss.item() * len(y_b)
                    preds = torch.argmax(logits, dim=1).cpu().numpy()
                    dev_preds.extend(preds)

            dev_loss = dev_loss / len(X_dev_raw)
            dev_f1 = f1_score(y_dev, dev_preds, average='macro')
            epoch_sec = time.time() - start_time

            if dev_f1 > best_f1:
                best_f1 = dev_f1
                best_weights = copy.deepcopy(model.state_dict())
                torch.save(best_weights, OUT_DIR / "best_model.pt")
                no_improve_epochs = 0
                flag = f"🔥 [KỶ LỤC MỚI: {dev_f1*100:.2f}% (Đã lưu disk)]"
            else:
                no_improve_epochs += 1
                flag = f"| Patience: {no_improve_epochs}/{PATIENCE}"

            now_str = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"   [{now_str}] [Epoch {epoch:03d}/{MAX_EPOCHS}] Train Loss: {train_loss:.4f} | Dev Loss: {dev_loss:.4f} | Dev F1: {dev_f1*100:.2f}% ({epoch_sec:.1f}s) {flag}")

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_f1": best_f1,
                "no_improve_epochs": no_improve_epochs
            }, checkpoint_file)

            if no_improve_epochs >= PATIENCE:
                print(f"\n⛔ Kích hoạt Early Stopping tại Epoch {epoch}! Khôi phục trọng số tốt nhất (Best Dev F1: {best_f1*100:.2f}%).")
                break
    except KeyboardInterrupt:
        print(f"\n\n⚠️ ĐÃ NHẬN TÍN HIỆU DỪNG (Ctrl+C)! Đang lưu lại kỷ lục tốt nhất đã đạt được...")

    if no_improve_epochs >= PATIENCE and checkpoint_file.exists():
        checkpoint_file.unlink()

    # Load best weights
    if best_weights is not None:
        model.load_state_dict(best_weights)
        torch.save(best_weights, OUT_DIR / "best_model.pt")

    # Đánh giá chi tiết mô hình tốt nhất trên tập Dev
    model.eval()
    final_dev_preds = []
    with torch.no_grad():
        for x_b, _ in dev_loader:
            x_b = x_b.to(DEVICE)
            logits = model(x_b)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            final_dev_preds.extend(preds)

    f1_m = f1_score(y_dev, final_dev_preds, average='macro')
    acc = accuracy_score(y_dev, final_dev_preds)
    prec_m = precision_score(y_dev, final_dev_preds, average='macro')
    rec_m = recall_score(y_dev, final_dev_preds, average='macro')

    print("\n📊 KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP DEV (BEST MODEL):")
    print(f"   • F1-macro : {f1_m * 100:.2f}% ({f1_m:.4f})")
    print(f"   • Accuracy : {acc * 100:.2f}% ({acc:.4f})")
    print(f"   • Precision: {prec_m * 100:.2f}% ({prec_m:.4f})")
    print(f"   • Recall   : {rec_m * 100:.2f}% ({rec_m:.4f})")
    print("\nClassification Report:")
    print(classification_report(y_dev, final_dev_preds, digits=4))

    # Sinh dự đoán tập Test
    print("📤 Đang sinh dự đoán trên tập kiểm thử (Test)...")
    test_preds = []
    with torch.no_grad():
        for x_b in test_loader:
            x_b = x_b.to(DEVICE)
            logits = model(x_b)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            test_preds.extend(preds)

    sub_df = pd.DataFrame({"ID": test_ids, "spam_label": test_preds})
    sub_filename = f"pretuning_{MODEL_NAME}.csv"
    sub_df.to_csv(OUT_DIR / sub_filename, index=False)
    print(f"   ✅ Đã lưu file nộp bài: {OUT_DIR / sub_filename} ({len(sub_df)+1} dòng)")

    metrics_data = {
        "model_name": MODEL_NAME,
        "stage": "pretuning",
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

    # Tự động cập nhật bảng tổng hợp
    update_script = BASE_DIR / "src" / "tools" / "update_summary.py"
    if update_script.exists():
        subprocess.run(["python", str(update_script)], check=False)
        print("   ✅ Đã tự động cập nhật bảng tổng kết (results_summary.md)!")

if __name__ == "__main__":
    main()
