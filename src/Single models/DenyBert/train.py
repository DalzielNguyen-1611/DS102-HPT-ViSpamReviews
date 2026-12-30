import os
import json
import copy
import time
import subprocess
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

# 1. Cấu hình
BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "dataset"
RES_DIR = BASE_DIR / "results" / "Single models" / "DenyBert"
OUT_DIR = RES_DIR / "pretuning"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "mDeBERTa-v3-base"
HF_MODEL_ID = "microsoft/mdeberta-v3-base"
MAX_LEN = 128
BATCH_SIZE = 16
LR = 2e-5
MAX_EPOCHS = 1000
PATIENCE = 7
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class TransformerDataset(Dataset):
    def __init__(self, texts, labels=None, tokenizer=None, max_len=MAX_LEN):
        assert tokenizer is not None, "tokenizer must not be None"
        self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
        self.labels = labels

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, index):
        item = {key: val[index] for key, val in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item

def main():
    print("=" * 65)
    print(f"🚀 [STAGE: PRE-TUNING / DRY-RUN] BẮT ĐẦU: {MODEL_NAME} ({HF_MODEL_ID})")
    print(f"⚡ Thiết bị sử dụng: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | FP16 AMP: BẬT")
    print("=" * 65)

    train_df = pd.read_csv(DATA_DIR / "ds102_train.csv")
    dev_df = pd.read_csv(DATA_DIR / "ds102_dev.csv")
    test_df = pd.read_csv(DATA_DIR / "ds102_test.csv")

    X_train_raw = train_df['comment'].fillna("").astype(str).tolist()
    y_train = train_df['spam_label'].values
    X_dev_raw = dev_df['comment'].fillna("").astype(str).tolist()
    y_dev = dev_df['spam_label'].values
    X_test_raw = test_df['comment'].fillna("").astype(str).tolist()
    test_ids = test_df['id'].values if 'id' in test_df.columns else test_df['ID'].values

    print(f"⚙️ Đang tải Tokenizer ({HF_MODEL_ID})...")
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)

    train_loader = DataLoader(TransformerDataset(X_train_raw, y_train, tokenizer), batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(TransformerDataset(X_dev_raw, y_dev, tokenizer), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(TransformerDataset(X_test_raw, tokenizer=tokenizer), batch_size=BATCH_SIZE, shuffle=False)

    print(f"🧠 Đang khởi tạo mô hình {HF_MODEL_ID}...")
    model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL_ID, num_labels=4).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * MAX_EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
    scaler = torch.cuda.amp.GradScaler()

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
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            best_f1 = ckpt["best_f1"]
            best_weights = copy.deepcopy(model.state_dict())
            no_improve_epochs = ckpt["no_improve_epochs"]
            print(f"🔄 Đã phát hiện checkpoint! Tự động tiếp tục từ Epoch {start_epoch} (Kỷ lục trước đó: {best_f1*100:.2f}%)...\n")
        except Exception as e:
            print(f"⚠️ Không thể đọc checkpoint ({e}), bắt đầu huấn luyện từ đầu...\n")

    print(f"\n🧠 Bắt đầu huấn luyện FP16 (Epoch {start_epoch}->{MAX_EPOCHS}, Early Stopping Patience: {PATIENCE})...\n")

    try:
        for epoch in range(start_epoch, MAX_EPOCHS + 1):
            t0 = time.time()
            model.train()
            total_loss = 0.0

            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)

                with torch.cuda.amp.autocast():
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss

                scaled_loss = scaler.scale(loss)
                assert isinstance(scaled_loss, torch.Tensor)
                scaled_loss.backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total_loss += loss.item() * len(labels)

            train_loss = total_loss / len(X_train_raw)

            model.eval()
            dev_loss = 0.0
            dev_preds = []
            with torch.no_grad():
                for batch in dev_loader:
                    input_ids = batch["input_ids"].to(DEVICE)
                    attention_mask = batch["attention_mask"].to(DEVICE)
                    labels = batch["labels"].to(DEVICE)
                    with torch.cuda.amp.autocast():
                        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    dev_loss += outputs.loss.item() * len(labels)
                    dev_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())

            dev_loss = dev_loss / len(X_dev_raw)
            dev_f1 = f1_score(y_dev, dev_preds, average='macro')
            sec = time.time() - t0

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
            print(f"   [{now_str}] [Epoch {epoch:02d}/{MAX_EPOCHS:02d}] Train Loss: {train_loss:.4f} | Dev Loss: {dev_loss:.4f} | Dev F1: {dev_f1*100:.2f}% ({sec:.1f}s) {flag}")

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_f1": best_f1,
                "no_improve_epochs": no_improve_epochs
            }, checkpoint_file)

            if no_improve_epochs >= PATIENCE:
                print(f"\n⛔ Early Stopping tại Epoch {epoch}! (Best Dev F1: {best_f1*100:.2f}%).")
                break
    except KeyboardInterrupt:
        print(f"\n\n⚠️ ĐÃ NHẬN TÍN HIỆU DỪNG (Ctrl+C)! Đang lưu lại kỷ lục tốt nhất đã đạt được...")

    if no_improve_epochs >= PATIENCE and checkpoint_file.exists():
        checkpoint_file.unlink()

    if best_weights is not None:
        model.load_state_dict(best_weights)
        torch.save(best_weights, OUT_DIR / "best_model.pt")

    model.eval()
    final_preds = []
    with torch.no_grad():
        for batch in dev_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            with torch.cuda.amp.autocast():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            final_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())

    f1_m = f1_score(y_dev, final_preds, average='macro')
    acc = accuracy_score(y_dev, final_preds)
    prec_m = precision_score(y_dev, final_preds, average='macro')
    rec_m = recall_score(y_dev, final_preds, average='macro')

    print("\n📊 KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP DEV (BEST MODEL):")
    print(f"   • F1-macro : {f1_m * 100:.2f}% ({f1_m:.4f})")
    print(f"   • Accuracy : {acc * 100:.2f}% ({acc:.4f})")
    print(f"   • Precision: {prec_m * 100:.2f}% ({prec_m:.4f})")
    print(f"   • Recall   : {rec_m * 100:.2f}% ({rec_m:.4f})")
    print("\nClassification Report:")
    print(classification_report(y_dev, final_preds, digits=4))

    print("📤 Đang sinh dự đoán trên tập kiểm thử (Test)...")
    test_preds = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            with torch.cuda.amp.autocast():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            test_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())

    sub_df = pd.DataFrame({"ID": test_ids, "spam_label": test_preds})
    sub_filename = "pretuning_mDeBERTa_v3_base.csv"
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

    update_script = BASE_DIR / "src" / "tools" / "update_summary.py"
    if update_script.exists():
        subprocess.run(["python", str(update_script)], check=False)
        print("   ✅ Đã tự động cập nhật bảng tổng kết (results_summary.md)!")

if __name__ == "__main__":
    main()
