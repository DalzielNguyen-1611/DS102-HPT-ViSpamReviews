import os
import re
import json
import copy
import time
import random
import subprocess
from pathlib import Path
import pandas as pd
import numpy as np
import optuna
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

optuna.logging.set_verbosity(optuna.logging.WARNING)

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# 1. Cấu hình đường dẫn và hằng số
BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "dataset"
RES_DIR = BASE_DIR / "results" / "Single models" / "DenyBert"
PRE_DIR = RES_DIR / "pretuning"
OUT_DIR = RES_DIR / "tuning"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "mDeBERTa-v3-base"
HF_MODEL_ID = "microsoft/mdeberta-v3-base"
USE_FAST = False
N_TRIALS = 12
MAX_LEN = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Baseline parameters (đã chạy ở pretuning)
BASELINE_PARAMS = {
    "lr": 2e-5,
    "batch_size": 16,
    "weight_decay": 0.01
}

# 2. Dataset
class TransformerDataset(Dataset):
    def __init__(self, texts, labels=None, tokenizer=None, max_len=MAX_LEN):
        assert tokenizer is not None, "tokenizer must not be None"
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt"
        )
        self.labels = labels

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, index):
        item = {key: val[index] for key, val in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item

def main():
    seed_everything(42)
    print("=" * 65)
    print(f"🚀 [STAGE: HYPERPARAMETER TUNING] BẮT ĐẦU: {MODEL_NAME} ({N_TRIALS} TRIALS)")
    print(f"⚡ Thiết bị sử dụng: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | FP16 AMP: BẬT")
    print(f"🎯 Warm-start Baseline: {BASELINE_PARAMS}")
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

    print(f"⚙️ Đang tải Tokenizer từ Hugging Face ({HF_MODEL_ID})...")
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID, use_fast=USE_FAST)

    train_dataset = TransformerDataset(X_train_raw, y_train, tokenizer)
    dev_dataset = TransformerDataset(X_dev_raw, y_dev, tokenizer)
    test_dataset = TransformerDataset(X_test_raw, tokenizer=tokenizer)

    # 2. Định nghĩa hàm objective Optuna
    def objective(trial):
        seed_everything(42 + trial.number)

        lr = trial.suggest_categorical("lr", [1.5e-5, 2e-5, 3e-5])
        batch_size = trial.suggest_categorical("batch_size", [8, 16])
        weight_decay = trial.suggest_categorical("weight_decay", [0.01, 0.05])

        completed_so_far = len([t for t in trial.study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        trial_num = completed_so_far + 1
        is_baseline = (
            abs(lr - BASELINE_PARAMS["lr"]) < 1e-6 and
            batch_size == BASELINE_PARAMS["batch_size"] and
            abs(weight_decay - BASELINE_PARAMS["weight_decay"]) < 1e-3
        )
        tag = "⭐ [BASELINE ENQUEUED]" if is_baseline else ""
        print(f"\n   🔹 [Trial {trial_num:02d}/{N_TRIALS:02d}] {tag} lr={lr:.1e}, bs={batch_size}, wd={weight_decay}")

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False)

        model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL_ID, num_labels=4).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        trial_epochs = 1000
        total_steps = len(train_loader) * trial_epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

        best_dev_f1 = 0.0
        patience = 7
        no_improve = 0

        scaler = torch.cuda.amp.GradScaler() if DEVICE.type == "cuda" else None

        for epoch in range(1, trial_epochs + 1):
            t0 = time.time()
            model.train()
            total_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)

                if scaler is not None:
                    with torch.cuda.amp.autocast():
                        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                        loss = outputs.loss
                    assert isinstance(loss, torch.Tensor)
                    scaled_loss = scaler.scale(loss)
                    assert isinstance(scaled_loss, torch.Tensor)
                    scaled_loss.backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                    assert isinstance(loss, torch.Tensor)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                scheduler.step()
                total_loss += float(loss.item()) * len(labels)

            train_loss = total_loss / len(X_train_raw)

            # Dev Eval
            model.eval()
            dev_preds = []
            with torch.no_grad():
                for batch in dev_loader:
                    input_ids = batch["input_ids"].to(DEVICE)
                    attention_mask = batch["attention_mask"].to(DEVICE)
                    if scaler is not None:
                        with torch.cuda.amp.autocast():
                            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    else:
                        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    dev_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())

            f1 = f1_score(y_dev, dev_preds, average='macro')
            sec = time.time() - t0

            if f1 > best_dev_f1:
                best_dev_f1 = f1
                no_improve = 0
                flag = f"🔥 [Kỷ lục trial: {f1*100:.2f}%]"
            else:
                no_improve += 1
                flag = f"(Patience: {no_improve}/{patience})"

            now_str = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"      ↳ [{now_str}] [Ep {epoch:03d}] Train Loss: {train_loss:.4f} | Dev F1: {f1*100:.2f}% ({sec:.1f}s) {flag}")

            if no_improve >= patience:
                break

        return best_dev_f1

    def logging_callback(study, trial):
        completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        val = trial.value if trial.value is not None else 0.0
        best_val = study.best_value
        is_best = "🔥 [BEST MỚI]" if val == best_val else ""
        print(f"   👉 [Trial {completed:02d}/{N_TRIALS:02d}] Hoàn thành | Dev F1: {val*100:.2f}% | Best F1: {best_val*100:.2f}% {is_best}")
        if val == best_val:
            with open(OUT_DIR / "best_params.json", "w", encoding="utf-8") as f:
                json.dump(study.best_trial.params, f, indent=4, ensure_ascii=False)

    db_path = OUT_DIR / "optuna_study.db"
    storage_url = f"sqlite:///{db_path.as_posix()}"
    study = optuna.create_study(
        study_name=MODEL_NAME,
        storage=storage_url,
        load_if_exists=True,
        direction="maximize"
    )

    if len(study.trials) == 0:
        print("📌 Đang đưa bộ tham số Baseline vào hàng đợi Trial 1 (study.enqueue_trial)...")
        study.enqueue_trial(BASELINE_PARAMS)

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

    # 4. Huấn luyện lại mô hình tối ưu
    print("\n" + "=" * 65)
    print("🧠 HUẤN LUYỆN LẠI MÔ HÌNH TỐI ƯU (FINAL RE-TRAIN: MAX_EPOCHS=1000, PATIENCE=7)")
    print("=" * 65)

    seed_everything(42)
    batch_size = int(best_params["batch_size"])
    lr = float(best_params["lr"])
    weight_decay = float(best_params["weight_decay"])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    final_model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL_ID, num_labels=4).to(DEVICE)
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=lr, weight_decay=weight_decay)
    max_epochs = 1000
    total_steps = len(train_loader) * max_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    scaler = torch.cuda.amp.GradScaler() if DEVICE.type == "cuda" else None

    best_f1 = -1.0
    best_weights = None
    no_improve_epochs = 0
    patience = 7

    try:
        for epoch in range(1, max_epochs + 1):
            t0 = time.time()
            final_model.train()
            total_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)

                if scaler is not None:
                    with torch.cuda.amp.autocast():
                        outputs = final_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                        loss = outputs.loss
                    assert isinstance(loss, torch.Tensor)
                    scaled_loss = scaler.scale(loss)
                    assert isinstance(scaled_loss, torch.Tensor)
                    scaled_loss.backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(final_model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    outputs = final_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                    assert isinstance(loss, torch.Tensor)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(final_model.parameters(), 1.0)
                    optimizer.step()

                scheduler.step()
                total_loss += float(loss.item()) * len(labels)

            train_loss = total_loss / len(X_train_raw)

            # Dev Eval
            final_model.eval()
            dev_loss = 0.0
            dev_preds = []
            with torch.no_grad():
                for batch in dev_loader:
                    input_ids = batch["input_ids"].to(DEVICE)
                    attention_mask = batch["attention_mask"].to(DEVICE)
                    labels = batch["labels"].to(DEVICE)
                    if scaler is not None:
                        with torch.cuda.amp.autocast():
                            outputs = final_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    else:
                        outputs = final_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    dev_loss += float(outputs.loss.item()) * len(labels)
                    dev_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())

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
    except KeyboardInterrupt:
        print("\n⚠️ Nhận tín hiệu KeyboardInterrupt! Đang lưu lại checkpoint tốt nhất...")

    if best_weights is not None:
        final_model.load_state_dict(best_weights)
        torch.save(best_weights, OUT_DIR / "best_model.pt")

    # Evaluate
    final_model.eval()
    final_preds = []
    with torch.no_grad():
        for batch in dev_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = final_model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                outputs = final_model(input_ids=input_ids, attention_mask=attention_mask)
            final_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())

    f1_m = f1_score(y_dev, final_preds, average='macro')
    acc = accuracy_score(y_dev, final_preds)
    prec_m = precision_score(y_dev, final_preds, average='macro')
    rec_m = recall_score(y_dev, final_preds, average='macro')

    # SAFEGUARD FALLBACK
    pre_metrics_file = PRE_DIR / "metrics.json"
    pre_f1 = 0.0
    if pre_metrics_file.exists():
        try:
            with open(pre_metrics_file, "r", encoding="utf-8") as f:
                pre_f1 = float(json.load(f).get("f1_macro", 0.0))
        except Exception:
            pass

    if f1_m < pre_f1 and (PRE_DIR / "best_model.pt").exists():
        print(f"\n🛡️ [SAFEGUARD KÍCH HOẠT] F1 Tuning ({f1_m*100:.2f}%) thấp hơn Pre-tuning ({pre_f1*100:.2f}%).")
        print("   Tự động khôi phục trọng số Pre-tuning tốt nhất để đảm bảo chất lượng mô hình!")
        pre_model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL_ID, num_labels=4).to(DEVICE)
        pre_model.load_state_dict(torch.load(PRE_DIR / "best_model.pt", map_location=DEVICE))
        pre_model.eval()
        final_preds = []
        with torch.no_grad():
            for batch in dev_loader:
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                outputs = pre_model(input_ids=input_ids, attention_mask=attention_mask)
                final_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())

        f1_m = f1_score(y_dev, final_preds, average='macro')
        acc = accuracy_score(y_dev, final_preds)
        prec_m = precision_score(y_dev, final_preds, average='macro')
        rec_m = recall_score(y_dev, final_preds, average='macro')
        torch.save(pre_model.state_dict(), OUT_DIR / "best_model.pt")
        with open(OUT_DIR / "best_params.json", "w", encoding="utf-8") as f:
            json.dump(BASELINE_PARAMS, f, indent=4, ensure_ascii=False)
        final_model = pre_model

    print(f"\n📊 KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP DEV (BEST TUNED {MODEL_NAME}):")
    print(f"   • F1-macro : {f1_m * 100:.2f}% ({f1_m:.4f})")
    print(f"   • Accuracy : {acc * 100:.2f}% ({acc:.4f})")
    print(f"   • Precision: {prec_m * 100:.2f}% ({prec_m:.4f})")
    print(f"   • Recall   : {rec_m * 100:.2f}% ({rec_m:.4f})")
    print("\nClassification Report:")
    print(classification_report(y_dev, final_preds, digits=4))

    # Test
    print("📤 Đang sinh dự đoán trên tập kiểm thử (Test)...")
    test_preds = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = final_model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                outputs = final_model(input_ids=input_ids, attention_mask=attention_mask)
            test_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())

    sub_df = pd.DataFrame({"ID": test_ids, "spam_label": test_preds})
    sub_filename = "tuning_mDeBERTa_v3_base.csv"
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

    update_script = BASE_DIR / "src" / "tools" / "update_summary.py"
    if update_script.exists():
        subprocess.run(["python", str(update_script)], check=False)
        print("   ✅ Đã tự động cập nhật bảng tổng kết (results_summary.md)!")

if __name__ == "__main__":
    main()
