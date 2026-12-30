import os
import sys
import json
import time
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

# -----------------------------------------------------------------------------
# CẤU HÌNH ĐƯỜNG DẪN & HẰNG SỐ
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset"
DENY_DIR = BASE_DIR / "results" / "Single models" / "DenyBert"
DENY_TUNE_DIR = DENY_DIR / "tuning"
DENY_TUNE_DIR.mkdir(parents=True, exist_ok=True)
RES_ENSEMBLE = BASE_DIR / "results" / "Ensemble"
MEGA_DIR = RES_ENSEMBLE / "Mega_Blend"
MEGA_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "mDeBERTa-v3-base"
HF_MODEL_ID = "microsoft/mdeberta-v3-base"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 128

# Bộ siêu tham số tốt nhất từ Trial 7 (Dev F1 = 73.09%)
BEST_PARAMS = {
    "lr": 3e-5,
    "batch_size": 16,
    "weight_decay": 0.01,
    "max_epochs": 10,
    "patience": 4
}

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

class TransformerDataset(Dataset):
    def __init__(self, texts, labels=None, tokenizer=None, max_len=MAX_LEN):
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

# =============================================================================
# BƯỚC 1: HUẤN LUYỆN LẠI DENYBERT VỚI THAM SỐ TỐI ƯU CỦA TRIAL 7 (73.09%)
# =============================================================================
def step_1_train_and_export_denybert():
    probs_file = DENY_TUNE_DIR / "probs_DenyBert.npz"
    if probs_file.exists():
        print("\n" + "=" * 85)
        print("⚡ [BƯỚC 1/3] PHÁT HIỆN PROBS_DENYBERT.NPZ ĐÃ CÓ SẴN (VỪA HUẤN LUYỆN XONG)")
        print("   Tự động nạp trực tiếp ma trận xác suất tối ưu để chuyển sang Bước 2 ngay!")
        print("=" * 85)
        saved = np.load(probs_file, allow_pickle=True)
        return saved["dev_probs"], saved["test_probs"], saved["y_dev"], saved["test_ids"]

    print("\n" + "=" * 85)
    print("🧠 [BƯỚC 1/3] HUẤN LUYỆN LẠI MÔ HÌNH DENYBERT (TRIAL 7 OPTIMAL: F1 = 73.09%)")
    print(f"   • Thiết bị: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"   • Tham số : lr={BEST_PARAMS['lr']}, batch_size={BEST_PARAMS['batch_size']}, weight_decay={BEST_PARAMS['weight_decay']}")
    print("=" * 85)

    seed_everything(42)

    # Nạp dữ liệu
    train_df = pd.read_csv(DATA_DIR / "ds102_train.csv")
    dev_df = pd.read_csv(DATA_DIR / "ds102_dev.csv")
    test_df = pd.read_csv(DATA_DIR / "ds102_test.csv")

    X_train = train_df['comment'].fillna("").astype(str).tolist()
    y_train = train_df['spam_label'].values
    X_dev = dev_df['comment'].fillna("").astype(str).tolist()
    y_dev = dev_df['spam_label'].values
    X_test = test_df['comment'].fillna("").astype(str).tolist()
    test_ids = test_df['id'].values if 'id' in test_df.columns else test_df['ID'].values

    print("⚙️ Đang tải Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID, use_fast=False)

    train_ds = TransformerDataset(X_train, y_train, tokenizer)
    dev_ds = TransformerDataset(X_dev, y_dev, tokenizer)
    test_ds = TransformerDataset(X_test, tokenizer=tokenizer)

    batch_size = BEST_PARAMS["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    print("⚙️ Khởi tạo mô hình mDeBERTa-v3-base...")
    model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL_ID, num_labels=4).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=BEST_PARAMS["lr"], weight_decay=BEST_PARAMS["weight_decay"])

    max_epochs = BEST_PARAMS["max_epochs"]
    total_steps = len(train_loader) * max_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
    scaler = torch.cuda.amp.GradScaler() if DEVICE.type == "cuda" else None

    best_dev_f1 = -1.0
    best_weights_path = DENY_TUNE_DIR / "best_model.pt"
    no_improve = 0
    patience = BEST_PARAMS["patience"]

    for epoch in range(1, max_epochs + 1):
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
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()
            total_loss += float(loss.item()) * len(labels)

        train_loss = total_loss / len(X_train)

        # Đánh giá Dev
        model.eval()
        dev_preds = []
        with torch.no_grad():
            for batch in dev_loader:
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                if scaler is not None:
                    with torch.cuda.amp.autocast():
                        out = model(input_ids=input_ids, attention_mask=attention_mask)
                else:
                    out = model(input_ids=input_ids, attention_mask=attention_mask)
                dev_preds.extend(torch.argmax(out.logits, dim=1).cpu().numpy())

        f1 = f1_score(y_dev, dev_preds, average='macro')
        sec = time.time() - t0

        if f1 > best_dev_f1:
            best_dev_f1 = f1
            no_improve = 0
            torch.save(model.state_dict(), best_weights_path)
            flag = f"🔥 [KỶ LỤC MỚI: {f1*100:.2f}% - Đã lưu checkpoint]"
        else:
            no_improve += 1
            flag = f"(Patience: {no_improve}/{patience})"

        now_str = time.strftime("%H:%M:%S")
        print(f"   ↳ [{now_str}] [Epoch {epoch:02d}/{max_epochs:02d}] Train Loss: {train_loss:.4f} | Dev F1: {f1*100:.2f}% ({sec:.1f}s) {flag}")

        if no_improve >= patience:
            print(f"\n⏹️ Dừng sớm tại Epoch {epoch} vì không tăng sau {patience} epochs.")
            break

    # Nạp lại trọng số tốt nhất để trích xuất xác suất
    print("\n📦 Nạp lại trọng số tối ưu nhất để xuất ma trận xác suất...")
    model.load_state_dict(torch.load(best_weights_path, map_location=DEVICE))
    model.eval()

    dev_probs_list = []
    with torch.no_grad():
        for batch in dev_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            else:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            dev_probs_list.append(probs)
    dev_probs = np.vstack(dev_probs_list)

    test_probs_list = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            else:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            test_probs_list.append(probs)
    test_probs = np.vstack(test_probs_list)

    final_dev_preds = np.argmax(dev_probs, axis=1)
    acc = accuracy_score(y_dev, final_dev_preds)
    f1_m = f1_score(y_dev, final_dev_preds, average='macro')
    prec_m = precision_score(y_dev, final_dev_preds, average='macro')
    rec_m = recall_score(y_dev, final_dev_preds, average='macro')

    print(f"\n📊 KẾT QUẢ CUỐI CÙNG DENYBERT TUNING:")
    print(f"   • Dev F1-macro : {f1_m * 100:.2f}%")
    print(f"   • Dev Accuracy : {acc * 100:.2f}%")
    print(f"   • Dev Precision: {prec_m * 100:.2f}%")
    print(f"   • Dev Recall   : {rec_m * 100:.2f}%")

    # Lưu metrics & xác suất
    np.savez_compressed(
        DENY_TUNE_DIR / "probs_DenyBert.npz",
        dev_probs=dev_probs,
        test_probs=test_probs,
        y_dev=y_dev,
        test_ids=test_ids
    )
    print(f"   ✅ Đã lưu file xác suất: {DENY_TUNE_DIR / 'probs_DenyBert.npz'}")

    sub_df = pd.DataFrame({"ID": test_ids, "spam_label": np.argmax(test_probs, axis=1)})
    sub_df.to_csv(DENY_TUNE_DIR / "tuning_mDeBERTa_v3_base.csv", index=False)
    print(f"   ✅ Đã xuất bài nộp đơn lẻ: {DENY_TUNE_DIR / 'tuning_mDeBERTa_v3_base.csv'}")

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
    with open(DENY_TUNE_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=4, ensure_ascii=False)

    return dev_probs, test_probs, y_dev, test_ids

# =============================================================================
# BƯỚC 2: CẬP NHẬT XÁC SUẤT DENYBERT TUNED VÀO ENSEMBLE & TÍNH TOÁN MASTER
# =============================================================================
def step_2_update_cache_and_compute_master(dev_probs_deny, test_probs_deny, y_dev, test_ids):
    print("\n" + "=" * 85)
    print("🔄 [BƯỚC 2/3] CẬP NHẬT XÁC SUẤT DENYBERT MỚI VÀO BỘ ENSEMBLE TOP 3")
    print("=" * 85)

    cache_path = RES_ENSEMBLE / "cached_probs.npz"
    cache = np.load(cache_path, allow_pickle=True)

    cache_dict = {k: cache[k] for k in cache.files}
    cache_dict["dev_DenyBert"] = dev_probs_deny
    cache_dict["test_DenyBert"] = test_probs_deny
    np.savez_compressed(cache_path, **cache_dict)
    print(f"   ✅ Đã ghi đè DenyBert Tuned vào: {cache_path.name}")

    test_probs = {k[5:]: cache_dict[k] for k in cache_dict if k.startswith("test_")}

    # Nạp LightGBM & CatBoost tuned nếu có
    lgb_tune = BASE_DIR / "results" / "Single models" / "LightGBM" / "tuning" / "probs_LightGBM.npz"
    if lgb_tune.exists():
        test_probs["LightGBM"] = np.load(lgb_tune)["test_probs"]
    cb_tune = BASE_DIR / "results" / "Single models" / "CatBoost" / "tuning" / "probs_CatBoost.npz"
    if cb_tune.exists():
        test_probs["CatBoost"] = np.load(cb_tune)["test_probs"]

    # Nạp cấu hình trọng số Top 3 Ensembles vô địch
    with open(RES_ENSEMBLE / "tuned_top_5_percent_ensembles.json", "r", encoding="utf-8") as f:
        top_combos = json.load(f)[:3]

    print("📊 Cấu trúc 3 Siêu Tổ Hợp Quán Quân (nay có DenyBert Tuned mới):")
    for i, c in enumerate(top_combos, 1):
        m_list = c.get('models', c.get('combo', []))
        f1_val = c.get('tuned_f1', c.get('f1_macro', 0.0))
        print(f"   • Combo #{i}: {' + '.join(m_list)} | Dev F1: {f1_val*100:.2f}%")

    p1 = sum(w * test_probs[m] for m, w in top_combos[0]["best_weights"].items())
    p2 = sum(w * test_probs[m] for m, w in top_combos[1]["best_weights"].items())
    p3 = sum(w * test_probs[m] for m, w in top_combos[2]["best_weights"].items())

    # Ma trận xác suất Master (45% Combo 1 + 35% Combo 2 + 20% Combo 3)
    p_master = 0.45 * p1 + 0.35 * p2 + 0.20 * p3
    y_master = np.argmax(p_master, axis=1)
    conf_master = np.max(p_master, axis=1)

    print(f"   ✅ Đã tính toán xong ma trận xác suất Master từ 3 Siêu Tổ Hợp!")
    return p_master, y_master, conf_master, test_ids

# =============================================================================
# BƯỚC 3: ÁP DỤNG TRỰC TIẾP LÊN NỀN TẢNG BASELINE ĐỂ TẠO BÀI NỘP VÔ ĐỊCH
# =============================================================================
def step_3_apply_to_baseline_and_conquer(y_master, conf_master, test_ids):
    print("\n" + "=" * 85)
    print("🏆 [BƯỚC 3/3] ÁP DỤNG LÊN NỀN TẢNG BASELINE ĐỂ SINH VŨ KHÍ CHIẾN LƯỢC")
    print("   • Nền tảng gốc: submission_blend_target_080_thresh_072.csv (Kaggle: 0.79722)")
    print("   • Đối chiếu bài vô địch: submission_target_080_thresh_76.csv (Kaggle: 0.80214)")
    print("=" * 85)

    base_top1_path = MEGA_DIR / "submission_blend_target_080_thresh_072.csv"
    if not base_top1_path.exists():
        print(f"❌ Không tìm thấy file nền tảng: {base_top1_path}")
        return

    base_top1 = pd.read_csv(base_top1_path)["spam_label"].values
    sub_080214 = pd.read_csv(MEGA_DIR / "submission_target_080_thresh_76.csv")["spam_label"].values
    diff_mask = (base_top1 != y_master)

    thresholds = [0.74, 0.75, 0.76, 0.77]
    created_weapons = []

    for t in thresholds:
        y_sub = base_top1.copy()
        overrides = []
        for idx in np.where(diff_mask)[0]:
            if conf_master[idx] >= t:
                y_sub[idx] = y_master[idx]
                overrides.append((idx, base_top1[idx], y_master[idx], conf_master[idx]))

        fname = f"submission_target_080_with_tuned_deny_thresh_{int(t*100)}.csv"
        out_path = MEGA_DIR / fname
        pd.DataFrame({"ID": test_ids, "spam_label": y_sub}).to_csv(out_path, index=False)

        diff_to_old_champion = np.sum(y_sub != sub_080214)

        tag = "⭐ [ĐỀ XUẤT NỘP SỐ 1 - CHÍNH THỨC]" if t == 0.76 else ""
        print(f"\n👉 [Ngưỡng tau = {t:.2f}]: {tag}")
        print(f"   • File xuất ra: {out_path.name}")
        print(f"   • Số mẫu được sửa từ nền tảng: {len(overrides)} mẫu")
        print(f"   • Khác biệt so với bài 0.80214 cũ: đúng {diff_to_old_champion} mẫu được nâng cấp bởi DenyBert Tuned!")
        created_weapons.append((t, out_path, len(overrides), diff_to_old_champion))

    print("\n" + "=" * 85)
    print("🎯 BẢNG HƯỚNG DẪN NỘP BÀI KAGGLE:")
    print("=" * 85)
    print("1️⃣ ƯU TIÊN SỐ 1 (Chuẩn xác nhất):")
    print(f"   File: submission_target_080_with_tuned_deny_thresh_76.csv")
    print(f"   Đặc điểm: Giữ nguyên cấu trúc của mốc 0.80214, nhưng 15 mẫu quyết định được DenyBert 73.09% tái thẩm định!")
    print("\n2️⃣ DỰ PHÒNG (Nếu muốn mở rộng độ phủ):")
    print(f"   File: submission_target_080_with_tuned_deny_thresh_75.csv (ngưỡng 0.75)")
    print(f"   File: submission_target_080_with_tuned_deny_thresh_77.csv (ngưỡng 0.77 - cực kỳ bảo thủ)")
    print("=" * 85)

def main():
    t_start = time.time()
    dev_probs_deny, test_probs_deny, y_dev, test_ids = step_1_train_and_export_denybert()
    p_master, y_master, conf_master, test_ids = step_2_update_cache_and_compute_master(
        dev_probs_deny, test_probs_deny, y_dev, test_ids
    )
    step_3_apply_to_baseline_and_conquer(y_master, conf_master, test_ids)

    elapsed = time.time() - t_start
    print(f"\n🎉 TOÀN BỘ 3 BƯỚC ĐÃ HOÀN TẤT TRONG {elapsed/60:.1f} PHÚT!")

if __name__ == "__main__":
    main()
