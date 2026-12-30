"""Bước 4: Tải uitnlp/visobert nội bộ và fine-tune 5-fold trên dataset/folds_15896.csv."""

import os
import re
import gc
import shutil
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "visobert"
HF_CACHE_DIR = ROOT / "models" / ".hf_cache"
os.environ["HF_HOME"] = str(HF_CACHE_DIR)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
from torch.utils.data import Dataset
from huggingface_hub import snapshot_download
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import f1_score, precision_recall_fscore_support

SEED = 42
DATA_DIR = ROOT / "dataset"
RES_DIR = ROOT / "results" / "Feature fusion" / "ViSoBERT_15896"
RES_DIR.mkdir(parents=True, exist_ok=True)
WORD_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def ensure_local_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not (MODEL_DIR / "config.json").exists():
        print(f"Đang tải uitnlp/visobert về thư mục dự án: {MODEL_DIR} ...")
        snapshot_download(
            repo_id="uitnlp/visobert",
            local_dir=str(MODEL_DIR),
        )
        print("Đã tải xong uitnlp/visobert!")
    else:
        print(f"Đã có sẵn uitnlp/visobert tại: {MODEL_DIR}")


def jaccard_pct(a: str, b: str) -> int:
    ta = set(WORD_TOKEN_RE.findall(str(a).lower()))
    tb = set(WORD_TOKEN_RE.findall(str(b).lower()))
    if not ta or not tb:
        return 0
    return int(round(100.0 * len(ta & tb) / len(ta | tb)))


def format_inputs(df: pd.DataFrame) -> list:
    out = []
    for _, r in df.iterrows():
        jp = jaccard_pct(r.get("comment", ""), r.get("description", ""))
        txt = (
            f"Số sao: {r.get('rating', 5)} | Đã bán: {r.get('num_sold', 0)} | "
            f"Số đánh giá: {r.get('num_review', 0)} | Ngành: {r.get('category', '')} | "
            f"Trùng mô tả: {jp}% | Bình luận: {r.get('comment', '')}"
        )
        out.append(txt)
    return out


class TextClsDataset(Dataset):
    def __init__(self, encodings, labels=None):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = labels

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        item = {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits.float()
        w = self.class_weights.to(logits.device)
        loss = nn.CrossEntropyLoss(weight=w)(logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0))}


def run_fold(k: int, full_df: pd.DataFrame, test_df: pd.DataFrame, args):
    out_file = RES_DIR / f"fold_{k}_probs.npz"
    if out_file.exists() and not args.overwrite:
        print(f"[BỎ QUA] Fold {k} đã tồn tại tại {out_file}")
        return

    print(f"\n=== BẮT ĐẦU TRAIN VISOBERT - FOLD {k} ===")
    tr_mask = (full_df["fold"].values != k)
    va_mask = (full_df["fold"].values == k)
    va_idx = np.where(va_mask)[0]

    texts_all = format_inputs(full_df)
    texts_test = format_inputs(test_df)
    y = full_df["spam_label"].values.astype(np.int64)

    counts = np.bincount(y[tr_mask], minlength=4).astype(np.float32)
    raw_w = (len(y[tr_mask]) / np.maximum(counts, 1.0)) ** 0.35
    cw = torch.tensor(raw_w / raw_w.mean(), dtype=torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    enc_tr = tokenizer([texts_all[i] for i in np.where(tr_mask)[0]], truncation=True, padding="max_length", max_length=args.max_len)
    enc_va = tokenizer([texts_all[i] for i in va_idx], truncation=True, padding="max_length", max_length=args.max_len)
    enc_ts = tokenizer(texts_test, truncation=True, padding="max_length", max_length=args.max_len)

    ds_tr = TextClsDataset(enc_tr, y[tr_mask])
    ds_va = TextClsDataset(enc_va, y[va_mask])
    ds_ts = TextClsDataset(enc_ts)

    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), num_labels=4)

    tmp_dir = RES_DIR / f"tmp_fold_{k}"
    t_args = TrainingArguments(
        output_dir=str(tmp_dir),
        bf16=True,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        per_device_eval_batch_size=32,
        learning_rate=args.lr,
        weight_decay=0.02,
        num_train_epochs=args.epochs,
        warmup_steps=150,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        dataloader_num_workers=0,
        report_to="none",
        seed=SEED + k,
    )

    trainer = WeightedTrainer(
        class_weights=cw,
        model=model,
        args=t_args,
        train_dataset=ds_tr,
        eval_dataset=ds_va,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    va_logits = trainer.predict(ds_va).predictions
    ts_logits = trainer.predict(ds_ts).predictions
    va_probs = torch.softmax(torch.tensor(va_logits, dtype=torch.float32), dim=-1).numpy().astype(np.float32)
    ts_probs = torch.softmax(torch.tensor(ts_logits, dtype=torch.float32), dim=-1).numpy().astype(np.float32)

    np.savez(out_file, val_idx=va_idx, val_probs=va_probs, test_probs=ts_probs)
    va_pred = np.argmax(va_probs, axis=1)
    mf1 = f1_score(y[va_mask], va_pred, average="macro", zero_division=0)
    _, _, fc, _ = precision_recall_fscore_support(y[va_mask], va_pred, labels=[0, 1, 2, 3], zero_division=0)
    print(f"[XONG FOLD {k}] Macro-F1 = {mf1:.4f} | F1 từng lớp = {[round(float(x), 4) for x in fc]}")

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()


def assemble_if_complete(full_df: pd.DataFrame, test_df: pd.DataFrame):
    fold_files = [RES_DIR / f"fold_{k}_probs.npz" for k in range(5)]
    if not all(p.exists() for p in fold_files):
        return
    oof_probs = np.zeros((len(full_df), 4), dtype=np.float32)
    test_probs = np.zeros((len(test_df), 4), dtype=np.float32)
    for p in fold_files:
        d = np.load(p)
        oof_probs[d["val_idx"]] = d["val_probs"]
        test_probs += d["test_probs"] / 5.0

    y = full_df["spam_label"].values.astype(np.int64)
    folds = full_df["fold"].values.astype(np.int64)
    np.savez(RES_DIR / "visobert_5fold_probs.npz", oof_probs=oof_probs, test_probs=test_probs, y_true=y, folds=folds)

    oof_pred = np.argmax(oof_probs, axis=1)
    mf1 = f1_score(y, oof_pred, average="macro", zero_division=0)
    _, _, fc, _ = precision_recall_fscore_support(y, oof_pred, labels=[0, 1, 2, 3], zero_division=0)
    print("\n=== TỔNG KẾT VISOBERT 5-FOLD (15,896 MẪU) ===")
    print(f"OOF Macro-F1 tổng thể: {mf1:.4f}")
    print(f"F1 từng lớp (0,1,2,3): {[round(float(x), 4) for x in fc]}")

    sub_pred = np.argmax(test_probs, axis=1).astype(int)
    sub_df = pd.DataFrame({"ID": test_df["id"].values, "spam_label": sub_pred})
    assert len(sub_df) == 3974 and list(sub_df.columns) == ["ID", "spam_label"]
    assert (sub_df["ID"].values == test_df["id"].values).all()
    assert not sub_df["spam_label"].isna().any() and set(sub_df["spam_label"].unique()).issubset({0, 1, 2, 3})
    sub_path = RES_DIR / "sub_visobert_5fold.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"Đã lưu file nộp bài hợp lệ: {sub_path}")


def main():
    parser = argparse.ArgumentParser(description="ViSoBERT 5-Fold Trainer")
    parser.add_argument("--fold", type=int, default=0, help="0..4 chạy 1 fold, -1 chạy tất cả fold còn thiếu")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_len", type=int, default=160)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ensure_local_model()
    full_df = pd.read_csv(DATA_DIR / "folds_15896.csv")
    test_df = pd.read_csv(DATA_DIR / "ds102_test.csv")
    folds_to_run = list(range(5)) if args.fold == -1 else [args.fold]
    for k in folds_to_run:
        run_fold(k, full_df, test_df, args)
    assemble_if_complete(full_df, test_df)


if __name__ == "__main__":
    main()
