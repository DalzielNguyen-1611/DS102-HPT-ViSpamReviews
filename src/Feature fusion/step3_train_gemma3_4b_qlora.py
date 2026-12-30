"""Bước 3: Tải google/gemma-3-4b-it nội bộ và fine-tune 4-bit QLoRA trên 5-fold cố định (tối ưu 8GB VRAM)."""

import os
import re
import gc
import shutil
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "gemma-3-4b-it"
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
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import f1_score, precision_recall_fscore_support

SEED = 42
DATA_DIR = ROOT / "dataset"
RES_DIR = ROOT / "results" / "Feature fusion" / "Gemma3_4B_QLoRA"
RES_DIR.mkdir(parents=True, exist_ok=True)
WORD_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def ensure_local_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not (MODEL_DIR / "config.json").exists():
        print(f"Đang tải google/gemma-3-4b-it về thư mục dự án: {MODEL_DIR} ...")
        snapshot_download(
            repo_id="google/gemma-3-4b-it",
            local_dir=str(MODEL_DIR),
            local_dir_use_symlinks=False,
        )
        print("Đã tải xong google/gemma-3-4b-it!")
    else:
        print(f"Đã có sẵn google/gemma-3-4b-it tại: {MODEL_DIR}")

    gi_path = ROOT / ".gitignore"
    if gi_path.exists():
        txt = gi_path.read_text(encoding="utf-8")
        if "models/" not in txt:
            with open(gi_path, "a", encoding="utf-8") as f:
                f.write("\nmodels/\n")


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

    print(f"\n=== BẮT ĐẦU TRAIN GEMMA-3-4B-IT QLORA - FOLD {k} ===")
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
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    enc_tr = tokenizer([texts_all[i] for i in np.where(tr_mask)[0]], truncation=True, padding="max_length", max_length=args.max_len)
    enc_va = tokenizer([texts_all[i] for i in va_idx], truncation=True, padding="max_length", max_length=args.max_len)
    enc_ts = tokenizer(texts_test, truncation=True, padding="max_length", max_length=args.max_len)

    ds_tr = TextClsDataset(enc_tr, y[tr_mask])
    ds_va = TextClsDataset(enc_va, y[va_mask])
    ds_ts = TextClsDataset(enc_ts)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
        num_labels=4,
        quantization_config=bnb_config,
        device_map={"": 0},
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=["score"],
    )
    model = get_peft_model(model, lora_cfg)

    tmp_dir = RES_DIR / f"tmp_fold_{k}"
    t_args = TrainingArguments(
        output_dir=str(tmp_dir),
        bf16=True,
        optim="paged_adamw_8bit",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        per_device_eval_batch_size=16,
        learning_rate=args.lr,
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
        gradient_checkpointing=True,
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
    np.savez(RES_DIR / "gemma3_4b_5fold_probs.npz", oof_probs=oof_probs, test_probs=test_probs, y_true=y, folds=folds)

    oof_pred = np.argmax(oof_probs, axis=1)
    mf1 = f1_score(y, oof_pred, average="macro", zero_division=0)
    _, _, fc, _ = precision_recall_fscore_support(y, oof_pred, labels=[0, 1, 2, 3], zero_division=0)
    print("\n=== TỔNG KẾT GEMMA-3-4B-IT QLORA 5-FOLD (15,896 MẪU) ===")
    print(f"OOF Macro-F1 tổng thể: {mf1:.4f}")
    print(f"F1 từng lớp (0,1,2,3): {[round(float(x), 4) for x in fc]}")

    sub_pred = np.argmax(test_probs, axis=1).astype(int)
    sub_df = pd.DataFrame({"ID": test_df["id"].values, "spam_label": sub_pred})
    assert len(sub_df) == 3974 and list(sub_df.columns) == ["ID", "spam_label"]
    assert (sub_df["ID"].values == test_df["id"].values).all()
    assert not sub_df["spam_label"].isna().any() and set(sub_df["spam_label"].unique()).issubset({0, 1, 2, 3})
    sub_path = RES_DIR / "sub_gemma3_4b_5fold.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"Đã lưu file nộp bài hợp lệ: {sub_path}")


def main():
    parser = argparse.ArgumentParser(description="Gemma-3-4B-IT QLoRA 5-Fold Trainer")
    parser.add_argument("--fold", type=int, default=0, help="0..4 chạy 1 fold, -1 chạy tất cả fold còn thiếu")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_len", type=int, default=256)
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
