"""Training and OOF inference for a single (config, fold) of E15."""

import json
import time
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score

from config import (
    SEED, NUM_CLASSES, HF_MODEL_ID, MAX_LEN, SVD_DIM,
    MAX_EPOCHS, EARLY_STOPPING_PATIENCE, WARMUP_RATIO, GRAD_CLIP,
    RES_DIR, load_tuned_hparams,
)
from data import get_inner_split, PhoBERTFusionDataset
from preprocessing import extract_raw_metadata, FoldPreprocessor
from models import PhoBERTFusionClassifier


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_loader(model, loader, device):
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            meta = batch.get("meta_feats")
            tfidf = batch.get("tfidf_feats")
            if meta is not None:
                meta = meta.to(device)
            if tfidf is not None:
                tfidf = tfidf.to(device)
            logits = model(input_ids, attention_mask, meta, tfidf)
            all_logits.append(logits.cpu().numpy())
            if "labels" in batch:
                all_labels.append(batch["labels"].numpy())
    logits_np = np.concatenate(all_logits, axis=0)
    probs_np = torch.softmax(torch.tensor(logits_np), dim=-1).numpy()
    preds_np = np.argmax(probs_np, axis=1)
    labels_np = np.concatenate(all_labels, axis=0) if all_labels else None
    return logits_np, probs_np, preds_np, labels_np


def run_single_fold(exp_cfg, fold_id: int, df: pd.DataFrame, tr_idx: np.ndarray, va_idx: np.ndarray, force: bool = False):
    oof_file = RES_DIR / "oof" / f"oof_{exp_cfg.code}_fold{fold_id}.npz"
    if oof_file.exists() and not force:
        print(f"[SKIP] {exp_cfg.name} Fold {fold_id} da hoan thanh tai {oof_file}")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("Khong tim thay GPU CUDA. E15 yeu cau GPU de fine-tune PhoBERT.")
    device = torch.device("cuda")
    set_seed(SEED + fold_id)
    hparams = load_tuned_hparams()
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)

    texts = df["comment"].fillna("").astype(str).values
    y = df["spam_label"].values
    meta_raw = extract_raw_metadata(df)

    # Inner split strictly inside outer training fold for early stopping
    in_tr_rel, in_va_rel = get_inner_split(y[tr_idx], val_size=0.15)
    in_tr_idx = tr_idx[in_tr_rel]
    in_va_idx = tr_idx[in_va_rel]

    in_prep = FoldPreprocessor(exp_cfg.use_meta, exp_cfg.use_tfidf, svd_dim=SVD_DIM)
    in_meta_tr, in_tfidf_tr = in_prep.fit_transform(texts[in_tr_idx], meta_raw[in_tr_idx])
    in_meta_va, in_tfidf_va = in_prep.transform(texts[in_va_idx], meta_raw[in_va_idx])

    enc_in_tr = tokenizer(texts[in_tr_idx].tolist(), truncation=True, padding="max_length", max_length=MAX_LEN)
    enc_in_va = tokenizer(texts[in_va_idx].tolist(), truncation=True, padding="max_length", max_length=MAX_LEN)

    ds_in_tr = PhoBERTFusionDataset(enc_in_tr, y[in_tr_idx], in_meta_tr, in_tfidf_tr)
    ds_in_va = PhoBERTFusionDataset(enc_in_va, y[in_va_idx], in_meta_va, in_tfidf_va)

    bs = hparams["batch_size"]
    dl_in_tr = DataLoader(ds_in_tr, batch_size=bs, shuffle=True, num_workers=0)
    dl_in_va = DataLoader(ds_in_va, batch_size=bs * 2, shuffle=False, num_workers=0)

    meta_dim = 3 if exp_cfg.use_meta else 0
    tfidf_dim = SVD_DIM if exp_cfg.use_tfidf else 0
    model = PhoBERTFusionClassifier(HF_MODEL_ID, NUM_CLASSES, meta_dim, tfidf_dim).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=hparams["lr"], weight_decay=hparams["weight_decay"])
    total_steps = len(dl_in_tr) * MAX_EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * WARMUP_RATIO), total_steps)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    ckpt_path = RES_DIR / "checkpoints" / f"best_{exp_cfg.code}_fold{fold_id}.pt"
    t0 = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch in dl_in_tr:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            meta = batch.get("meta_feats")
            tfidf = batch.get("tfidf_feats")
            if meta is not None:
                meta = meta.to(device)
            if tfidf is not None:
                tfidf = tfidf.to(device)

            with torch.amp.autocast("cuda"):
                logits = model(input_ids, attention_mask, meta, tfidf)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        _, _, in_preds, in_labels = evaluate_loader(model, dl_in_va, device)
        in_f1 = f1_score(in_labels, in_preds, average="macro", zero_division=0)
        print(f"[{exp_cfg.code} Fold {fold_id}] Epoch {epoch:02d} | Inner-Val Macro-F1: {in_f1:.4f}")
        if in_f1 > best_f1:
            best_f1 = in_f1
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= EARLY_STOPPING_PATIENCE:
                break

    elapsed = time.time() - t0
    # Outer validation inference using best inner checkpoint & inner-fitted preprocessor
    out_meta_va, out_tfidf_va = in_prep.transform(texts[va_idx], meta_raw[va_idx])
    enc_out_va = tokenizer(texts[va_idx].tolist(), truncation=True, padding="max_length", max_length=MAX_LEN)
    ds_out_va = PhoBERTFusionDataset(enc_out_va, y[va_idx], out_meta_va, out_tfidf_va)
    dl_out_va = DataLoader(ds_out_va, batch_size=bs * 2, shuffle=False, num_workers=0)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    logits_va, probs_va, preds_va, labels_va = evaluate_loader(model, dl_out_va, device)

    np.savez(
        oof_file,
        row_idx=va_idx,
        y_true=labels_va,
        y_pred=preds_va,
        logits=logits_va,
        probs=probs_va,
        fold=np.full(len(va_idx), fold_id, dtype=int),
    )

    fold_metric = {
        "Cau_hinh": exp_cfg.code,
        "Fold": fold_id,
        "Best_Epoch": best_epoch,
        "Train_Time_Sec": round(elapsed, 2),
        "Outer_Macro_F1": round(float(f1_score(labels_va, preds_va, average="macro", zero_division=0)), 4),
        "Outer_Accuracy": round(float(accuracy_score(labels_va, preds_va)), 4),
    }
    log_path = RES_DIR / "logs" / f"log_{exp_cfg.code}_fold{fold_id}.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(fold_metric, f, indent=2, ensure_ascii=False)
    print(f"[DONE] {exp_cfg.code} Fold {fold_id} | Outer Macro-F1: {fold_metric['Outer_Macro_F1']:.4f} | Time: {elapsed:.1f}s")
