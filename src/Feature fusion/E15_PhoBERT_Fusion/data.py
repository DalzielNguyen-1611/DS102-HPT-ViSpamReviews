"""Data loading and deterministic 5-fold StratifiedKFold split management for E15."""

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import Dataset
import torch

from config import DATA_PATH, RES_DIR, SEED, N_FOLDS


def load_train_df() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    required = {"comment", "rating", "num_sold", "num_review", "spam_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def get_or_create_folds(df: pd.DataFrame) -> list:
    folds_file = RES_DIR / "folds" / "folds_5_skf.json"
    folds_file.parent.mkdir(parents=True, exist_ok=True)
    if folds_file.exists():
        with open(folds_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [(np.array(item["train_idx"]), np.array(item["val_idx"])) for item in data]

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    y = df["spam_label"].values
    splits = []
    to_save = []
    for fold_id, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(df)), y), 1):
        splits.append((tr_idx, va_idx))
        to_save.append({
            "fold": fold_id,
            "train_idx": tr_idx.tolist(),
            "val_idx": va_idx.tolist(),
            "val_class_counts": {str(k): int(v) for k, v in pd.Series(y[va_idx]).value_counts().sort_index().items()},
        })
    with open(folds_file, "w", encoding="utf-8") as f:
        json.dump(to_save, f, indent=2, ensure_ascii=False)
    return splits


def get_inner_split(y_outer_train: np.ndarray, val_size: float = 0.15):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=SEED)
    in_tr, in_va = next(sss.split(np.zeros(len(y_outer_train)), y_outer_train))
    return in_tr, in_va


class PhoBERTFusionDataset(Dataset):
    def __init__(self, encodings, labels=None, meta_feats=None, tfidf_feats=None):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = labels
        self.meta_feats = meta_feats
        self.tfidf_feats = tfidf_feats

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        item = {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.meta_feats is not None:
            item["meta_feats"] = torch.tensor(self.meta_feats[idx], dtype=torch.float32)
        if self.tfidf_feats is not None:
            item["tfidf_feats"] = torch.tensor(self.tfidf_feats[idx], dtype=torch.float32)
        return item
