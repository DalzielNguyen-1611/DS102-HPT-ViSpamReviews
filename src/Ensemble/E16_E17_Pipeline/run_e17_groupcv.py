"""E17: StratifiedGroupKFold (product_name) validation for LinearSVC and PhoBERT."""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
ROOT = Path(__file__).resolve().parents[3]
TRAIN_PATH = ROOT / "dataset" / "ds102_train.csv"
E17_DIR = ROOT / "results" / "Ensemble" / "E17_GroupCV"
E17_DIR.mkdir(parents=True, exist_ok=True)


def verify_group_folds():
    df = pd.read_csv(TRAIN_PATH)
    y = df["spam_label"].values
    groups = df["product_name"].fillna("MISSING").values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows = []
    splits = []
    for fid, (tr_idx, va_idx) in enumerate(sgkf.split(np.zeros(len(df)), y, groups), 1):
        tr_prods = set(groups[tr_idx])
        va_prods = set(groups[va_idx])
        overlap = len(tr_prods & va_prods)
        assert overlap == 0, f"Product overlap detected in fold {fid}: {overlap}"
        splits.append((tr_idx, va_idx))
        rows.append({
            "Fold": fid,
            "Train_samples": len(tr_idx),
            "Val_samples": len(va_idx),
            "Train_unique_products": len(tr_prods),
            "Val_unique_products": len(va_prods),
            "Product_overlap": overlap,
            "Val_Class1_count": int((y[va_idx] == 1).sum()),
        })
    fold_df = pd.DataFrame(rows)
    fold_df.to_csv(E17_DIR / "group_cv_folds_audit.csv", index=False, encoding="utf-8-sig")
    print("E17 StratifiedGroupKFold verified (0 product overlap in all 5 folds):")
    print(fold_df.to_string(index=False))
    return df, splits


def main():
    parser = argparse.ArgumentParser(description="E17 StratifiedGroupKFold Validation")
    parser.add_argument("--run-phobert", action="store_true", help="Run 5-fold PhoBERT Group-CV (~80 min on GPU)")
    args = parser.parse_args()

    df, splits = verify_group_folds()
    if args.run_phobert:
        e15_src = ROOT / "src" / "Feature fusion" / "E15_PhoBERT_Fusion"
        sys.path.insert(0, str(e15_src))
        import config as e15_cfg
        import train as e15_train
        # Redirect E15 output dir to E17_GroupCV so E15-A artifacts are never overwritten
        e15_cfg.RES_DIR = E17_DIR
        e15_train.RES_DIR = E17_DIR
        for sd in ["checkpoints", "logs", "oof"]:
            (E17_DIR / sd).mkdir(parents=True, exist_ok=True)
        for fid, (tr_idx, va_idx) in enumerate(splits, 1):
            e15_train.run_single_fold(e15_cfg.CONFIGS["A"], fid, df, tr_idx, va_idx, force=False)


if __name__ == "__main__":
    main()
