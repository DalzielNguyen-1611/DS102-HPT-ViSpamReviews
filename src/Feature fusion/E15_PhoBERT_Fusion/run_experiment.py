"""CLI entrypoint for E15 PhoBERT-Based Model Development & Complementarity Evaluation."""

import argparse
from transformers import AutoTokenizer

from config import CONFIGS, N_FOLDS, HF_MODEL_ID, MAX_LEN, SVD_DIM, ensure_dirs, load_tuned_hparams
from data import load_train_df, get_or_create_folds
from preprocessing import extract_raw_metadata, FoldPreprocessor
from models import PhoBERTFusionClassifier
from train import run_single_fold
from evaluate import aggregate_all
from complementarity import run_complementarity


def dry_run():
    print("=== E15 DRY RUN ===")
    ensure_dirs()
    hparams = load_tuned_hparams()
    print("Tuned hparams:", hparams)
    df = load_train_df()
    print(f"Dataset loaded: {len(df)} rows, cols={df.columns.tolist()}")
    splits = get_or_create_folds(df)
    print(f"Folds ready: {len(splits)} folds")

    tr_idx, va_idx = splits[0]
    texts = df["comment"].fillna("").astype(str).values
    meta_raw = extract_raw_metadata(df)

    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
    sample_enc = tokenizer(texts[tr_idx[:8]].tolist(), truncation=True, padding="max_length", max_length=MAX_LEN)
    print("Tokenization OK, shape:", len(sample_enc["input_ids"]), "x", len(sample_enc["input_ids"][0]))

    prep = FoldPreprocessor(use_meta=True, use_tfidf=True, svd_dim=SVD_DIM)
    m_tr, t_tr = prep.fit_transform(texts[tr_idx[:200]], meta_raw[tr_idx[:200]])
    m_va, t_va = prep.transform(texts[va_idx[:50]], meta_raw[va_idx[:50]])
    print(f"Preprocessing OK: meta={m_tr.shape}, tfidf_svd={t_tr.shape}")

    model = PhoBERTFusionClassifier(HF_MODEL_ID, num_classes=4, meta_dim=3, tfidf_dim=SVD_DIM)
    print(f"Model init OK: {type(model).__name__}")
    print("Dry run PASSED! No training was executed.")


def main():
    parser = argparse.ArgumentParser(description="E15 PhoBERT Fusion CLI")
    parser.add_argument("--dry-run", action="store_true", help="Validate pipeline without training")
    parser.add_argument("--config", choices=["A", "B", "C", "D"], help="Run configuration A/B/C/D")
    parser.add_argument("--fold", type=int, choices=range(1, N_FOLDS + 1), help="Run specific fold 1-5")
    parser.add_argument("--all", action="store_true", help="Run all 20 runs sequentially")
    parser.add_argument("--aggregate", action="store_true", help="Aggregate OOF metrics & complementarity")
    parser.add_argument("--force", action="store_true", help="Overwrite completed folds")
    args = parser.parse_args()

    ensure_dirs()
    if args.dry_run:
        dry_run()
        return

    if args.aggregate:
        aggregate_all()
        run_complementarity()
        return

    df = load_train_df()
    splits = get_or_create_folds(df)

    if args.all:
        for code in ["A", "B", "C", "D"]:
            for fold_id in range(1, N_FOLDS + 1):
                tr_idx, va_idx = splits[fold_id - 1]
                run_single_fold(CONFIGS[code], fold_id, df, tr_idx, va_idx, force=args.force)
        aggregate_all()
        run_complementarity()
    elif args.config:
        folds_to_run = [args.fold] if args.fold else list(range(1, N_FOLDS + 1))
        for fold_id in folds_to_run:
            tr_idx, va_idx = splits[fold_id - 1]
            run_single_fold(CONFIGS[args.config], fold_id, df, tr_idx, va_idx, force=args.force)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
