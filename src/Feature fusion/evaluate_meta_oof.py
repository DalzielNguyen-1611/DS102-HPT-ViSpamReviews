"""Evaluate the four stack candidates on the locked folds using cached base predictions."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

import step4_final_stack_and_blend as stack


def evaluate_candidates(features, oof, y, folds):
    """Fit each meta candidate on four folds and predict the remaining fold."""
    predictions = np.full((len(stack.META_NAMES), len(y), len(stack.CLASSES)), np.nan)
    for fold in stack.LOCKED_FOLDS:
        held_out = folds == fold
        start = perf_counter()
        print(f"Fitting meta learners for fold {fold + 1}/5 ...", flush=True)
        predictions[:, held_out] = stack.meta_predictions(
            features, oof, y, folds, ~held_out, held_out
        )
        print(f"Scored {held_out.sum()} held-out reviews in {perf_counter() - start:.1f}s.", flush=True)
    if not np.isfinite(predictions).all():
        raise ValueError("Missing or non-finite OOF predictions.")
    return predictions


def score_models(model_probabilities, y, folds):
    summary, per_fold = [], []
    for level, name, probs in model_probabilities:
        labels = probs.argmax(axis=1)
        scores = []
        for fold in stack.LOCKED_FOLDS:
            mask = folds == fold
            class_f1 = stack.f1_scores(y[mask], labels[mask])
            scores.append(class_f1.mean())
            per_fold.append({
                "level": level, "model": name, "fold": fold, "n_reviews": mask.sum(),
                "macro_f1": scores[-1],
                **{f"f1_class_{c}": class_f1[c] for c in stack.CLASSES},
            })
        pooled = stack.f1_scores(y, labels)
        summary.append({
            "level": level, "model": name,
            "macro_f1_fold_mean": np.mean(scores),
            "macro_f1_fold_sd": np.std(scores, ddof=1),
            "macro_f1_pooled": pooled.mean(),
            **{f"f1_class_{c}_pooled": pooled[c] for c in stack.CLASSES},
        })
    return pd.DataFrame(summary), pd.DataFrame(per_fold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=stack.OUTPUT / "meta_oof_evaluation")
    output_dir = parser.parse_args().output_dir
    print("Loading cached predictions and building the original stack features ...", flush=True)
    train, test, _, y, folds, oof, test_probs = stack.read_inputs()
    # The original features use unlabeled corpus statistics across all splits.
    # Only labeled rows enter the meta fits and the held-out predictions.
    features = stack.make_features(train, test, oof, test_probs)[:len(y)]
    meta_oof = evaluate_candidates(features, oof, y, folds)
    model_probabilities = [
        ("base", name, oof[:, index]) for index, name in enumerate(stack.BASE_MODELS)
    ]
    model_probabilities.extend(
        ("meta", name, probs) for name, probs in zip(stack.META_NAMES, meta_oof)
    )
    summary, per_fold = score_models(model_probabilities, y, folds)

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        staging = Path(temp)
        summary.to_csv(staging / "oof_summary.csv", index=False, encoding="utf-8-sig")
        per_fold.to_csv(staging / "oof_by_fold.csv", index=False, encoding="utf-8-sig")
        np.savez_compressed(
            staging / "meta_oof_probs.npz", model_names=stack.META_NAMES,
            oof_probs=meta_oof, y_true=y, folds=folds, classes=stack.CLASSES,
        )
        for artifact in staging.iterdir():
            artifact.replace(output_dir / artifact.name)
    print(summary.round(5).to_string(index=False))
    print(f"Results: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
