"""Optuna 40-trial tuning for uitnlp/visobert on Fold 0 of dataset/folds_15896.csv."""

import json
import gc
from pathlib import Path
import optuna
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments
from sklearn.metrics import f1_score

from step4_train_visobert import (
    SEED, MODEL_DIR, DATA_DIR, RES_DIR,
    ensure_local_model, format_inputs, TextClsDataset, WeightedTrainer, compute_metrics,
)


def main():
    ensure_local_model()
    full_df = pd.read_csv(DATA_DIR / "folds_15896.csv")
    tr_mask = (full_df["fold"].values != 0)
    va_mask = (full_df["fold"].values == 0)

    texts_all = format_inputs(full_df)
    y = full_df["spam_label"].values.astype(np.int64)
    counts = np.bincount(y[tr_mask], minlength=4).astype(np.float32)

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    enc_tr = tokenizer([texts_all[i] for i in np.where(tr_mask)[0]], truncation=True, padding="max_length", max_length=160)
    enc_va = tokenizer([texts_all[i] for i in np.where(va_mask)[0]], truncation=True, padding="max_length", max_length=160)
    ds_tr = TextClsDataset(enc_tr, y[tr_mask])
    ds_va = TextClsDataset(enc_va, y[va_mask])

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-5, 5e-5, log=True)
        wd = trial.suggest_float("weight_decay", 0.0, 0.1)
        cw_pow = trial.suggest_float("cw_power", 0.0, 0.5)
        epochs = trial.suggest_int("epochs", 3, 5)

        raw_w = (len(y[tr_mask]) / np.maximum(counts, 1.0)) ** cw_pow
        cw = torch.tensor(raw_w / raw_w.mean(), dtype=torch.float32)

        model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), num_labels=4)
        t_args = TrainingArguments(
            output_dir=str(RES_DIR / "tmp_optuna"),
            bf16=True,
            per_device_train_batch_size=16,
            gradient_accumulation_steps=2,
            per_device_eval_batch_size=32,
            learning_rate=lr,
            weight_decay=wd,
            num_train_epochs=epochs,
            warmup_steps=150,
            lr_scheduler_type="cosine",
            eval_strategy="epoch",
            save_strategy="no",
            dataloader_num_workers=0,
            report_to="none",
            seed=SEED,
        )
        trainer = WeightedTrainer(
            class_weights=cw, model=model, args=t_args,
            train_dataset=ds_tr, eval_dataset=ds_va, compute_metrics=compute_metrics,
        )
        trainer.train()
        preds = np.argmax(trainer.predict(ds_va).predictions, axis=1)
        score = float(f1_score(y[va_mask], preds, average="macro", zero_division=0))

        del model, trainer
        gc.collect()
        torch.cuda.empty_cache()
        return score

    db_path = (RES_DIR / "optuna_visobert.db").as_posix()
    study = optuna.create_study(
        study_name="visobert_40",
        storage=f"sqlite:///{db_path}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = max(0, 40 - done)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)
    else:
        print(f"Đã đủ {done}/40 trials trong {db_path}!")

    best_out = RES_DIR / "best_params_optuna40.json"
    with open(best_out, "w", encoding="utf-8") as f:
        json.dump({"best_macro_f1": study.best_value, "best_params": study.best_params}, f, indent=2)
    print("Best Macro-F1:", study.best_value, "| Params:", study.best_params)
    print("Saved:", best_out)


if __name__ == "__main__":
    main()
