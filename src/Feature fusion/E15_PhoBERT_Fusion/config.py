"""Configuration for E15 PhoBERT-Based Model Development & Complementarity Evaluation."""

import json
from dataclasses import dataclass
from pathlib import Path

SEED = 42
N_FOLDS = 5
NUM_CLASSES = 4
HF_MODEL_ID = "vinai/phobert-base-v2"
MAX_LEN = 128
SVD_DIM = 128
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 7
WARMUP_RATIO = 0.1
GRAD_CLIP = 1.0

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "dataset" / "ds102_train.csv"
BEST_PARAMS_PATH = ROOT / "results" / "Single models" / "RoBERTa" / "tuning" / "best_params.json"
E12_OOF_PATH = ROOT / "results" / "Feature fusion" / "E12_Class_Weighting" / "oof_predictions.csv"

RES_DIR = ROOT / "results" / "Feature fusion" / "E15_PhoBERT_Fusion"
SUBDIRS = ["checkpoints", "logs", "folds", "oof", "metrics", "complementarity", "reports"]


def ensure_dirs():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    for sd in SUBDIRS:
        (RES_DIR / sd).mkdir(parents=True, exist_ok=True)


def load_tuned_hparams() -> dict:
    if BEST_PARAMS_PATH.exists():
        with open(BEST_PARAMS_PATH, "r", encoding="utf-8") as f:
            params = json.load(f)
        return {
            "lr": float(params["lr"]),
            "batch_size": int(params["batch_size"]),
            "weight_decay": float(params["weight_decay"]),
            "source": str(BEST_PARAMS_PATH),
        }
    raise FileNotFoundError(f"Missing tuned hyperparameters at {BEST_PARAMS_PATH}")


@dataclass(frozen=True)
class ExpConfig:
    code: str
    name: str
    use_meta: bool
    use_tfidf: bool


CONFIGS = {
    "A": ExpConfig("A", "E15-A: PhoBERT Text-only", use_meta=False, use_tfidf=False),
    "B": ExpConfig("B", "E15-B: PhoBERT + Metadata", use_meta=True, use_tfidf=False),
    "C": ExpConfig("C", "E15-C: PhoBERT + TF-IDF", use_meta=False, use_tfidf=True),
    "D": ExpConfig("D", "E15-D: PhoBERT + Metadata + TF-IDF", use_meta=True, use_tfidf=True),
}
