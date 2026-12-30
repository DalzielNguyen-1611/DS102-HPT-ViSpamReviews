"""Step 2: Real 5-fold E15-A PhoBERT inference on ds102_test.csv + Anchor 0.80214 override (Class 1/2 >= 0.75)."""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "Feature fusion" / "E15_PhoBERT_Fusion"))
from config import HF_MODEL_ID, MAX_LEN, NUM_CLASSES, RES_DIR as E15_RES_DIR
from data import PhoBERTFusionDataset
from models import PhoBERTFusionClassifier

DATA_DIR = ROOT / "dataset"
MEGA_DIR = ROOT / "results" / "Ensemble" / "Mega_Blend"
OUT_PATH = ROOT / "results" / "Ensemble" / "step2_anchor_080214_e15_override_075.csv"
E17_RES_DIR = ROOT / "results" / "Ensemble" / "E17_GroupCV"


def main():
    parser = argparse.ArgumentParser(description="Suy luận PhoBERT từ năm checkpoint đã lưu.")
    parser.add_argument(
        "--export-probs", choices=("e15", "e17"),
        help="Chỉ lưu xác suất kiểm thử của E15-A hoặc E17-A, không xuất CSV nhãn.",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Cần GPU CUDA để chạy inference PhoBERT.")
    device = torch.device("cuda")

    test_df = pd.read_csv(DATA_DIR / "ds102_test.csv")
    if args.export_probs is None:
        anchor_df = pd.read_csv(MEGA_DIR / "submission_target_080_thresh_76.csv")
        assert (test_df["id"].values == anchor_df["ID"].values).all(), "Lệch ID!"
    variant = args.export_probs or "e15"
    checkpoint_dir = (E17_RES_DIR if variant == "e17" else E15_RES_DIR) / "checkpoints"

    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID, local_files_only=True)
    texts = test_df["comment"].fillna("").astype(str).tolist()
    enc = tokenizer(texts, truncation=True, padding="max_length", max_length=MAX_LEN)
    ds = PhoBERTFusionDataset(enc)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    model = PhoBERTFusionClassifier(
        HF_MODEL_ID, num_classes=NUM_CLASSES, meta_dim=0, tfidf_dim=0, local_files_only=True,
    ).to(device)
    model.eval()
    probs_folds = []
    for fid in range(1, 6):
        ckpt = checkpoint_dir / f"best_A_fold{fid}.pt"
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        fold_logits = []
        with torch.no_grad():
            for batch in dl:
                logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                fold_logits.append(logits.cpu().numpy())
        fold_probs = torch.softmax(torch.tensor(np.concatenate(fold_logits, axis=0)), dim=-1).numpy()
        probs_folds.append(fold_probs)
        print(f"Đã dự đoán xong {variant.upper()}-A, fold {fid}/5.")

    test_probs = np.mean(probs_folds, axis=0)
    if args.export_probs:
        cache_path = checkpoint_dir.parent / f"{variant}_a_test_probs.npz"
        np.savez_compressed(cache_path, test_probs=test_probs, test_ids=test_df["id"].to_numpy(dtype=str))
        print(f"Đã lưu xác suất kiểm thử tại {cache_path}.")
        return
    y_out = anchor_df["spam_label"].values.copy()

    n_over_c1, n_over_c2 = 0, 0
    for i in range(len(y_out)):
        if y_out[i] == 0:
            if test_probs[i, 1] >= 0.75:
                y_out[i] = 1
                n_over_c1 += 1
            elif test_probs[i, 2] >= 0.75:
                y_out[i] = 2
                n_over_c2 += 1

    out_df = pd.DataFrame({"ID": test_df["id"].values, "spam_label": y_out.astype(int)})
    assert len(out_df) == 3974 and not out_df["spam_label"].isna().any()
    out_df.to_csv(OUT_PATH, index=False)

    print(f"\nĐã ghi đè: Lớp 0 -> 1: {n_over_c1} mẫu | Lớp 0 -> 2: {n_over_c2} mẫu (Tổng: {n_over_c1 + n_over_c2})")
    print(f"Phân bố nhãn mới: {[int((y_out == c).sum()) for c in range(4)]}")
    print(f"Đã lưu file: {OUT_PATH}")


if __name__ == "__main__":
    main()
