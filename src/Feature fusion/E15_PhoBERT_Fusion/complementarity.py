"""Complementarity & controlled OOF ensemble evaluation against E11-D / E12-B."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import E12_OOF_PATH, RES_DIR, CONFIGS


def run_complementarity():
    comp_dir = RES_DIR / "complementarity"
    comp_dir.mkdir(parents=True, exist_ok=True)

    if not E12_OOF_PATH.exists():
        print(f"[WARN] Khong tim thay E12 OOF tai {E12_OOF_PATH}")
        return

    e12_df = pd.read_csv(E12_OOF_PATH)
    e12_sk = e12_df[(e12_df["Chien_luoc_CV"] == "StratifiedKFold") & (e12_df["Cau_hinh"] == "E12-B")].sort_values("Row_idx")

    rows = []
    for code, cfg in CONFIGS.items():
        oof_path = RES_DIR / "oof" / f"oof_{code}_full.csv"
        if not oof_path.exists():
            continue
        p_df = pd.read_csv(oof_path).sort_values("Row_idx")
        assert (p_df["Row_idx"].values == e12_sk["Row_idx"].values).all(), "Row_idx mismatch!"
        yt = p_df["Nhan_thuc_te"].values
        yp_phobert = p_df["Nhan_du_doan"].values
        yp_e12 = e12_sk["Nhan_du_doan"].values

        ok_p = (yp_phobert == yt)
        ok_b = (yp_e12 == yt)
        rows.append({
            "Cau_hinh": cfg.name,
            "PhoBERT_Macro_F1": round(float(f1_score(yt, yp_phobert, average="macro")), 4),
            "E11D_Macro_F1": round(float(f1_score(yt, yp_e12, average="macro")), 4),
            "PhoBERT_dung_E11D_sai": int((ok_p & ~ok_b).sum()),
            "E11D_dung_PhoBERT_sai": int((~ok_p & ok_b).sum()),
            "Ca_hai_sai": int((~ok_p & ~ok_b).sum()),
            "Dong_thuan_du_doan_pct": round(float((yp_phobert == yp_e12).mean() * 100.0), 2),
        })

    if rows:
        out_df = pd.DataFrame(rows)
        out_df.to_csv(comp_dir / "complementarity_summary.csv", index=False, encoding="utf-8-sig")
        print("Saved complementarity summary.")
    else:
        print("Chua co file OOF day du de chay complementarity.")
