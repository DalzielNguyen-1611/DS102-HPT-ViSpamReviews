import json
from pathlib import Path
import numpy as np
import pandas as pd

# Đường dẫn
BASE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = BASE_DIR / "results" / "Ensemble"
MEGA_DIR = RES_DIR / "Mega_Blend"
MEGA_DIR.mkdir(parents=True, exist_ok=True)

# 1. Nạp cache xác suất
cache = np.load(RES_DIR / "cached_probs.npz", allow_pickle=True)
test_ids = cache["test_ids"]
test_probs = {k[5:]: cache[k] for k in cache.files if k.startswith("test_")}

lgb_path = BASE_DIR / "results" / "Single models" / "LightGBM" / "pretuning" / "probs_LightGBM.npz"
if lgb_path.exists():
    test_probs["LightGBM"] = np.load(lgb_path)["test_probs"]

with open(RES_DIR / "tuned_top_5_percent_ensembles.json", "r", encoding="utf-8") as f:
    top_combos = json.load(f)[:3]

# Tính toán ma trận xác suất Top 3
p1 = sum(w * test_probs[m] for m, w in top_combos[0]["best_weights"].items())
p2 = sum(w * test_probs[m] for m, w in top_combos[1]["best_weights"].items())
p3 = sum(w * test_probs[m] for m, w in top_combos[2]["best_weights"].items())

p_master = 0.45 * p1 + 0.35 * p2 + 0.20 * p3
y_master = np.argmax(p_master, axis=1)
conf_master = np.max(p_master, axis=1)

# Nền tảng gốc đạt 0.79722
base_top1 = pd.read_csv(MEGA_DIR / "submission_blend_target_080_thresh_072.csv")["spam_label"].values
diff_mask = (base_top1 != y_master)

print("=" * 80)
print("🎯 BẮT ĐẦU SINH BỘ 3 VŨ KHÍ VI CHỈNH NGƯỠNG TỰ TIN ĐỂ CÔNG PHÁ ĐỈNH 0.8000+:")
print("=" * 80)

thresholds = [0.74, 0.76, 0.77]
created_files = []

for t in thresholds:
    y_sub = base_top1.copy()
    overrides = []
    for idx in np.where(diff_mask)[0]:
        if conf_master[idx] >= t:
            y_sub[idx] = y_master[idx]
            overrides.append((idx, base_top1[idx], y_master[idx], conf_master[idx]))

    filename = f"submission_target_080_thresh_{int(t*100)}.csv"
    out_path = MEGA_DIR / filename
    pd.DataFrame({"ID": test_ids, "spam_label": y_sub}).to_csv(out_path, index=False)

    print(f"\n👉 [Ngưỡng {t:.2f}]:")
    print(f"   • File: {out_path.resolve()}")
    print(f"   • Số mẫu được sửa: {len(overrides)} mẫu")
    created_files.append((t, len(overrides), out_path.resolve()))

print("\n" + "=" * 80)
print("✅ HOÀN TẤT SINH 3 BẢN SUBMISSION VI CHỈNH QUANH MỐC 0.75!")
print("=" * 80)
