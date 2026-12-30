import os
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

# Đường dẫn
BASE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = BASE_DIR / "results" / "Ensemble"
MEGA_DIR = RES_DIR / "Mega_Blend"
FRIEND_CSV = RES_DIR / "submission_blend_5way_f1_7616.csv"
CACHE_MEGA = MEGA_DIR / "cached_mega_probs.npz"

def main():
    print("=" * 85)
    print("🏆 BẮT ĐẦU CHIẾN THUẬT TEAM BLEND (TỔ HỢP 2 BÀI NỘP MẠNH NHẤT TEAM HPT)")
    print("   Bài 1: submission_blend_5way_f1_7616.csv (Kaggle: 0.79150 - Hạng 3)")
    print("   Bài 2: Ultra Mega Blend 6 Models (Kaggle: 0.78516)")
    print("   Mục tiêu: Đột phá qua điểm 0.79357 của KhongBietML để GIÀNH NGÔI VÔ ĐỊCH TOP 1!")
    print("=" * 85)

    if not FRIEND_CSV.exists():
        print(f"❌ Không tìm thấy file: {FRIEND_CSV}")
        return

    # 1. Nạp dữ liệu 2 bài nộp
    friend_df = pd.read_csv(FRIEND_CSV)
    test_ids = friend_df['ID'].values
    y_friend = friend_df['spam_label'].values

    # Nạp xác suất Ultra Mega Blend
    cache = np.load(CACHE_MEGA, allow_pickle=True)
    weights_ultra = {
        'PhoBERT': 0.3010,
        'DenyBert': 0.1287,
        'BERT': 0.1735,
        'Linear': 0.1659,
        'LGBM': 0.1397,
        'CatBoost': 0.0912
    }
    p_ultra = sum(weights_ultra[m] * cache['test_' + m] for m in weights_ultra)
    y_ultra = np.argmax(p_ultra, axis=1)

    agree = np.sum(y_friend == y_ultra)
    total = len(y_friend)
    disagree = total - agree
    print(f"\n📊 [1] Độ đồng thuận giữa 2 bài nộp:")
    print(f"   • Đồng thuận 100%: {agree} / {total} mẫu ({agree/total*100:.2f}%)")
    print(f"   • Bất đồng nhãn   : {disagree} / {total} mẫu ({disagree/total*100:.2f}%)")

    # -------------------------------------------------------------
    # CHIẾN THUẬT: CONFIDENCE-GUIDED TEAM OVERRIDE
    # Lấy bài 0.79150 làm nền móng vững chắc.
    # Chỉ sửa nhãn ở các mẫu bất đồng mà Ultra Mega Blend có độ tự tin rất cao (Consensus của 6 model).
    # -------------------------------------------------------------
    print("\n" + "=" * 85)
    print("🎯 [2] SINH CÁC FILE SUBMISSION TỐI THƯỢNG CHO TEAM HPT:")
    print("=" * 85)

    # Bản 1: Ngưỡng tự tin 0.75 (Cải tiến cân bằng ~38 mẫu)
    thresh_1 = 0.75
    y_blend_1 = y_friend.copy()
    diff_mask = (y_friend != y_ultra)
    overrides_1 = []
    for idx in np.where(diff_mask)[0]:
        ultra_c = y_ultra[idx]
        if p_ultra[idx, ultra_c] >= thresh_1:
            y_blend_1[idx] = ultra_c
            overrides_1.append((idx, y_friend[idx], ultra_c, p_ultra[idx, ultra_c]))

    sub_1_path = MEGA_DIR / "submission_team_blend_top1_thresh_075.csv"
    pd.DataFrame({"ID": test_ids, "spam_label": y_blend_1}).to_csv(sub_1_path, index=False)
    print(f"   ✅ [VŨ KHÍ 1 - Thresh 0.75]: {sub_1_path}")
    print(f"      ↳ Số mẫu được Ultra sửa sai cho bài 0.79150: {len(overrides_1)} mẫu")
    print(f"      ↳ Phân phối nhãn: {dict(pd.Series(y_blend_1).value_counts())}")

    # Bản 2: Ngưỡng siêu chắc chắn 0.80 (Bảo thủ an toàn ~22 mẫu)
    thresh_2 = 0.80
    y_blend_2 = y_friend.copy()
    overrides_2 = []
    for idx in np.where(diff_mask)[0]:
        ultra_c = y_ultra[idx]
        if p_ultra[idx, ultra_c] >= thresh_2:
            y_blend_2[idx] = ultra_c
            overrides_2.append((idx, y_friend[idx], ultra_c, p_ultra[idx, ultra_c]))

    sub_2_path = MEGA_DIR / "submission_team_blend_top1_thresh_080.csv"
    pd.DataFrame({"ID": test_ids, "spam_label": y_blend_2}).to_csv(sub_2_path, index=False)
    print(f"\n   ✅ [VŨ KHÍ 2 - Thresh 0.80 Siêu An Toàn]: {sub_2_path}")
    print(f"      ↳ Số mẫu được Ultra sửa sai cho bài 0.79150: {len(overrides_2)} mẫu")
    print(f"      ↳ Phân phối nhãn: {dict(pd.Series(y_blend_2).value_counts())}")

    # Lưu kết quả phân tích
    report = {
        "friend_file": str(FRIEND_CSV.name),
        "friend_score": 0.79150,
        "ultra_score": 0.78516,
        "agreement_rate": round(agree / total, 4),
        "disagreements": int(disagree),
        "sub_thresh_075": {
            "file": str(sub_1_path.name),
            "overridden_samples": len(overrides_1)
        },
        "sub_thresh_080": {
            "file": str(sub_2_path.name),
            "overridden_samples": len(overrides_2)
        }
    }
    with open(MEGA_DIR / "team_blend_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
    print(f"\n📄 Đã lưu báo cáo kỹ thuật: {MEGA_DIR / 'team_blend_report.json'}")
    print("🎉 Hoàn tất sinh file Team Blend!")

if __name__ == "__main__":
    main()
