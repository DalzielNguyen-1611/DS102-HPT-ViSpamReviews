import os
import json
import time
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Cấu hình đường dẫn
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset"
RES_DIR = BASE_DIR / "results" / "Ensemble"
CACHE_FILE = RES_DIR / "cached_probs.npz"

OUT_JSON = RES_DIR / "top_5_percent_ensembles.json"
OUT_CSV = RES_DIR / "top_5_percent_ensembles.csv"
OUT_SUBMISSION = RES_DIR / "submission_top1_winner_of_32k.csv"

# 2. Hàm tính F1-macro siêu tốc tối ưu hóa bằng NumPy
def fast_f1_macro(y_true, y_pred, num_classes=4):
    f1_sum = 0.0
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1_sum += (2.0 * tp) / denom
    return f1_sum / num_classes

def load_all_15_model_probabilities():
    print("=" * 75)
    print("📦 ĐANG NẠP MA TRẬN XÁC SUẤT TOÀN BỘ 15 MÔ HÌNH VÀO BỘ NHỚ RAM...")
    print("=" * 75)

    if not CACHE_FILE.exists():
        raise FileNotFoundError(f"Không tìm thấy file cache xác suất: {CACHE_FILE}")

    # Nạp 13 mô hình từ cached_probs.npz
    loaded = np.load(CACHE_FILE, allow_pickle=True)
    y_dev = loaded["y_dev"]
    test_ids = loaded["test_ids"]

    dev_probs = {}
    test_probs = {}

    for key in loaded.files:
        if key.startswith("dev_"):
            m_name = key[4:]
            dev_probs[m_name] = loaded[key]
            test_probs[m_name] = loaded[f"test_{m_name}"]

    # Nạp thêm 2 mô hình cây GBDT: LightGBM và CatBoost (ưu tiên bản Tuning tối ưu nhất)
    lgb_tune = BASE_DIR / "results" / "Single models" / "LightGBM" / "tuning" / "probs_LightGBM.npz"
    lgb_pre = BASE_DIR / "results" / "Single models" / "LightGBM" / "pretuning" / "probs_LightGBM.npz"
    lgb_path = lgb_tune if lgb_tune.exists() else lgb_pre

    cb_tune = BASE_DIR / "results" / "Single models" / "CatBoost" / "tuning" / "probs_CatBoost.npz"
    cb_pre = BASE_DIR / "results" / "Single models" / "CatBoost" / "pretuning" / "probs_CatBoost.npz"
    cb_path = cb_tune if cb_tune.exists() else cb_pre

    if lgb_path.exists():
        lgb_data = np.load(lgb_path)
        dev_probs["LightGBM"] = lgb_data["dev_probs"]
        test_probs["LightGBM"] = lgb_data["test_probs"]
        print("   ✅ Đã nạp thành công: LightGBM")
    else:
        print("   ⚠️ Không tìm thấy file xác suất LightGBM!")

    if cb_path.exists():
        cb_data = np.load(cb_path)
        dev_probs["CatBoost"] = cb_data["dev_probs"]
        test_probs["CatBoost"] = cb_data["test_probs"]
        print("   ✅ Đã nạp thành công: CatBoost")
    else:
        print("   ⚠️ Không tìm thấy file xác suất CatBoost!")

    model_names = list(dev_probs.keys())
    print(f"\n🎯 TỔNG CỘNG ĐÃ NẠP: {len(model_names)} MÔ HÌNH.")
    print(f"   Danh sách: {', '.join(model_names)}")
    return dev_probs, test_probs, y_dev, test_ids, model_names

def main():
    dev_probs, test_probs, y_dev, test_ids, model_names = load_all_15_model_probabilities()
    n_models = len(model_names)

    # Tính F1 đơn lẻ của từng mô hình làm mốc tham chiếu
    print("\n📊 ĐIỂM F1-MACRO TỪNG MÔ HÌNH ĐƠN LẺ:")
    single_scores = {}
    for m in model_names:
        preds = np.argmax(dev_probs[m], axis=1)
        f1 = fast_f1_macro(y_dev, preds)
        single_scores[m] = f1
        print(f"   • {m:<25}: {f1 * 100:.2f}%")

    # Chuẩn bị mảng để quét siêu tốc
    dev_arrays = [dev_probs[m] for m in model_names]
    test_arrays = [test_probs[m] for m in model_names]

    # Tính tổng số tổ hợp từ k=2 đến n_models
    total_combinations = sum(len(list(itertools.combinations(range(n_models), k))) for k in range(2, n_models + 1))
    top_5_pct_count = int(np.round(total_combinations * 0.05))

    print("\n" + "=" * 75)
    print(f"🚀 BẮT ĐẦU DUYỆT TOÀN BỘ {total_combinations:,} TỔ HỢP ENSEMBLE TRÊN RAM...")
    print(f"🎯 MỤC TIÊU: Lọc ra đúng Top 5% ({top_5_pct_count:,} tổ hợp) xuất sắc nhất!")
    print("=" * 75)

    all_combos_records = []
    t_start = time.time()

    # Duyệt qua từng kích thước k từ 2 đến n_models
    for k in range(2, n_models + 1):
        for combo_indices in itertools.combinations(range(n_models), k):
            sum_prob = np.zeros_like(dev_arrays[0])
            for idx in combo_indices:
                sum_prob += dev_arrays[idx]

            preds = np.argmax(sum_prob, axis=1)
            f1 = fast_f1_macro(y_dev, preds)

            all_combos_records.append({
                "indices": combo_indices,
                "k": k,
                "f1_macro": f1
            })

    elapsed = time.time() - t_start
    combos_per_sec = len(all_combos_records) / elapsed
    print(f"⚡ ĐÃ HOÀN TẤT QUÉT {len(all_combos_records):,} TỔ HỢP TRONG {elapsed:.2f} GIÂY! ({combos_per_sec:,.0f} tổ hợp/giây)")

    # Sắp xếp giảm dần theo F1-macro
    all_combos_records.sort(key=lambda x: x["f1_macro"], reverse=True)

    # Lấy Top 5% tốt nhất
    top_5_pct_records = all_combos_records[:top_5_pct_count]

    # Tính thêm các chỉ số chi tiết cho Top 5%
    formatted_top_5 = []
    for rank, item in enumerate(top_5_pct_records, 1):
        combo_indices = item["indices"]
        combo_names = [model_names[i] for i in combo_indices]

        # Tính Accuracy chi tiết
        sum_prob = np.zeros_like(dev_arrays[0])
        for idx in combo_indices:
            sum_prob += dev_arrays[idx]
        preds = np.argmax(sum_prob, axis=1)
        acc = float(accuracy_score(y_dev, preds))

        formatted_top_5.append({
            "rank": rank,
            "k_models": item["k"],
            "models": combo_names,
            "f1_macro": round(float(item["f1_macro"]), 4),
            "accuracy": round(acc, 4),
            "combo_name": " + ".join(combo_names)
        })

    # Lưu kết quả Top 5% vào JSON
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(formatted_top_5, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Đã lưu chi tiết {len(formatted_top_5):,} tổ hợp Top 5% vào: {OUT_JSON}")

    # Lưu kết quả Top 5% vào CSV
    df_top_5 = pd.DataFrame([
        {
            "Rank": item["rank"],
            "K_Models": item["k_models"],
            "F1_Macro": f"{item['f1_macro']*100:.2f}%",
            "Accuracy": f"{item['accuracy']*100:.2f}%",
            "Combo_Name": item["combo_name"]
        }
        for item in formatted_top_5
    ])
    df_top_5.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"✅ Đã xuất bảng CSV xếp hạng Top 5%: {OUT_CSV}")

    # Xuất file nộp bài Kaggle cho Tổ hợp Quán quân (#1 Winner)
    winner = formatted_top_5[0]
    winner_indices = top_5_pct_records[0]["indices"]
    winner_test_prob = np.zeros_like(test_arrays[0])
    for idx in winner_indices:
        winner_test_prob += test_arrays[idx]
    winner_test_preds = np.argmax(winner_test_prob, axis=1)

    sub_df = pd.DataFrame({"ID": test_ids, "spam_label": winner_test_preds})
    sub_df.to_csv(OUT_SUBMISSION, index=False)
    print(f"🔥 ĐÃ XUẤT FILE NỘP BÀI KAGGLE CHO TỔ HỢP QUÁN QUÂN: {OUT_SUBMISSION}")

    # In ra bảng Top 15 tổ hợp đứng đầu
    print("\n" + "=" * 85)
    print("🏆 BẢNG VINH DANH: TOP 15 TỔ HỢP XUẤT SẮC NHẤT LỊCH SỬ (TRONG TOP 5%):")
    print("=" * 85)
    print(f"{'Hạng':<5} | {'K':<3} | {'Dev F1-Macro':<14} | {'Accuracy':<10} | {'Tổ hợp mô hình thành phần'}")
    print("-" * 85)
    for item in formatted_top_5[:15]:
        print(f"#{item['rank']:<4} | {item['k_models']:<3} | {item['f1_macro']*100:.2f}% ({item['f1_macro']:.4f}) | {item['accuracy']*100:.2f}%     | {item['combo_name']}")
    print("=" * 85)

    print(f"\n🎉 TỔ HỢP VÔ ĐỊCH: #{winner['rank']} (Dev F1 = {winner['f1_macro']*100:.2f}%)")
    print(f"   • Bao gồm {winner['k_models']} mô hình: {winner['combo_name']}")

if __name__ == "__main__":
    main()
