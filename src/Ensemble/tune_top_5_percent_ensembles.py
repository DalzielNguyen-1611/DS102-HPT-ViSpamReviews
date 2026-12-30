import os
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
from sklearn.metrics import accuracy_score

# Tắt cảnh báo Optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# 1. Cấu hình đường dẫn
BASE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = BASE_DIR / "results" / "Ensemble"
CACHE_FILE = RES_DIR / "cached_probs.npz"

INPUT_TOP5_JSON = RES_DIR / "top_5_percent_ensembles.json"
OUT_TUNED_JSON = RES_DIR / "tuned_top_5_percent_ensembles.json"
OUT_TUNED_CSV = RES_DIR / "tuned_top_5_percent_ensembles.csv"
OUT_SUBMISSION = RES_DIR / "submission_tuned_top1_winner.csv"

# 2. Hàm tính F1-macro siêu tốc tối ưu bằng NumPy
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

def load_all_probabilities():
    if not CACHE_FILE.exists():
        raise FileNotFoundError(f"Không tìm thấy file cache xác suất: {CACHE_FILE}")

    loaded = np.load(CACHE_FILE, allow_pickle=True)
    y_dev = loaded["y_dev"]
    test_ids = loaded["test_ids"]

    dev_probs = {key[4:]: loaded[key] for key in loaded.files if key.startswith("dev_")}
    test_probs = {key[5:]: loaded[key] for key in loaded.files if key.startswith("test_")}

    # Nạp 2 mô hình GBDT: LightGBM và CatBoost (ưu tiên bản Tuning tối ưu nhất)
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

    if cb_path.exists():
        cb_data = np.load(cb_path)
        dev_probs["CatBoost"] = cb_data["dev_probs"]
        test_probs["CatBoost"] = cb_data["test_probs"]

    return dev_probs, test_probs, y_dev, test_ids

def main():
    print("=" * 80)
    print("🚀 BẮT ĐẦU TINH CHỈNH TRỌNG SỐ (WEIGHT TUNING) CHO TOP 5% TỔ HỢP ENSEMBLE")
    print("=" * 80)

    if not INPUT_TOP5_JSON.exists():
        print(f"❌ Không tìm thấy file {INPUT_TOP5_JSON}! Hãy chạy benchmark_32k_and_get_top_5pct.py trước.")
        return

    with open(INPUT_TOP5_JSON, "r", encoding="utf-8") as f:
        top_5_list = json.load(f)

    n_combos = len(top_5_list)
    print(f"📋 Đã nạp danh sách Top 5%: {n_combos:,} tổ hợp xuất sắc nhất.")

    dev_probs, test_probs, y_dev, test_ids = load_all_probabilities()

    tuned_results = []
    t_start = time.time()
    n_trials_per_combo = 30

    print(f"\n⚙️ Đang tối ưu hóa trọng số (Mỗi tổ hợp: {n_trials_per_combo} trials TPE Bayesian)...")
    print("   Tiến trình sẽ tự động cập nhật tiến độ liên tục...")

    for idx, item in enumerate(top_5_list, 1):
        combo_models = item["models"]
        k = len(combo_models)
        pre_f1 = item["f1_macro"]

        d_mats = [dev_probs[m] for m in combo_models]
        t_mats = [test_probs[m] for m in combo_models]

        # Định nghĩa objective tối ưu hóa trọng số
        def objective(trial):
            raw_w = [trial.suggest_float(f"w_{i}", 0.05, 1.0) for i in range(k)]
            sum_w = sum(raw_w)
            norm_w = [w / sum_w for w in raw_w]

            p = np.zeros_like(d_mats[0])
            for i, w in enumerate(norm_w):
                p += w * d_mats[i]

            preds = np.argmax(p, axis=1)
            return fast_f1_macro(y_dev, preds)

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))

        # Warm-start với trọng số bình đẳng ban đầu (1/k)
        study.enqueue_trial({f"w_{i}": 1.0 / k for i in range(k)})
        study.optimize(objective, n_trials=n_trials_per_combo)

        # Lấy trọng số tốt nhất
        best_raw = [study.best_params[f"w_{i}"] for i in range(k)]
        sum_best = sum(best_raw)
        best_norm_w = [round(float(w / sum_best), 4) for w in best_raw]
        best_f1 = max(float(study.best_value), pre_f1)

        # Tính toán ma trận xác suất kiểm thử tối ưu
        opt_dev_prob = np.zeros_like(d_mats[0])
        opt_test_prob = np.zeros_like(t_mats[0])
        for i, w in enumerate(best_norm_w):
            opt_dev_prob += w * d_mats[i]
            opt_test_prob += w * t_mats[i]

        opt_preds = np.argmax(opt_dev_prob, axis=1)
        acc = float(accuracy_score(y_dev, opt_preds))

        weights_dict = {combo_models[i]: best_norm_w[i] for i in range(k)}

        tuned_results.append({
            "original_rank": item["rank"],
            "k_models": k,
            "models": combo_models,
            "pre_tune_f1": pre_f1,
            "tuned_f1": round(best_f1, 4),
            "delta_f1": round(best_f1 - pre_f1, 4),
            "accuracy": round(acc, 4),
            "best_weights": weights_dict,
            "combo_name": item["combo_name"],
            "_test_prob": opt_test_prob
        })

        if idx % 200 == 0 or idx == n_combos:
            elapsed_cur = time.time() - t_start
            speed = idx / elapsed_cur
            remain_sec = (n_combos - idx) / speed if speed > 0 else 0
            print(f"   ⏳ [Tiến độ: {idx:4d}/{n_combos}] ({idx/n_combos*100:.1f}%) | Tốc độ: {speed:.1f} tổ hợp/s | Còn lại: ~{remain_sec:.0f}s")

    total_elapsed = time.time() - t_start
    print(f"\n⚡ HOÀN TẤT TINH CHỈNH TOÀN BỘ {n_combos:,} TỔ HỢP TRONG {total_elapsed:.1f} GIÂY ({total_elapsed/60:.1f} phút)!")

    # Sắp xếp lại danh sách theo tuned_f1 cao nhất
    tuned_results.sort(key=lambda x: x["tuned_f1"], reverse=True)

    # Gán xếp hạng mới sau Tuning
    for rank, r in enumerate(tuned_results, 1):
        r["new_rank"] = rank

    # Xuất file nộp bài cho Tổ hợp Quán quân số 1
    winner = tuned_results[0]
    winner_test_preds = np.argmax(winner["_test_prob"], axis=1)
    sub_df = pd.DataFrame({"ID": test_ids, "spam_label": winner_test_preds})
    sub_df.to_csv(OUT_SUBMISSION, index=False)
    print(f"\n🔥 ĐÃ XUẤT FILE NỘP BÀI KAGGLE QUÁN QUÂN: {OUT_SUBMISSION}")

    # Xóa mảng ma trận tạm để lưu JSON gọn nhẹ
    for r in tuned_results:
        del r["_test_prob"]

    # Lưu kết quả JSON
    with open(OUT_TUNED_JSON, "w", encoding="utf-8") as f:
        json.dump(tuned_results, f, indent=2, ensure_ascii=False)
    print(f"✅ Đã lưu kết quả chi tiết vào: {OUT_TUNED_JSON}")

    # Lưu kết quả CSV
    df_export = pd.DataFrame([
        {
            "New_Rank": r["new_rank"],
            "Old_Rank": r["original_rank"],
            "K_Models": r["k_models"],
            "Tuned_F1": f"{r['tuned_f1']*100:.2f}%",
            "Pre_Tune_F1": f"{r['pre_tune_f1']*100:.2f}%",
            "Delta": f"+{r['delta_f1']*100:.2f}%" if r['delta_f1'] >= 0 else f"{r['delta_f1']*100:.2f}%",
            "Accuracy": f"{r['accuracy']*100:.2f}%",
            "Weights": json.dumps(r["best_weights"], ensure_ascii=False),
            "Combo_Name": r["combo_name"]
        }
        for r in tuned_results
    ])
    df_export.to_csv(OUT_TUNED_CSV, index=False, encoding="utf-8-sig")
    print(f"✅ Đã xuất bảng xếp hạng CSV: {OUT_TUNED_CSV}")

    # In Bảng vinh danh Top 15 tổ hợp sau Tuning
    print("\n" + "=" * 95)
    print("🏆 BẢNG VINH DANH: TOP 15 TỔ HỢP ENSEMBLE SAU KHI TINH CHỈNH TRỌNG SỐ TỐI ƯU:")
    print("=" * 95)
    print(f"{'Hạng Mới':<9} | {'Hạng Cũ':<8} | {'K':<3} | {'Tuned F1':<12} | {'Pre F1':<10} | {'Tăng (Δ)':<9} | {'Tổ hợp mô hình'}")
    print("-" * 95)
    for r in tuned_results[:15]:
        delta_str = f"+{r['delta_f1']*100:.2f}%" if r['delta_f1'] >= 0 else f"{r['delta_f1']*100:.2f}%"
        print(f"#{r['new_rank']:<8} | #{r['original_rank']:<7} | {r['k_models']:<3} | {r['tuned_f1']*100:.2f}%      | {r['pre_tune_f1']*100:.2f}%    | {delta_str:<9} | {r['combo_name']}")
    print("=" * 95)

    print(f"\n🎉 QUÁN QUÂN VÔ ĐỊCH: #{winner['new_rank']} (F1 = {winner['tuned_f1']*100:.2f}%, Accuracy = {winner['accuracy']*100:.2f}%)")
    print(f"   • Danh sách mô hình ({winner['k_models']}): {winner['combo_name']}")
    print(f"   • Trọng số tối ưu: {json.dumps(winner['best_weights'], ensure_ascii=False)}")

if __name__ == "__main__":
    main()
