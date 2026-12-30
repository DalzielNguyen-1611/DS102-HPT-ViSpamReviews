import sys
import time
import argparse
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

MODELS_ORDER = [
    # Giai đoạn 1: Top 3 Transformer chủ lực nòng cốt
    ("PhoBERT-base", BASE_DIR / "src" / "Single models" / "RoBERTa" / "tune.py", "vinai/phobert-base-v2 (Top 1)"),
    ("BERT multilingual", BASE_DIR / "src" / "Single models" / "BERT" / "tune.py", "bert-base-multilingual-cased (Top 2)"),
    ("mDeBERTa-v3-base", BASE_DIR / "src" / "Single models" / "DenyBert" / "tune.py", "microsoft/mdeberta-v3-base (Top 3)"),
    # Giai đoạn 2: 3 Transformer còn lại
    ("DistilBERT", BASE_DIR / "src" / "Single models" / "DistilBERT" / "tune.py", "distilbert-base-multilingual-cased"),
    ("ALBERT", BASE_DIR / "src" / "Single models" / "ALBERT" / "tune.py", "albert-base-v2"),
    ("XLNet", BASE_DIR / "src" / "Single models" / "XLNet" / "tune.py", "xlnet-base-cased"),
]

import json

def update_running_status(model_status):
    dashboard_file = BASE_DIR / "docs" / "dashboard_data.json"
    if dashboard_file.exists():
        try:
            with open(dashboard_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["current_running"] = model_status
            with open(dashboard_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

def check_model_completed(path: Path):
    """Kiểm tra xem mô hình đã hoàn thành toàn bộ tuning và xuất file metrics.json + best_model.pt chưa"""
    folder_name = path.parent.name
    out_dir = BASE_DIR / "results" / "Single models" / folder_name / "tuning"
    metrics_file = out_dir / "metrics.json"
    model_file = out_dir / "best_model.pt"

    if metrics_file.exists() and model_file.exists():
        try:
            with open(metrics_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("status") == "✅ Completed":
                return True, data.get("f1_macro")
        except Exception:
            pass
    return False, None

def run_pipeline(target_models, force=False):
    print("=" * 75)
    print("🚀 BẮT ĐẦU CHUỖI TUNING TỰ ĐỘNG CÁC MÔ HÌNH PRETRAINED TRANSFORMERS")
    print(f"🎯 Tổng số mô hình trong danh sách: {len(target_models)}")
    for idx, (name, path, desc) in enumerate(target_models, 1):
        is_done, done_f1 = check_model_completed(path)
        f1_str = f"F1={done_f1*100:.2f}%" if done_f1 is not None else "Đã xong"
        status_tag = f"✅ {f1_str}" if is_done else "⏳ Chưa train"
        print(f"   [{idx:02d}] {name:20s} -> {desc:38s} | {status_tag}")
    print("⚡ Tăng tốc phần cứng: FP16 AMP (NVIDIA RTX 4060) | Warm-start: Trial 1 Enqueued")
    if force:
        print("⚠️ Chế độ --force: Sẽ huấn luyện lại TOÀN BỘ kể cả mô hình đã hoàn tất.")
    else:
        print("🛡️ Chế độ Resume an toàn: Tự động BỎ QUA các mô hình đã hoàn thành.")
    print("=" * 75)

    total_t0 = time.time()
    for idx, (name, path, desc) in enumerate(target_models, 1):
        is_done, done_f1 = check_model_completed(path)
        if is_done and not force:
            f1_str = f"{done_f1 * 100:.2f}%" if done_f1 is not None else "N/A"
            print(f"\n⏩ [{idx}/{len(target_models)}] BỎ QUA: {name.upper()} ({desc})")
            print(f"   ℹ️ Mô hình này ĐÃ HOÀN TẤT TUNING trước đó (Dev F1 = {f1_str}).")
            print(f"   💡 (Nếu muốn ép chạy lại từ đầu, thêm cờ --force)")
            continue

        print(f"\n{'#' * 75}")
        print(f"🔥 [{idx}/{len(target_models)}] BẮT ĐẦU TUNING: {name.upper()} ({desc})")
        print(f"📁 Script: {path.relative_to(BASE_DIR)}")
        print(f"⏱️ Khởi hành lúc: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'#' * 75}\n")

        # Cập nhật trạng thái đang chạy lên realtime dashboard
        update_running_status(f"[{idx}/{len(target_models)}] {name} ({desc})")

        t0 = time.time()
        ret = subprocess.run([sys.executable, str(path)], check=False)
        duration = time.time() - t0

        if ret.returncode == 0:
            print(f"\n✅ [{idx}/{len(target_models)}] HOÀN THÀNH: {name} trong {duration/60:.1f} phút ({duration:.0f}s).")
        else:
            print(f"\n⚠️ [{idx}/{len(target_models)}] CẢNH BÁO: {name} dừng với exit code {ret.returncode} sau {duration/60:.1f} phút.")

        # Cập nhật kết quả tổng hợp sau mỗi model (tự động reset current_running và làm mới số liệu)
        update_script = BASE_DIR / "src" / "tools" / "update_summary.py"
        if update_script.exists():
            subprocess.run([sys.executable, str(update_script)], check=False)
            print("📊 Đã tự động cập nhật bảng tổng kết và Dashboard thời gian thực!")

    update_running_status(None)
    total_duration = time.time() - total_t0
    print("\n" + "=" * 75)
    print(f"🎉 TẤT CẢ CÁC MÔ HÌNH ĐÃ HOÀN TẤT TRONG {total_duration/3600:.2f} GIỜ ({total_duration/60:.1f} PHÚT)!")
    print("=" * 75)

def main():
    parser = argparse.ArgumentParser(description="Chạy tự động Tuning cho các mô hình Pretrained Transformers")
    parser.add_argument("--top3", action="store_true", help="Chỉ chạy Top 3 mô hình chủ lực (PhoBERT-base, BERT multilingual, DenyBert)")
    parser.add_argument("--all", action="store_true", help="Chạy toàn bộ 6 mô hình theo thứ tự ưu tiên (Top 3 trước, sau đó DistilBERT, ALBERT, XLNet)")
    parser.add_argument("--force", action="store_true", help="Bắt buộc train lại từ đầu ngay cả khi mô hình đã có kết quả tuning hoàn chỉnh")
    args = parser.parse_args()

    if args.top3:
        target_models = MODELS_ORDER[:3]
    elif args.all:
        target_models = MODELS_ORDER
    else:
        # Mặc định: Chạy toàn bộ 6 mô hình theo đúng thứ tự người dùng yêu cầu
        target_models = MODELS_ORDER

    run_pipeline(target_models, force=args.force)

if __name__ == "__main__":
    main()
