import os
import json
from pathlib import Path
from datetime import datetime

# Path definitions
BASE_DIR = Path(__file__).resolve().parents[2] / "results"

CATEGORIES = {
    "Single models": {
        "dir": BASE_DIR / "Single models",
        "summary_file": BASE_DIR / "Single models" / "results_summary.md",
        "title": "BẢNG TỔNG HỢP KẾT QUẢ THỰC NGHIỆM CÁC MÔ HÌNH ĐƠN LẺ",
        "models": [
            "Complement Naive Bayes",
            "Linear SVM",
            "Logistic Regression",
            "Random Forest",
            "LightGBM",
            "CatBoost",
            "CNN",
            "LSTM",
            "GRU",
            "BERT",
            "RoBERTa",
            "ALBERT",
            "DistilBERT",
            "XLNet",
            "DenyBert"
        ]
    },
    "Feature fusion": {
        "dir": BASE_DIR / "Feature fusion",
        "summary_file": BASE_DIR / "Feature fusion" / "results_summary.md",
        "title": "BẢNG TỔNG HỢP KẾT QUẢ THỰC NGHIỆM KẾT HỢP ĐẶC TRƯNG (FEATURE FUSION)",
        "models": [
            "CNN-LSTM",
            "RoBERTa-LSTM"
        ]
    },
    "Ensemble": {
        "dir": BASE_DIR / "Ensemble",
        "summary_file": BASE_DIR / "Ensemble" / "results_summary.md",
        "title": "BẢNG TỔNG HỢP KẾT QUẢ THỰC NGHIỆM HỌC TẬP HỢP (GIAI ĐOẠN C — ENSEMBLE TOP 10)",
        "models": [
            "E01 - GRU + BERT + RoBERTa + DenyBert",
            "E02 - BERT + RoBERTa + DenyBert",
            "E03 - LSTM + BERT + RoBERTa + DenyBert",
            "E04 - Logistic Regression + GRU + BERT + RoBERTa + DenyBert",
            "E05 - Linear SVM + LSTM + BERT + RoBERTa + DenyBert",
            "E06 - Linear SVM + GRU + BERT + RoBERTa + DenyBert",
            "E07 - Linear SVM + BERT + RoBERTa + DenyBert",
            "E08 - Linear SVM + CNN + BERT + RoBERTa",
            "E09 - GRU + BERT + RoBERTa",
            "E10 - Logistic Regression + Linear SVM + BERT + RoBERTa + DenyBert"
        ]
    }
}

# Danh sách toàn bộ các mô hình lưu vào project/docs/master_results_summary.md
ALL_18_MODELS = [
    {"stt": 1, "name": "Complement Naive Bayes", "cat_name": "Single models", "folder": "Complement Naive Bayes", "type": "Single (ML)"},
    {"stt": 2, "name": "Linear SVM", "cat_name": "Single models", "folder": "Linear SVM", "type": "Single (ML)"},
    {"stt": 3, "name": "Logistic Regression", "cat_name": "Single models", "folder": "Logistic Regression", "type": "Single (ML)"},
    {"stt": 4, "name": "Random Forest", "cat_name": "Single models", "folder": "Random Forest", "type": "Single (ML)"},
    {"stt": 5, "name": "LightGBM", "cat_name": "Single models", "folder": "LightGBM", "type": "Single (Tree ML)"},
    {"stt": 6, "name": "CatBoost", "cat_name": "Single models", "folder": "CatBoost", "type": "Single (Tree ML)"},
    {"stt": 7, "name": "TextCNN", "cat_name": "Single models", "folder": "CNN", "type": "Single (DL)"},
    {"stt": 8, "name": "GRU", "cat_name": "Single models", "folder": "GRU", "type": "Single (DL)"},
    {"stt": 9, "name": "Bi-LSTM", "cat_name": "Single models", "folder": "LSTM", "type": "Single (DL)"},
    {"stt": 10, "name": "CNN-LSTM", "cat_name": "Feature fusion", "folder": "CNN-LSTM", "type": "Feature fusion"},
    {"stt": 11, "name": "DistilBERT", "cat_name": "Single models", "folder": "DistilBERT", "type": "Single (Trans)"},
    {"stt": 12, "name": "ALBERT", "cat_name": "Single models", "folder": "ALBERT", "type": "Single (Trans)"},
    {"stt": 13, "name": "mDeBERTa-v3-base", "cat_name": "Single models", "folder": "DenyBert", "type": "Single (Trans)"},
    {"stt": 14, "name": "XLNet", "cat_name": "Single models", "folder": "XLNet", "type": "Single (Trans)"},
    {"stt": 15, "name": "PhoBERT-base", "cat_name": "Single models", "folder": "RoBERTa", "type": "Single (Trans)"},
    {"stt": 16, "name": "PhoBERT + LSTM", "cat_name": "Feature fusion", "folder": "RoBERTa-LSTM", "type": "Feature fusion"},
    {"stt": 17, "name": "BERT multilingual", "cat_name": "Single models", "folder": "BERT", "type": "Single (Trans)"},
    {"stt": 18, "name": "E01: GRU + BERT + RoBERTa + DenyBert", "cat_name": "Ensemble", "folder": "E01 - GRU + BERT + RoBERTa + DenyBert", "type": "Ensemble"},
    {"stt": 19, "name": "E02: BERT + RoBERTa + DenyBert", "cat_name": "Ensemble", "folder": "E02 - BERT + RoBERTa + DenyBert", "type": "Ensemble"},
    {"stt": 20, "name": "E03: LSTM + BERT + RoBERTa + DenyBert", "cat_name": "Ensemble", "folder": "E03 - LSTM + BERT + RoBERTa + DenyBert", "type": "Ensemble"},
    {"stt": 21, "name": "E04: LR + GRU + BERT + RoBERTa + DenyBert", "cat_name": "Ensemble", "folder": "E04 - Logistic Regression + GRU + BERT + RoBERTa + DenyBert", "type": "Ensemble"},
    {"stt": 22, "name": "E05: SVM + LSTM + BERT + RoBERTa + DenyBert", "cat_name": "Ensemble", "folder": "E05 - Linear SVM + LSTM + BERT + RoBERTa + DenyBert", "type": "Ensemble"},
    {"stt": 23, "name": "E06: SVM + GRU + BERT + RoBERTa + DenyBert", "cat_name": "Ensemble", "folder": "E06 - Linear SVM + GRU + BERT + RoBERTa + DenyBert", "type": "Ensemble"},
    {"stt": 24, "name": "E07: SVM + BERT + RoBERTa + DenyBert", "cat_name": "Ensemble", "folder": "E07 - Linear SVM + BERT + RoBERTa + DenyBert", "type": "Ensemble"},
    {"stt": 25, "name": "E08: SVM + CNN + BERT + RoBERTa", "cat_name": "Ensemble", "folder": "E08 - Linear SVM + CNN + BERT + RoBERTa", "type": "Ensemble"},
    {"stt": 26, "name": "E09: GRU + BERT + RoBERTa", "cat_name": "Ensemble", "folder": "E09 - GRU + BERT + RoBERTa", "type": "Ensemble"},
    {"stt": 27, "name": "E10: LR + SVM + BERT + RoBERTa + DenyBert", "cat_name": "Ensemble", "folder": "E10 - Logistic Regression + Linear SVM + BERT + RoBERTa + DenyBert", "type": "Ensemble"}
]

def load_metrics(cat_dir, model_name, stage):
    metric_file = cat_dir / model_name / stage / "metrics.json"
    if not metric_file.exists() and stage == "pretuning":
        fallback = cat_dir / model_name / "pre_train" / "metrics.json"
        if fallback.exists():
            metric_file = fallback
    if metric_file.exists():
        try:
            with open(metric_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Lỗi đọc {metric_file}: {e}")
    return None

def format_num(val, is_pct=False):
    if val is None or val == "--":
        return "`--`"
    if isinstance(val, (int, float)):
        return f"{val*100:.2f}%" if is_pct else f"{val:.4f}"
    return str(val)

def generate_summary_for_category(cat_name, config):
    cat_dir = config["dir"]
    summary_file = config["summary_file"]
    models_list = config["models"]
    cat_title = config["title"]

    data = []

    for i, model in enumerate(models_list, 1):
        pre_metrics = load_metrics(cat_dir, model, "pretuning")
        tune_metrics = load_metrics(cat_dir, model, "tuning")

        pre_f1 = pre_metrics.get("f1_macro") if pre_metrics else None
        pre_acc = pre_metrics.get("accuracy") if pre_metrics else None
        pre_prec = pre_metrics.get("precision_macro") if pre_metrics else None
        pre_rec = pre_metrics.get("recall_macro") if pre_metrics else None
        pre_lb = pre_metrics.get("kaggle_public_lb") if pre_metrics else None
        pre_status = pre_metrics.get("status", "⏳ Pending") if pre_metrics else "⏳ Pending"

        tune_f1 = tune_metrics.get("f1_macro") if tune_metrics else None
        tune_acc = tune_metrics.get("accuracy") if tune_metrics else None
        tune_prec = tune_metrics.get("precision_macro") if tune_metrics else None
        tune_rec = tune_metrics.get("recall_macro") if tune_metrics else None
        tune_lb = tune_metrics.get("kaggle_public_lb") if tune_metrics else None
        tune_status = tune_metrics.get("status", "⏳ Pending") if tune_metrics else "⏳ Pending"

        delta = None
        eval_note = "Chưa thực nghiệm"
        if pre_f1 is not None and tune_f1 is not None:
            delta = tune_f1 - pre_f1
            eval_note = f"Tăng +{delta*100:.2f}%" if delta >= 0 else f"Giảm {delta*100:.2f}%"
        elif pre_f1 is not None:
            eval_note = "Chờ tuning"
        elif tune_f1 is not None:
            eval_note = "Chỉ có tuning"

        data.append({
            "stt": i,
            "model": model,
            "pre": {
                "f1": pre_f1, "acc": pre_acc, "prec": pre_prec, "rec": pre_rec, "lb": pre_lb, "status": pre_status
            },
            "tune": {
                "f1": tune_f1, "acc": tune_acc, "prec": tune_prec, "rec": tune_rec, "lb": tune_lb, "status": tune_status
            },
            "delta": delta,
            "eval_note": eval_note
        })

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    md = f"""# 📊 {cat_title}
## ĐỒ ÁN MÔN HỌC DS102 - NHẬN DIỆN BÌNH LUẬN RÁC (SPAM DETECTION)

*Cập nhật tự động lần cuối:* `{now_str}`

> [!NOTE]
> Bảng này được đồng bộ và cập nhật tự động từ các file `metrics.json` trong từng thư mục (`results/{cat_name}/<Model>/pretuning/` và `tuning/`).

---

## 🏆 1. BẢNG XẾP HẠNG VÀ SO SÁNH CHI TIẾT (LEADERBOARD)

*Độ đo đánh giá chính thức:* **F1-macro** (trên tập kiểm chứng `ds102_dev.csv` và Kaggle Public Leaderboard).

| STT | Tên mô hình / Thử nghiệm | Giai đoạn (Stage) | F1-macro (Dev) | Accuracy | Precision (Macro) | Recall (Macro) | Kaggle Public LB | Trạng thái |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for item in data:
        stt = item['stt']
        model = item['model']
        pre = item['pre']
        tune = item['tune']

        md += f"| **{stt}** | **{model}** | Pre-tuning | {format_num(pre['f1'], True)} | {format_num(pre['acc'], True)} | {format_num(pre['prec'], True)} | {format_num(pre['rec'], True)} | {format_num(pre['lb'])} | {pre['status']} |\n"
        md += f"| | | Tuning | {format_num(tune['f1'], True)} | {format_num(tune['acc'], True)} | {format_num(tune['prec'], True)} | {format_num(tune['rec'], True)} | {format_num(tune['lb'])} | {tune['status']} |\n"

    md += r"""
---

## 📈 2. SO SÁNH MỨC ĐỘ CẢI THIỆN ($\Delta_{\\text{F1}}$: TUNING VS PRE-TUNING)

Bảng này đo lường giá trị gia tăng sau bước tinh chỉnh siêu tham số:
$$\Delta_{\\text{F1}} = \\text{F1-macro}_{\\text{Tuning}} - \\text{F1-macro}_{\\text{Pre-tuning}}$$

| STT | Tên mô hình / Thử nghiệm | Pre-tuning F1 | Tuning F1 | Mức tăng trưởng ($\Delta$) | Đánh giá tác động |
| :---: | :--- | :---: | :---: | :---: | :--- |
"""
    for item in data:
        stt = item['stt']
        model = item['model']
        pre_f1_str = format_num(item['pre']['f1'], True)
        tune_f1_str = format_num(item['tune']['f1'], True)
        delta_str = f"+{item['delta']*100:.2f}%" if item['delta'] is not None and item['delta'] >= 0 else (f"{item['delta']*100:.2f}%" if item['delta'] is not None else "`--`")
        eval_note = item['eval_note']

        md += f"| {stt} | {model} | {pre_f1_str} | {tune_f1_str} | {delta_str} | {eval_note} |\n"

    md += f"""
---

## 🤖 3. HƯỚNG DẪN XUẤT KẾT QUẢ TỰ ĐỘNG TỪ CODE

Sau khi tính toán xong các chỉ số đánh giá, thêm đoạn code sau để lưu kết quả và cập nhật bảng:

```python
import json
from pathlib import Path

metrics_data = {{
    "model_name": "{models_list[0]}",
    "stage": "pretuning", # Hoặc "tuning"
    "f1_macro": 0.8250,
    "accuracy": 0.8410,
    "precision_macro": 0.8320,
    "recall_macro": 0.8190,
    "kaggle_public_lb": None, # Điền điểm sau khi submit lên Kaggle
    "status": "✅ Completed"
}}

output_dir = Path("results/{cat_name}/{models_list[0]}/pretuning")
output_dir.mkdir(parents=True, exist_ok=True)

with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics_data, f, indent=4, ensure_ascii=False)

print("Đã lưu metrics.json! Chạy 'python src/tools/update_summary.py' để cập nhật bảng tổng hợp.")
```
"""
    with open(summary_file, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"Đã cập nhật thành công {summary_file}!")

def generate_master_docs_summary():
    """Tạo bảng Master Leaderboard cả 18 mô hình lưu tại project/docs/master_results_summary.md"""
    docs_dir = BASE_DIR.parent / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    master_file = docs_dir / "master_results_summary.md"

    data = []
    for item in ALL_18_MODELS:
        stt = item["stt"]
        name = str(item["name"])
        cat_name = str(item["cat_name"])
        folder = str(item["folder"])
        mtype = str(item["type"])

        pre = load_metrics(BASE_DIR / cat_name, folder, "pretuning")
        tune = load_metrics(BASE_DIR / cat_name, folder, "tuning")

        pre_f1 = pre.get("f1_macro") if pre else None
        pre_acc = pre.get("accuracy") if pre else None
        pre_prec = pre.get("precision_macro") if pre else None
        pre_rec = pre.get("recall_macro") if pre else None
        pre_lb = pre.get("kaggle_public_lb") if pre else None
        pre_status = pre.get("status", "⏳ Pending") if pre else "⏳ Pending"

        tune_f1 = tune.get("f1_macro") if tune else None
        tune_acc = tune.get("accuracy") if tune else None
        tune_prec = tune.get("precision_macro") if tune else None
        tune_rec = tune.get("recall_macro") if tune else None
        tune_lb = tune.get("kaggle_public_lb") if tune else None
        tune_status = tune.get("status", "⏳ Pending") if tune else "⏳ Pending"

        delta = None
        eval_note = "Chưa thực nghiệm"
        if pre_f1 is not None and tune_f1 is not None:
            delta = tune_f1 - pre_f1
            eval_note = f"Tăng +{delta*100:.2f}%" if delta >= 0 else f"Giảm {delta*100:.2f}%"
        elif pre_f1 is not None:
            eval_note = "Chờ tuning"
        elif tune_f1 is not None:
            eval_note = "Chỉ có tuning"

        data.append({
            "stt": stt, "name": name, "type": mtype,
            "pre": {"f1": pre_f1, "acc": pre_acc, "prec": pre_prec, "rec": pre_rec, "lb": pre_lb, "status": pre_status},
            "tune": {"f1": tune_f1, "acc": tune_acc, "prec": tune_prec, "rec": tune_rec, "lb": tune_lb, "status": tune_status},
            "delta": delta, "eval_note": eval_note
        })

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    md = f"""# 📊 BẢNG TỔNG HỢP TOÀN BỘ 18 MÔ HÌNH THỰC NGHIỆM (MASTER LEADERBOARD)
## ĐỒ ÁN MÔN HỌC DS102 - NHẬN DIỆN BÌNH LUẬN RÁC (SPAM DETECTION)

*Cập nhật tự động lần cuối:* `{now_str}`

---

## 🏆 BẢNG XẾP HẠNG TOÀN DIỆN 18 MÔ HÌNH

| STT | Tên mô hình / Thử nghiệm | Giai đoạn (Stage) | F1-macro (Dev) | Accuracy | Precision (Macro) | Recall (Macro) | Kaggle Public LB | Trạng thái |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for item in data:
        stt = item['stt']
        name = item['name']
        pre = item['pre']
        tune = item['tune']

        md += f"| **{stt}** | **{name}** | Pre-tuning | {format_num(pre['f1'], True)} | {format_num(pre['acc'], True)} | {format_num(pre['prec'], True)} | {format_num(pre['rec'], True)} | {format_num(pre['lb'])} | {pre['status']} |\n"
        md += f"| | | Tuning | {format_num(tune['f1'], True)} | {format_num(tune['acc'], True)} | {format_num(tune['prec'], True)} | {format_num(tune['rec'], True)} | {format_num(tune['lb'])} | {tune['status']} |\n"

    md += r"""
---

## 📈 SO SÁNH MỨC ĐỘ CẢI THIỆN ($\Delta_{\\text{F1}}$: TUNING VS PRE-TUNING)

| STT | Tên mô hình / Thử nghiệm | Phân nhóm | Pre-tuning F1 | Tuning F1 | Mức tăng trưởng ($\Delta$) | Đánh giá tác động |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
"""
    for item in data:
        stt = item['stt']
        name = item['name']
        mtype = item['type']
        pre_f1_str = format_num(item['pre']['f1'], True)
        tune_f1_str = format_num(item['tune']['f1'], True)
        delta_str = f"+{item['delta']*100:.2f}%" if item['delta'] is not None and item['delta'] >= 0 else (f"{item['delta']*100:.2f}%" if item['delta'] is not None else "`--`")
        eval_note = item['eval_note']

        md += f"| {stt} | {name} | {mtype} | {pre_f1_str} | {tune_f1_str} | {delta_str} | {eval_note} |\n"

    with open(master_file, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"Đã cập nhật thành công {master_file}!")

def export_dashboard_json():
    """Tự động xuất file dashboard_data.json để cấp dữ liệu thời gian thực cho project/docs/training_dashboard.html"""
    docs_dir = BASE_DIR.parent / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    dashboard_file = docs_dir / "dashboard_data.json"

    models_data = []

    # 1. Single models
    for m in CATEGORIES["Single models"]["models"]:
        if m in ["Complement Naive Bayes", "Linear SVM", "Logistic Regression", "Random Forest", "LightGBM", "CatBoost"]:
            cat = "Classical ML"
        elif m in ["CNN", "LSTM", "GRU"]:
            cat = "Deep Learning"
        else:
            cat = "Transformer"

        pre = load_metrics(BASE_DIR / "Single models", m, "pretuning") or {}
        tune = load_metrics(BASE_DIR / "Single models", m, "tuning") or {}
        status = "✅ Completed" if tune.get("status") == "✅ Completed" else ("⏳ Pre-tuning done" if pre.get("status") == "✅ Completed" else "⏳ Pending")

        models_data.append({
            "name": m,
            "category": cat,
            "pre_f1": pre.get("f1_macro"),
            "tune_f1": tune.get("f1_macro"),
            "accuracy": tune.get("accuracy") or pre.get("accuracy"),
            "kaggle": tune.get("kaggle_public_lb") or pre.get("kaggle_public_lb"),
            "status": status
        })

    # 2. Feature fusion
    for m in CATEGORIES["Feature fusion"]["models"]:
        pre = load_metrics(BASE_DIR / "Feature fusion", m, "pretuning") or {}
        tune = load_metrics(BASE_DIR / "Feature fusion", m, "tuning") or {}
        status = "✅ Completed" if tune.get("status") == "✅ Completed" else ("⏳ Pre-tuning done" if pre.get("status") == "✅ Completed" else "⏳ Pending")

        models_data.append({
            "name": m,
            "category": "Feature Fusion",
            "pre_f1": pre.get("f1_macro"),
            "tune_f1": tune.get("f1_macro"),
            "accuracy": tune.get("accuracy") or pre.get("accuracy"),
            "kaggle": tune.get("kaggle_public_lb") or pre.get("kaggle_public_lb"),
            "status": status
        })

    # 3. Top 10 Ensemble
    for m in CATEGORIES["Ensemble"]["models"]:
        code = m.split(" - ")[0]
        pre = load_metrics(BASE_DIR / "Ensemble", m, "pretuning") or {}
        tune = load_metrics(BASE_DIR / "Ensemble", m, "tuning") or {}
        status = "✅ Completed" if tune.get("status") == "✅ Completed" else ("⏳ Pre-tuning done" if pre.get("status") == "✅ Completed" else "⏳ Pending")

        models_data.append({
            "name": code,
            "full_name": m,
            "category": "Ensemble",
            "pre_f1": pre.get("f1_macro"),
            "tune_f1": tune.get("f1_macro"),
            "accuracy": tune.get("accuracy") or pre.get("accuracy"),
            "kaggle": tune.get("kaggle_public_lb") or pre.get("kaggle_public_lb"),
            "status": status
        })

    existing_data = {}
    if dashboard_file.exists():
        try:
            with open(dashboard_file, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
        except Exception:
            pass

    payload = {
        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "current_running": existing_data.get("current_running"),
        "active_progress": existing_data.get("active_progress"),
        "terminal_logs": existing_data.get("terminal_logs"),
        "models": models_data,
        "total_models": len(models_data),
        "completed_models": sum(1 for m in models_data if m.get("status") == "✅ Completed")
    }

    with open(dashboard_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Đã cập nhật thành công {dashboard_file}!")

    # Cập nhật embedded fallback trong training_dashboard.html để mở trực tiếp file:// vẫn có dữ liệu mới nhất
    html_file = docs_dir / "training_dashboard.html"
    if html_file.exists():
        import re
        with open(html_file, "r", encoding="utf-8") as f:
            html_content = f.read()
        fallback_js = f"window.FALLBACK_DATA = {json.dumps(payload, ensure_ascii=False)};"
        if "window.FALLBACK_DATA = " in html_content:
            html_content = re.sub(r"window\.FALLBACK_DATA = \{.*?\};", fallback_js, html_content, flags=re.DOTALL)
        else:
            html_content = html_content.replace("<script>", f"<script>\n    {fallback_js}")
        with open(html_file, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"Đã đồng bộ embedded snapshot vào {html_file}!")

def main():
    for cat_name, config in CATEGORIES.items():
        generate_summary_for_category(cat_name, config)
    generate_master_docs_summary()
    export_dashboard_json()

if __name__ == "__main__":
    main()
