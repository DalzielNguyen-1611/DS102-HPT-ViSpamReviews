"""Bước 1: Gộp train+dev (15,896 mẫu), khóa 5-fold StratifiedKFold và huấn luyện LinearSVC hiệu chuẩn."""

import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, precision_recall_fscore_support

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "dataset"
RES_DIR = ROOT / "results" / "Feature fusion" / "LinearSVM_15896"
RES_DIR.mkdir(parents=True, exist_ok=True)

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf]")
REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}", re.IGNORECASE)
WORD_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).lower().strip()).strip()


def repeat_char_len(s: str) -> int:
    return sum(len(m.group(0)) for m in REPEAT_CHAR_RE.finditer(s))


def jaccard_sim(a: str, b: str) -> float:
    ta = set(WORD_TOKEN_RE.findall(str(a).lower()))
    tb = set(WORD_TOKEN_RE.findall(str(b).lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def extract_num_features(df: pd.DataFrame) -> np.ndarray:
    raw_cmt = df["comment"].fillna("").astype(str)
    char_len = raw_cmt.str.len().values.astype(np.float64)
    word_len = raw_cmt.str.split().str.len().values.astype(np.float64)
    upper_cnt = raw_cmt.str.findall(r"[A-ZÀ-Ỹ]").str.len().values.astype(np.float64)
    upper_ratio = np.where(char_len > 0, upper_cnt / char_len, 0.0)
    rep_cnt = np.array([repeat_char_len(s) for s in raw_cmt], dtype=np.float64)
    repeat_char_ratio = np.where(char_len > 0, rep_cnt / char_len, 0.0)
    has_url = raw_cmt.str.contains(URL_RE, regex=True).astype(np.float64).values
    emoji_count = raw_cmt.str.findall(EMOJI_RE).str.len().values.astype(np.float64)
    desc_jacc = np.array([jaccard_sim(c, d) for c, d in zip(raw_cmt, df["description"].fillna(""))], dtype=np.float64)

    num_sold = df["num_sold"].clip(lower=0).fillna(0).values.astype(np.float64)
    num_review = df["num_review"].clip(lower=0).fillna(0).values.astype(np.float64)
    rating = df["rating"].fillna(5.0).values.astype(np.float64)
    ratio = num_review / (num_sold + 1.0)

    X_num = np.column_stack([
        rating,
        np.log1p(num_sold),
        np.log1p(num_review),
        ratio,
        char_len,
        word_len,
        upper_ratio,
        repeat_char_ratio,
        has_url,
        emoji_count,
        desc_jacc,
    ])
    return np.nan_to_num(X_num, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    tr_df = pd.read_csv(DATA_DIR / "ds102_train.csv").assign(source="train")
    dv_df = pd.read_csv(DATA_DIR / "ds102_dev.csv").assign(source="dev")
    test_df = pd.read_csv(DATA_DIR / "ds102_test.csv")

    full_df = pd.concat([tr_df, dv_df], ignore_index=True)
    y = full_df["spam_label"].values.astype(np.int64)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = np.zeros(len(full_df), dtype=np.int64)
    for k, (_, va_idx) in enumerate(skf.split(np.zeros(len(full_df)), y)):
        folds[va_idx] = k

    full_df["fold"] = folds
    folds_path = DATA_DIR / "folds_15896.csv"
    full_df.to_csv(folds_path, index=False)

    print("=== PHÂN BỐ LỚP THEO FOLD (15,896 MẪU) ===")
    ct = pd.crosstab(full_df["fold"], full_df["spam_label"])
    print(ct.to_string())

    texts_all = np.array([clean_text(s) for s in full_df["comment"].fillna("")])
    texts_test = np.array([clean_text(s) for s in test_df["comment"].fillna("")])
    X_num_all = extract_num_features(full_df)
    X_num_test = extract_num_features(test_df)

    oof_probs = np.zeros((len(full_df), 4), dtype=np.float32)
    test_probs = np.zeros((len(test_df), 4), dtype=np.float32)

    print("\n=== HUẤN LUYỆN 5-FOLD CALIBRATED LINEARSVC ===")
    for k in range(5):
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]

        wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True)
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=60000, sublinear_tf=True)
        sc = StandardScaler()

        X_tr = hstack([wv.fit_transform(texts_all[tr_idx]), cv.fit_transform(texts_all[tr_idx]), csr_matrix(sc.fit_transform(X_num_all[tr_idx]))]).tocsr()
        X_va = hstack([wv.transform(texts_all[va_idx]), cv.transform(texts_all[va_idx]), csr_matrix(sc.transform(X_num_all[va_idx]))]).tocsr()
        X_ts = hstack([wv.transform(texts_test), cv.transform(texts_test), csr_matrix(sc.transform(X_num_test))]).tocsr()

        base_svc = LinearSVC(C=0.5, class_weight="balanced", random_state=SEED, max_iter=5000)
        cal_svc = CalibratedClassifierCV(base_svc, method="sigmoid", cv=3)
        cal_svc.fit(X_tr, y[tr_idx])

        vp = cal_svc.predict_proba(X_va)
        oof_probs[va_idx] = vp.astype(np.float32)
        test_probs += cal_svc.predict_proba(X_ts).astype(np.float32) / 5.0

        f_pred = np.argmax(vp, axis=1)
        mf1 = f1_score(y[va_idx], f_pred, average="macro", zero_division=0)
        _, _, fc, _ = precision_recall_fscore_support(y[va_idx], f_pred, labels=[0, 1, 2, 3], zero_division=0)
        print(f"Fold {k}: Macro-F1 = {mf1:.4f} | F1 từng lớp = {[round(float(x), 4) for x in fc]}")

    npz_path = RES_DIR / "svm_5fold_probs.npz"
    np.savez(npz_path, oof_probs=oof_probs, test_probs=test_probs, y_true=y, folds=folds)

    sub_pred = np.argmax(test_probs, axis=1).astype(int)
    sub_df = pd.DataFrame({"ID": test_df["id"].values, "spam_label": sub_pred})
    assert len(sub_df) == 3974
    assert list(sub_df.columns) == ["ID", "spam_label"]
    assert (sub_df["ID"].values == test_df["id"].values).all()
    assert not sub_df["spam_label"].isna().any()
    assert set(sub_df["spam_label"].unique()).issubset({0, 1, 2, 3})

    sub_path = RES_DIR / "sub_svm_5fold.csv"
    sub_df.to_csv(sub_path, index=False)

    oof_pred = np.argmax(oof_probs, axis=1)
    oof_mf1 = f1_score(y, oof_pred, average="macro", zero_division=0)
    _, _, oof_fc, _ = precision_recall_fscore_support(y, oof_pred, labels=[0, 1, 2, 3], zero_division=0)
    test_dist = [int((sub_pred == c).sum()) for c in range(4)]

    print("\n=== TỔNG KẾT LINEARSVC 5-FOLD (15,896 MẪU) ===")
    print(f"OOF Macro-F1 tổng thể: {oof_mf1:.4f}")
    print(f"F1 từng lớp (0,1,2,3): {[round(float(x), 4) for x in oof_fc]}")
    print(f"Phân bố nhãn Test (sub_svm_5fold.csv): {test_dist}")
    print(f"Đã lưu folds : {folds_path}")
    print(f"Đã lưu probs : {npz_path}")
    print(f"Đã lưu submit: {sub_path}")


if __name__ == "__main__":
    main()
