"""Train and export the final four-model stack from the locked folds."""

import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
ENSEMBLE = ROOT / "results" / "Ensemble"
FUSION = ROOT / "results" / "Feature fusion"
OUTPUT = FUSION / "Final_Ensemble_15896"
MEGA_DIR = ENSEMBLE / "Mega_Blend"
ANCHOR_PATH = ENSEMBLE / "step2_anchor_080214_e15_override_075.csv"
E15_E17_DEFAULT = ENSEMBLE / "E17_GroupCV" / "e15_e17_test_probs.npz"
LEGACY_PHOBERT_CACHES = (
    FUSION / "E15_PhoBERT_Fusion" / "e15_a_test_probs.npz",
    ENSEMBLE / "E17_GroupCV" / "e17_a_test_probs.npz",
)
BASE_MODELS = {
    "LinearSVM": "LinearSVM_15896/svm_5fold_probs.npz",
    "Qwen3-4B": "Qwen3_4B_QLoRA/qwen3_4b_5fold_probs.npz",
    "Gemma-3-4B": "Gemma3_4B_QLoRA/gemma3_4b_5fold_probs.npz",
    "ViSoBERT": "ViSoBERT_15896/visobert_5fold_probs.npz",
}
META_NAMES = ("Meta-A", "Meta-B", "Meta-C", "Tổ hợp Meta")
LOCKED_FOLDS = range(5)
CLASSES = np.arange(4)
SUBMISSION_COLUMNS = ["ID", "spam_label"]
EPSILON = 1e-12
URL = re.compile(r"https?://|www\.", re.IGNORECASE)
REPEATED = re.compile(r"(.)\1{2,}", re.DOTALL)
EMOJI = re.compile(
    r"[\U0001F1E6-\U0001F1FF]{2}|[0-9#*]\ufe0f?\u20e3|"
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u00A9\u00AE\u203C\u2049\u2122]"
    r"(?:\ufe0f|[\U0001F3FB-\U0001F3FF])?"
    r"(?:\u200d[\U0001F300-\U0001FAFF\u2600-\u27BF]"
    r"(?:\ufe0f|[\U0001F3FB-\U0001F3FF])?)*"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def probabilities(values, rows, name, *, normalize=True):
    values = np.asarray(values, dtype=np.float64)
    require(values.shape == (rows, 4), f"{name}: cần kích thước ({rows}, 4).")
    require(np.isfinite(values).all(), f"{name}: có giá trị NaN hoặc vô hạn.")
    row_sums = values.sum(axis=1, keepdims=True)
    is_probability = (
        values.min() >= 0
        and values.max() <= 1
        and np.allclose(row_sums, 1, atol=1e-3, rtol=0)
    )
    if not is_probability:
        print(f"  {name}: chuyển điểm thô thành xác suất bằng softmax.")
        return softmax(values, axis=1)
    return values / row_sums if normalize else values


def read_inputs():
    train = pd.read_csv(ROOT / "dataset" / "folds_15896.csv")
    test = pd.read_csv(ROOT / "dataset" / "ds102_test.csv", dtype={"id": str, "ID": str})
    id_column = "ID" if "ID" in test else "id"
    require(len(train) == 15896 and len(test) == 3974, "Sai số dòng của bộ dữ liệu.")
    require(id_column in test, "Thiếu cột ID trong bộ kiểm thử.")
    ids = test[id_column]
    require(ids.notna().all() and ids.is_unique, "ID kiểm thử bị thiếu hoặc trùng.")
    require(train["spam_label"].isin(CLASSES).all(), "Nhãn huấn luyện không hợp lệ.")
    require(set(train["fold"]) == set(LOCKED_FOLDS), "Cần đúng năm fold đã khóa.")
    y = train["spam_label"].to_numpy(dtype=int)
    folds = train["fold"].to_numpy(dtype=int)
    oof, test_probs = [], []
    for name, filename in BASE_MODELS.items():
        with np.load(FUSION / filename) as data:
            require(np.array_equal(data["y_true"], y), f"{name}: nhãn OOF sai thứ tự.")
            require(np.array_equal(data["folds"], folds), f"{name}: fold OOF sai thứ tự.")
            oof.append(probabilities(data["oof_probs"], len(y), f"{name} OOF"))
            test_probs.append(probabilities(data["test_probs"], len(test), f"{name} kiểm thử"))
    return train, test, ids, y, folds, np.stack(oof, axis=1), np.stack(test_probs, axis=1)


def f1_scores(y, labels):
    true_count = np.bincount(y, minlength=4)
    pred_count = np.bincount(labels, minlength=4)
    correct = np.bincount(y[y == labels], minlength=4)
    return 2 * correct / np.maximum(true_count + pred_count, 1)


def print_scores(title, names, y, predictions):
    print(f"\n{title}")
    print(f"{'Mô hình':<21} {'Macro-F1':>9}    F1 lớp 0    F1 lớp 1    F1 lớp 2    F1 lớp 3")
    for name, labels in zip(names, predictions):
        scores = f1_scores(y, labels)
        print(f"{name:<21} {scores.mean():9.5f} " + " ".join(f"{f1:11.5f}" for f1 in scores))


def product_similarities(comments, products):
    max_similarity = np.zeros(len(products))
    mean_top3 = np.zeros(len(products))
    for indices in products.groupby(products, sort=False).indices.values():
        count = len(indices)
        if count == 1:
            continue
        vectors = comments[indices]
        top_count = min(3, count - 1)
        for start in range(0, count, 128):
            stop = min(start + 128, count)
            similarity = (vectors[start:stop] @ vectors.T).toarray()
            similarity[np.arange(stop - start), np.arange(start, stop)] = -np.inf
            top = np.partition(similarity, count - top_count, axis=1)[:, -top_count:]
            max_similarity[indices[start:stop]] = top.max(axis=1)
            mean_top3[indices[start:stop]] = top.mean(axis=1)
    return max_similarity, mean_top3


def text_features(data):
    comment = data["comment"].fillna("").astype(str)
    description = data["description"].fillna("").astype(str)
    product = data["product_name"]
    normalized = comment.str.normalize("NFKC").str.casefold().str.split().str.join(" ")
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    vectors = vectorizer.fit_transform(pd.concat([normalized, description], ignore_index=True))
    comment_vectors = vectors[:len(data)]
    max_sim, mean_sim = product_similarities(comment_vectors, product)
    sold = pd.to_numeric(data["num_sold"], errors="coerce").clip(lower=0)
    reviews = pd.to_numeric(data["num_review"], errors="coerce").clip(lower=0)
    char_len = comment.str.len()
    analyzer = vectorizer.build_analyzer()
    jaccard = []
    for left, right in zip(normalized, description):
        left_tokens, right_tokens = set(analyzer(left)), set(analyzer(right))
        jaccard.append(len(left_tokens & right_tokens) / max(len(left_tokens | right_tokens), 1))
    return pd.DataFrame({
        "comment_desc_tfidf_cos": np.asarray(
            comment_vectors.multiply(vectors[len(data):]).sum(axis=1)
        ).ravel(),
        "max_sim_same_product": max_sim,
        "mean_top3_sim_same_product": mean_sim,
        "comment_freq_all": normalized.map(normalized.value_counts()),
        "product_review_count": product.map(product.value_counts()),
        "rating": pd.to_numeric(data["rating"], errors="coerce"),
        "log_num_sold": np.log1p(sold),
        "log_num_review": np.log1p(reviews),
        "review_to_sold_ratio": reviews / (sold + 1.0),
        "char_len": char_len,
        "word_len": comment.str.split().str.len(),
        "upper_ratio": comment.map(lambda value: sum(ch.isupper() for ch in value))
        / char_len.clip(lower=1),
        "repeat_char_ratio": comment.map(
            lambda value: sum(len(match.group()) for match in REPEATED.finditer(value))
        ) / char_len.clip(lower=1),
        "has_url": comment.str.contains(URL),
        "emoji_count": comment.str.count(EMOJI),
        "comment_desc_jaccard": jaccard,
    }).to_numpy(dtype=np.float64)


def make_features(train, test, oof, test_probs):
    columns = ["comment", "description", "product_name", "num_sold", "num_review", "rating"]
    data = pd.concat([train[columns], test[columns]], ignore_index=True)
    probs = np.concatenate([oof, test_probs])
    logs = np.log(np.clip(probs, EPSILON, 1))
    features = np.column_stack([
        text_features(data),
        probs.reshape(len(data), -1),
        logs.reshape(len(data), -1),
        -(probs * logs).sum(axis=2),
        probs.mean(axis=1),
        probs.std(axis=1),
    ])
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def fit_tree(x, y, folds, train_mask):
    try:
        from catboost import CatBoostClassifier
    except ImportError:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            max_depth=3, num_leaves=7, reg_lambda=10, random_state=42, verbosity=-1,
        ).fit(x[train_mask], y[train_mask])

    params = dict(
        depth=4, iterations=800, learning_rate=0.03, l2_leaf_reg=12,
        loss_function="MultiClass", auto_class_weights="SqrtBalanced",
        random_seed=42, verbose=0, allow_writing_files=False,
    )
    stop_mask = folds == folds[train_mask].min()
    fit_mask = train_mask & ~stop_mask
    pilot = CatBoostClassifier(**params, early_stopping_rounds=60)
    pilot.fit(x[fit_mask], y[fit_mask], eval_set=(x[stop_mask], y[stop_mask]))
    params["iterations"] = pilot.tree_count_
    return CatBoostClassifier(**params).fit(x[train_mask], y[train_mask])


def fit_blend(probs, y):
    true_class_probs = probs[np.arange(len(y)), :, y]

    def loss(log_weights):
        weights = softmax(np.r_[0.0, log_weights])
        assigned = np.einsum("ij,j->i", true_class_probs, weights)
        return -np.log(np.clip(assigned, EPSILON, 1)).mean()

    result = minimize(loss, np.zeros(3), method="Powell", bounds=[(-12, 12)] * 3)
    log_weights = result.x if result.success and result.fun <= loss(np.zeros(3)) else np.zeros(3)
    return softmax(np.r_[0.0, log_weights])


def meta_predictions(x, probs, y, folds, train_mask, predict_mask):
    linear = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, random_state=42))
    linear.fit(x[:len(y)][train_mask], y[train_mask])
    tree = fit_tree(x[:len(y)], y, folds, train_mask)
    weights = fit_blend(probs[:len(y)][train_mask], y[train_mask])
    a = linear.predict_proba(x[predict_mask])
    b = tree.predict_proba(x[predict_mask])
    c = np.einsum("nmc,m->nc", probs[predict_mask], weights)
    return np.stack([a, b, c, 0.35 * a + 0.35 * b + 0.30 * c])


def best_candidate(y, predictions):
    return max(range(len(META_NAMES)), key=lambda k: f1_scores(y, predictions[k].argmax(1)).mean())


def inner_predictions(x, probs, y, folds):
    # Each pair shares one fit. Keeping both folds out lets each serve as the
    # outer holdout while the other receives cross-fitted calibration scores.
    inner = np.full((5, len(META_NAMES), len(y), 4), np.nan)
    for first, second in combinations(LOCKED_FOLDS, 2):
        predict = (folds == first) | (folds == second)
        selected_folds = folds[predict]
        outputs = meta_predictions(
            x, probs, y, folds, ~predict, np.r_[predict, np.zeros(len(x) - len(y), dtype=bool)]
        )
        inner[first][:, folds == second] = outputs[:, selected_folds == second]
        inner[second][:, folds == first] = outputs[:, selected_folds == first]
        print(f"  Hoàn tất dự đoán nội bộ khi giữ riêng hai fold {first} và {second}.")
    return inner


def fit_multipliers(probs, y):
    def loss(multipliers):
        labels = (probs * np.r_[1.0, multipliers]).argmax(1)
        return -f1_scores(y, labels).mean()

    starts = (np.ones(3), np.array([1.6, 1.0, 1.0]), np.array([1.6, 1.3, 1.15]))
    best = starts[0]
    best_loss = loss(best)
    for start in starts:
        result = minimize(loss, start, method="Powell", bounds=[(0.5, 2.5)] * 3)
        candidate = np.clip(result.x, 0.5, 2.5)
        candidate_loss = loss(candidate)
        if candidate_loss < best_loss:
            best, best_loss = candidate, candidate_loss
    return np.r_[1.0, best]


def stack_and_calibrate(x, oof, test_probs, y, folds):
    probs = np.concatenate([oof, test_probs])
    outer = np.empty((len(META_NAMES), len(y), 4))
    test_sum = np.zeros((len(META_NAMES), len(test_probs), 4))
    for fold in LOCKED_FOLDS:
        validation = folds == fold
        predict = np.r_[validation, np.ones(len(test_probs), dtype=bool)]
        output = meta_predictions(x, probs, y, folds, ~validation, predict)
        n_validation = validation.sum()
        outer[:, validation] = output[:, :n_validation]
        test_sum += output[:, n_validation:]
        print(f"  Hoàn tất dự đoán OOF và kiểm thử cho fold {fold}.")

    print_scores("Kết quả OOF của tầng meta", META_NAMES, y, outer.argmax(2))
    chosen = best_candidate(y, outer)
    print(f"  Mô hình dùng để xuất bài nộp: {META_NAMES[chosen]}.")
    print("\nKiểm định lồng nhau ở tầng meta với bộ OOF gốc có sẵn")
    print("  Để kiểm định lồng nhau cả tầng gốc, cần huấn luyện lại các mô hình gốc trong từng fold ngoài.")
    inner = inner_predictions(x, probs, y, folds)
    nested_labels = np.empty(len(y), dtype=int)
    multipliers = []
    for fold in LOCKED_FOLDS:
        validation = folds == fold
        inner_oof = inner[fold][:, ~validation]
        inner_chosen = best_candidate(y[~validation], inner_oof)
        nested_mult = fit_multipliers(inner_oof[inner_chosen], y[~validation])
        nested_labels[validation] = (outer[inner_chosen, validation] * nested_mult).argmax(1)

        # Keep the exported multiplier on the scale of the single exported model.
        export_mult = nested_mult if chosen == inner_chosen else fit_multipliers(
            inner_oof[chosen], y[~validation]
        )
        multipliers.append(export_mult)
        print(f"  Fold {fold}: {META_NAMES[inner_chosen]}, hệ số kiểm định {nested_mult.round(4)}"
              f", hệ số xuất {export_mult.round(4)}.")
    print_scores("Kết quả OOF lồng nhau ở tầng meta", ["Sau hiệu chỉnh"], y, [nested_labels])
    final_mult = 0.85 * np.mean(multipliers, axis=0) + 0.15
    print(f"  Hệ số cuối cho {META_NAMES[chosen]}: {final_mult.round(4)}.")
    return outer[chosen], test_sum[chosen] / len(LOCKED_FOLDS), final_mult


def read_legacy_phobert(path, ids):
    if path.suffix.lower() == ".npy":
        print(f"  {path.name}: giả định thứ tự dòng trùng bộ kiểm thử vì tệp không chứa ID.")
        return probabilities(np.load(path, allow_pickle=False), len(ids), path.name)
    require(path.suffix.lower() == ".npz", f"{path.name}: cần tệp NPZ hoặc NPY.")
    with np.load(path, allow_pickle=False) as data:
        prob_key = next((key for key in ("test_probs", "test_logits") if key in data), None)
        if prob_key is None:
            require("row_idx" not in data and "oof_probs" not in data,
                    f"{path.name}: chỉ có dữ liệu OOF.")
            require("probs" in data, f"{path.name}: thiếu khóa xác suất hoặc điểm thô kiểm thử.")
            prob_key = "probs"
        id_key = next((key for key in ("test_ids", "ID", "id") if key in data), None)
        if id_key is not None:
            require(np.array_equal(data[id_key].astype(str), ids), f"{path.name}: ID sai thứ tự.")
        else:
            print(f"  {path.name}: giả định thứ tự dòng trùng bộ kiểm thử vì tệp không chứa ID.")
        return probabilities(data[prob_key], len(ids), path.name)


def optional_e15(paths, ids):
    if paths is None:
        paths = (E15_E17_DEFAULT,) if E15_E17_DEFAULT.is_file() else LEGACY_PHOBERT_CACHES
    available = []
    for path in paths:
        if path.is_file():
            available.append(read_legacy_phobert(path, ids))
        else:
            print(f"  Cảnh báo: thiếu tệp xác suất kiểm thử {path}.")
    if not available:
        return None
    print(f"  E15–E17: lấy trung bình xác suất của {len(available)} tệp kiểm thử.")
    return np.mean(available, axis=0)


def optional_mega(ids):
    path = MEGA_DIR / "cached_mega_probs.npz"
    if not path.is_file():
        print(f"  Cảnh báo: thiếu bộ xác suất Mega_Blend ({path}).")
        return None
    config_path = MEGA_DIR / "mega_blend_results.json"
    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)["ultra_mega_blend_6"]
    weights = config["weights"]
    models = config["models"]
    require(len(models) == 6 and set(models) == set(weights),
            "Cấu hình Ultra Mega Blend cần đúng sáu mô hình và trọng số tương ứng.")
    coefficients = np.array([weights[model] for model in models], dtype=float)
    require((coefficients > 0).all() and np.isclose(coefficients.sum(), 1, atol=1e-4),
            "Trọng số Ultra Mega Blend phải dương và có tổng gần bằng 1.")

    # This fixed local cache stores its test IDs as a NumPy object array.
    with np.load(path, allow_pickle=True) as data:
        require(np.array_equal(data["test_ids"].astype(str), ids), "ID Mega_Blend sai thứ tự.")
        missing = [model for model in models if f"test_{model}" not in data]
        require(not missing, f"Thiếu xác suất Ultra Mega Blend của {', '.join(missing)}.")
        # Apply the historical weights before correcting rounding drift in the mixture.
        blend = sum(
            weight * probabilities(data[f"test_{model}"], len(ids), model, normalize=False)
            for model, weight in zip(models, coefficients)
        )
    print("  Dùng trọng số gốc của Ultra Mega Blend cho sáu mô hình.")
    return probabilities(blend, len(ids), "Ultra Mega Blend")


def validate_submission(frame, ids, name):
    require(len(frame) == 3974 and list(frame.columns) == SUBMISSION_COLUMNS,
            f"{name}: sai số dòng hoặc tên cột.")
    require(frame.notna().all().all(), f"{name}: có giá trị bị thiếu.")
    require(np.array_equal(frame["ID"], ids), f"{name}: ID sai thứ tự.")
    require(pd.api.types.is_integer_dtype(frame["spam_label"]) and frame["spam_label"].isin(CLASSES).all(),
            f"{name}: nhãn phải là số nguyên từ 0 đến 3.")
    return frame["spam_label"].to_numpy()


def read_submission(path, ids):
    return validate_submission(pd.read_csv(path, dtype={"ID": str}), ids, path.name)


def export_submissions(stack_oof, stack_test, final_mult, y, folds, ids, e15_paths):
    print("\nTrộn xác suất kiểm thử và xuất bài nộp")
    anchor = read_submission(ANCHOR_PATH, ids)
    qwen = read_submission(FUSION / "Qwen3_4B_QLoRA" / "sub_qwen3_4b_5fold.csv", ids)
    weighted = [(0.72, stack_test), (0.14, optional_e15(e15_paths, ids)), (0.14, optional_mega(ids))]
    available = [(weight, probs) for weight, probs in weighted if probs is not None]
    blend = sum(weight * probs for weight, probs in available) / sum(weight for weight, _ in available)
    uncertain = blend.max(axis=1) < 0.55
    anchored = blend.copy()
    anchored[uncertain] = 0.75 * blend[uncertain] + 0.25 * np.eye(4)[anchor[uncertain]]

    entries = [
        ("sub_final_1_stack_pure.csv", stack_test),
        ("sub_final_2_blend_legacy.csv", blend),
        ("sub_final_3_blend_anchor_tiebreak.csv", anchored),
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT / "final_stack_probs.npz", P_stack_oof=stack_oof, P_stack_test=stack_test,
        m_final=final_mult, y_true=y, folds=folds,
    )
    validated = []
    for filename, probs in entries:
        labels = (probs * final_mult).argmax(1)
        path = OUTPUT / filename
        frame = pd.DataFrame({"ID": ids, "spam_label": labels})
        validate_submission(frame, ids, filename)
        frame.to_csv(path, index=False)
        validated.append(read_submission(path, ids))

    print(f"  Biến thể 3 đổi {np.count_nonzero(validated[2] != validated[1])} nhãn so với biến thể 2"
          f" trên {uncertain.sum()} dòng có độ tin cậy dưới 0,55.")
    print(f"\n{'Tệp bài nộp':<42} {'Số lượng lớp [0, 1, 2, 3]':<28}"
          f" {'Trùng mốc 0,80292':>18} {'Trùng Qwen 0,79489':>19}")
    for (filename, _), labels in zip(entries, validated):
        distribution = str(np.bincount(labels, minlength=4).tolist())
        print(f"{filename:<42} {distribution:<28} {(labels == anchor).mean():>17.2%}"
              f" {(labels == qwen).mean():>18.2%}")
    print(f"\nĐã lưu kết quả tại {OUTPUT}.")


def main():
    parser = argparse.ArgumentParser(
        description="Huấn luyện tầng meta, hiệu chỉnh theo fold và xuất ba bài nộp.",
        add_help=False,
    )
    parser.add_argument("-h", "--help", action="help", help="Hiện hướng dẫn sử dụng.")
    parser.add_argument(
        "--e15-e17", type=Path, nargs="+", metavar="TỆP",
        help="Một hoặc nhiều tệp NPZ/NPY chứa xác suất kiểm thử của E15–E17.",
    )
    args = parser.parse_args()
    train, test, ids, y, folds, oof, test_probs = read_inputs()
    print_scores(
        "So sánh Macro-F1 trên xác suất OOF có sẵn",
        (*BASE_MODELS, "Trung bình đều"), y,
        [*oof.argmax(2).T, oof.mean(1).argmax(1)],
    )
    print("\nTạo đặc trưng văn bản, sản phẩm và xác suất dự đoán.")
    x = make_features(train, test, oof, test_probs)
    print(f"Huấn luyện tầng meta với {x.shape[1]} đặc trưng và năm fold đã khóa.")
    stack_oof, stack_test, final_mult = stack_and_calibrate(x, oof, test_probs, y, folds)
    export_submissions(stack_oof, stack_test, final_mult, y, folds, ids, args.e15_e17)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
