"""Check HPT's saved predictions using NumPy only. No training or network access."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PACK = RESULTS / "verification"
CONFIG = ROOT / "res/Ensemble/Mega_Blend/mega_blend_results.json"
N_TRAIN, N_DEV, N_TEST = 14306, 1590, 3974


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load(name):
    with np.load(PACK / (name + ".npz"), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def probs(values, n):
    p = values.astype(np.float64)
    check(p.shape == (n, 4) and np.isfinite(p).all() and p.min() >= 0
          and p.max() <= 1 and np.allclose(p.sum(1), 1, atol=1e-3, rtol=0),
          f"Invalid probability matrix, expected ({n}, 4)")
    return p


def normalize(p):
    return p / p.sum(axis=1, keepdims=True)


def six_model_blend(data, n, config):
    weights = config["weights"]
    check(len(weights) == 6 and min(weights.values()) > 0
          and np.isclose(sum(weights.values()), 1, atol=1e-4), "Invalid weights")
    return sum(w * probs(data[name], n) for name, w in weights.items())


def replay(config, template, out):
    data = load("final_test")
    ref = json.loads((PACK / "reference.json").read_text(encoding="utf-8"))
    stack = probs(data["stack"], N_TEST)
    pho = np.mean([normalize(probs(data[k], N_TEST)) for k in ("E15-A", "E17-A")], axis=0)
    six = normalize(six_model_blend(data, N_TEST, config))
    mix = 0.72 * stack + 0.14 * pho + 0.14 * six
    scale = data["scale"]
    check(scale.shape == (4,) and np.isfinite(scale).all() and min(scale) > 0,
          "Invalid class multipliers")
    before = (mix * scale).argmax(axis=1)
    gate = mix.max(axis=1) < 0.55
    anchor = data["anchor_active"]
    check(gate.sum() == 159 and anchor.shape == (159,) and anchor.dtype == np.uint8
          and anchor.max() < 4, "Invalid anchor data or unexpected gate count")
    mix[gate] = 0.75 * mix[gate] + 0.25 * np.eye(4)[anchor]
    pred = (mix * scale).argmax(axis=1).astype(np.uint8)
    changed = np.count_nonzero(pred != before)
    check(changed == 56 and hashlib.sha256(pred.tobytes()).hexdigest() == ref["predictions_uint8"],
          "Predictions differ from the archived submission")
    print(f"Test OK | {len(pred)} predictions | anchor {gate.sum()} | changed {changed}")
    if template:
        ids = [r["ID"] for r in rows(template)]
        check(len(ids) == len(set(ids)) == N_TEST and all(ids), "Invalid template IDs")
        pairs = "".join(f"{i},{v}\n" for i, v in zip(ids, pred)).encode("utf-8")
        check(hashlib.sha256(pairs).hexdigest() == ref["submission_pairs"],
              "ID order or labels differ from the archived ID/label pairs")
        print("All ID/label pairs match the reference digest.")
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("x", encoding="utf-8", newline="") as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(["ID", "spam_label"])
                writer.writerows(zip(ids, pred))
            print(f"Created {out}")


def labels(folder, split, n):
    y = np.array([int(r["spam_label"]) for r in rows(folder / f"ds102_{split}.csv")])
    check(y.shape == (n,) and set(y) == set(range(4)), f"Invalid {split} labels")
    return y


def metrics(y, p):
    # Rows are true classes, columns are argmax predictions.
    cm = np.bincount(4 * y + p.argmax(axis=1), minlength=16).reshape(4, 4)
    support = cm.sum(axis=1)
    f1 = 2 * cm.diagonal() / np.maximum(support + cm.sum(axis=0), 1)
    return f1.mean(), cm.trace() / len(y), f1, np.average(f1, weights=support)


def compare(actual, expected, description, tol=1e-10):
    if not np.allclose(actual, np.asarray(expected, dtype=float), atol=tol, rtol=0):
        raise ValueError(f"{description} differs. Check CSV order and file version. "
                         f"Computed {actual}, expected {expected}")


def check_dev(dev, config):
    data = load("single_dev")
    table = rows(PACK / "dev_comparison.csv")
    check(len(table) == len(data) == 28 and set(data) == {r["model"] for r in table},
          "Unexpected Dev model list")
    differences = 0
    for r in table:
        name = r["model"]
        result = metrics(dev, probs(data[name], N_DEV))[:2]
        compare(result, [r["cache_macro_f1"], r["cache_accuracy"]], name)
        old = [float(r[k]) for k in ("metrics_json_macro_f1", "metrics_json_accuracy")]
        same = np.allclose(result, old, atol=0.0000500001, rtol=0)
        check(r["status"] == ("match" if same else "different"), f"Status mismatch for {name}")
        differences += int(not same)
        print(f"Dev {name:30} F1 {result[0]:.5f}  Acc {result[1]:.5f}  "
              f"metrics.json {r['status']}")
    print(f"Dev OK | 28 cache scores verified | {differences} historical differences")
    components = load("six_dev")
    for name in config["models"]:
        macro, acc = metrics(dev, probs(components[name], N_DEV))[:2]
        print(f"Six-model component {name:10} F1 {macro:.5f}  Acc {acc:.5f}")
    p = six_model_blend(components, N_DEV, config)
    scores = metrics(dev, p)[:2]
    compare(scores, [config["dev_f1"], config["dev_acc"]], "Six-model Dev", 0.0000500001)
    print(f"Six-model Dev OK | Macro-F1 {scores[0]:.5f}")


def check_phobert(train):
    data = load("phobert_oof")
    for group, path, configs in (("E15", "phobert-e15/E15_fold_metrics.csv", "ABCD"),
                                 ("E17", "phobert-e17/E17_PhoBERT_metrics.csv", "A")):
        folds = data[group + "_folds"]
        check(folds.shape == train.shape and set(folds) == set(range(1, 6)), group)
        table = rows(RESULTS / path)
        for config in configs:
            name = group + "-" + config
            p = probs(data[name], N_TRAIN)
            for k in range(1, 6):
                r, = [r for r in table if r.get("Cau_hinh", "A") == config and int(r["Fold"]) == k]
                mask = folds == k
                macro, acc, f1, weighted = metrics(train[mask], p[mask])
                actual, expected = [macro, acc], [r["Macro_F1"], r["Accuracy"]]
                if group == "E15":
                    actual.extend([weighted, *f1])
                    expected.extend([r["Weighted_F1"], *(r[f"F1_Lop{i}"] for i in range(4))])
                else:
                    check(mask.sum() == int(r["So_mau"]), f"{name} fold {k} size")
                compare(actual, expected, f"{name} fold {k}", 0.0000500001)
            print(f"{name} OK | 5 folds | pooled Macro-F1 {metrics(train, p)[0]:.5f}")


def check_stack(y):
    data = load("stack_oof")
    folds = data.pop("folds")
    check(folds.shape == y.shape and set(folds) == set(range(5)), "Invalid stack folds")
    table = rows(RESULTS / "stacking/oof_by_fold.csv")
    summary = rows(RESULTS / "stacking/oof_summary.csv")
    check(len(table) == 40 and len(summary) == len(data) == 8
          and set(data) == {r["model"] for r in summary}, "Incomplete stacking tables")
    compare(0.35 * data["Meta-A"] + 0.35 * data["Meta-B"] + 0.30 * data["Meta-C"],
            data["Tổ hợp Meta"], "Meta mixture")
    for r in summary:
        name = r["model"]
        p = probs(data[name], len(y))
        scores = []
        for k in range(5):
            row, = [x for x in table if x["model"] == name and int(x["fold"]) == k]
            mask = folds == k
            check(mask.sum() == int(row["n_reviews"]), f"{name} fold {k} size")
            macro, _, f1, _ = metrics(y[mask], p[mask])
            compare([macro, *f1], [row["macro_f1"], *(row[f"f1_class_{i}"] for i in range(4))],
                    f"{name} fold {k}")
            scores.append(macro)
        pooled, _, f1, _ = metrics(y, p)
        compare([np.mean(scores), np.std(scores, ddof=1), pooled, *f1],
                [r["macro_f1_fold_mean"], r["macro_f1_fold_sd"], r["macro_f1_pooled"],
                 *(r[f"f1_class_{i}_pooled"] for i in range(4))], name)
        display = "Meta blend" if name == "Tổ hợp Meta" else name
        print(f"{display} OK | 5 folds | pooled Macro-F1 {pooled:.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory with original Train and Dev CSVs")
    parser.add_argument("--template", type=Path, help="Original ds102_samplesubmission.csv")
    parser.add_argument("--out", type=Path, help="New submission CSV, requires --template")
    args = parser.parse_args()
    if args.out and not args.template:
        parser.error("--out requires --template")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))["ultra_mega_blend_6"]
    replay(config, args.template, args.out)
    if args.data:
        dev = labels(args.data, "dev", N_DEV)
        train = labels(args.data, "train", N_TRAIN)
        check_dev(dev, config)
        check_phobert(train)
        check_stack(np.concatenate([train, dev]))
    else:
        print("Use --data dataset to also score Dev and OOF predictions.")


if __name__ == "__main__":
    main()
