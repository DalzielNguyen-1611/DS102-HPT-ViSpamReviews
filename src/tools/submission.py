"""Reconstruct the team override or the final CSV from trusted local artifacts."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FUSION = ROOT / "results" / "Feature fusion"
ENSEMBLE = ROOT / "results" / "Ensemble"
MEGA = ENSEMBLE / "Mega_Blend"
TEST = ROOT / "dataset" / "ds102_test.csv"
TEAM = ENSEMBLE / "submission_blend_5way_f1_7616.csv"
STACK = FUSION / "Final_Ensemble_15896" / "final_stack_probs.npz"
ANCHOR = ENSEMBLE / "step2_anchor_080214_e15_override_075.csv"
PHO = (FUSION / "E15_PhoBERT_Fusion" / "e15_a_test_probs.npz",
       ENSEMBLE / "E17_GroupCV" / "e17_a_test_probs.npz")
COMMON = (TEST, MEGA / "cached_mega_probs.npz", MEGA / "mega_blend_results.json")
OUTPUTS = {
    "team072": MEGA / "submission_blend_target_080_thresh_072.csv",
    "replay": ROOT / "outputs" / "sub_final_3_blend_anchor_tiebreak.csv",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=OUTPUTS)
    parser.add_argument("--check", action="store_true", help="Check input paths only")
    parser.add_argument("--out", type=Path, help="New CSV path (never overwrites)")
    args = parser.parse_args()
    inputs = COMMON + ((TEAM,) if args.stage == "team072" else (STACK, ANCHOR, *PHO))
    missing = [str(p.relative_to(ROOT)) for p in inputs if not p.is_file()]
    if missing:
        sys.exit("Missing local inputs:\n  " + "\n  ".join(missing))
    if args.check:
        print("All required paths exist. No model or data was loaded.")
        return
    output = args.out or OUTPUTS[args.stage]
    if output.exists():
        sys.exit(f"File exists: {output}. Choose a new path with --out.")

    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(ROOT / "src" / "Feature fusion"))
    import step4_final_stack_and_blend as pipeline

    test = pd.read_csv(TEST, dtype={"id": str, "ID": str})
    ids = test["ID" if "ID" in test else "id"]
    pipeline.require(len(ids) == 3974 and ids.is_unique and ids.notna().all(), "Invalid Test IDs")
    ids = ids.to_numpy(dtype=str)
    if args.stage == "team072":
        # Historical team_blend_top1.py uses the raw weighted sum at this stage.
        import json
        weights = json.loads(COMMON[2].read_text(encoding="utf-8"))["ultra_mega_blend_6"]["weights"]
        base = pipeline.read_submission(TEAM, ids)
        with np.load(COMMON[1], allow_pickle=True) as data:
            pipeline.require(np.array_equal(data["test_ids"].astype(str), ids), "Mega ID mismatch")
            ultra = sum(w * data["test_" + name] for name, w in weights.items())
        pipeline.require(ultra.shape == (len(ids), 4) and np.isfinite(ultra).all(), "Invalid blend")
        labels = np.where(ultra.max(axis=1) >= 0.72, ultra.argmax(axis=1), base)
    else:
        # Require both PhoBERT files and the six-model blend. No fallback mixture.
        with np.load(STACK, allow_pickle=False) as data:
            stack, scale = data["P_stack_test"], data["m_final"]
        pipeline.require(stack.shape == (len(ids), 4) and np.isfinite(stack).all()
                         and (stack >= 0).all() and np.allclose(stack.sum(1), 1, atol=1e-3),
                         "Invalid stack probabilities")
        pipeline.require(scale.shape == (4,) and np.isfinite(scale).all() and (scale > 0).all(),
                         "Invalid class multipliers")
        anchor = pipeline.read_submission(ANCHOR, ids)
        pho = np.mean([pipeline.read_legacy_phobert(p, ids) for p in PHO], axis=0)
        ultra = pipeline.optional_mega(ids)
        pipeline.require(ultra is not None, "Missing six-model blend")
        blend = (0.72 * stack + 0.14 * pho + 0.14 * ultra) / (0.72 + 0.14 + 0.14)
        gate = blend.max(axis=1) < 0.55
        scores = blend.copy()
        scores[gate] = 0.75 * blend[gate] + 0.25 * np.eye(4)[anchor[gate]]
        labels = (scores * scale).argmax(axis=1)
        changes = np.count_nonzero(labels != (blend * scale).argmax(axis=1))
        print(f"Anchor active: {gate.sum()} | Labels changed: {changes}")

    frame = pd.DataFrame({"ID": ids, "spam_label": labels})
    pipeline.validate_submission(frame, ids, output.name)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, mode="x")
    print(f"Wrote {len(frame)} rows to {output}")


if __name__ == "__main__":
    main()
