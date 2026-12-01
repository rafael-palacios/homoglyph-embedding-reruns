#!/usr/bin/env python3
"""Round-5 CPU analyses (no GPU): fusion fitted on the validation split, and the sizes of every split.

1. Fusion of visual and string evidence fitted on validation pairs (fusion_val.csv, fusion_val_runs.csv)
   Replaces the round-4 fusion of round4_cpu.py, whose combiner was cross-fitted on the two halves of the
   test split. The string-edit baseline (gradient boosting on the character_set_edit features) is trained on
   the full training split of each partition, as in round4_cpu.py, and scores the validation and the test
   pairs. For every visual run, a logistic regression on the two scores (probabilities mapped to logits,
   standardized with validation statistics) is fitted on the validation split of the run's own data, using
   the run's validation scores (make_jobs.py r5_validation, evals/validation/), and applied once to the test
   split, which is used for nothing else. Visual, string and fused scores are compared on the same test
   pairs. The validation split also selected the checkpoint of each visual run, so its visual scores are
   slightly optimistic; this can only make the combiner rely more on the visual score.

2. Sizes of every split (split_counts.csv)
   For every dataset and partition and split: pairs, positives, negatives, distinct reference names,
   references with exactly nine positives and five negatives, and distinct candidates. For the test split
   also the pairs whose reference name occurs in the training split as a candidate, which together with the
   candidate counts of overlap.csv accounts for the share of test pairs with a training string.

Writes $WORK/results/{fusion_val,fusion_val_runs,split_counts}.csv and prints a report.

Example:
  python round5_cpu.py
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from round4_cpu import FAMILIES, metrics, to_feature  # noqa: E402
from shortcut_baseline import features  # noqa: E402

SPLITS = ("train", "validation", "test")


def split_counts(work: Path, family: str, partition: int) -> list[dict]:
    folder = work / "data" / f"{family}_p{partition}"
    if not (folder / "test.pkl").exists():
        return []
    rows = {s: common.read_rows(folder / f"{s}.pkl") for s in SPLITS}
    train_candidates = {c for c, _, _ in rows["train"]}
    out = []
    for s in SPLITS:
        r = rows[s]
        pos, neg = Counter(), Counter()
        for c, ref, y in r:
            (pos if y == 1 else neg)[ref] += 1
        refs = set(pos) | set(neg)
        row = {"family": family, "partition": partition, "split": s, "pairs": len(r),
               "positives": sum(pos.values()), "negatives": sum(neg.values()), "references": len(refs),
               "references_9_5": sum(pos[x] == 9 and neg[x] == 5 for x in refs),
               "distinct_candidates": len({c for c, _, _ in r})}
        if s == "test":
            row["test_pairs_reference_is_train_candidate"] = sum(ref in train_candidates for _, ref, _ in r)
        out.append(row)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--partitions", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--work", default=None)
    args = ap.parse_args()
    work = common.work_root(args.work)
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)

    # 2. Split sizes (cheap, first)
    counts = pd.DataFrame([c for f in args.families for p in args.partitions for c in split_counts(work, f, p)])
    counts.to_csv(res / "split_counts.csv", index=False)
    print("Sizes of every split")
    print(counts.to_string(index=False), flush=True)

    # String-edit baseline per partition, scored on validation and test
    string_scores = {}
    for family in args.families:
        for p in args.partitions:
            folder = work / "data" / f"{family}_p{p}"
            if not (folder / "train.pkl").exists():
                continue
            train = common.read_rows(folder / "train.pkl")
            model = HistGradientBoostingClassifier(random_state=0).fit(
                features(train, "character_set_edit"), np.array([r[2] for r in train]))
            for split in ("validation", "test"):
                rows = common.read_rows(folder / f"{split}.pkl")
                string_scores[(family, p, split)] = (
                    model.predict_proba(features(rows, "character_set_edit"))[:, 1], np.array([r[2] for r in rows]))
            print(f"{family}_p{p}: string-edit validation ROC-AUC "
                  f"{metrics(*string_scores[(family, p, 'validation')][::-1])['roc_auc']:.5f}, test "
                  f"{metrics(*string_scores[(family, p, 'test')][::-1])['roc_auc']:.5f}", flush=True)

    # 1. Fusion fitted on validation, applied to test
    fusion, missing = [], []
    for path in sorted((work / "runs").glob("*_p*/*/seed*/evals/test/scores.npy")):
        run = path.parents[2]
        data, model = run.parent.parent.name, run.parent.name
        family, _, part = data.rpartition("_p")
        p = int(part)
        if "__" in model or family not in args.families or p not in args.partitions:
            continue
        if (family, p, "test") not in string_scores:
            continue
        val = run / "evals" / "validation"
        if not (val / "scores.npy").exists():
            missing.append(str(run))
            continue
        s_str_v, y_v = string_scores[(family, p, "validation")]
        s_str_t, y_t = string_scores[(family, p, "test")]
        for split, folder, y in (("validation", val, y_v), ("test", path.parent, y_t)):
            if not np.array_equal(np.load(folder / "labels.npy"), y):
                raise SystemExit(f"labels of {folder} do not match {data}/{split}.pkl")
        s_vis_v = np.load(val / "scores.npy").astype(np.float64)
        s_vis_t = np.load(path).astype(np.float64)
        x_v = np.column_stack([to_feature(s_vis_v), to_feature(s_str_v)])
        x_t = np.column_stack([to_feature(s_vis_t), to_feature(s_str_t)])
        mu, sd = x_v.mean(0), x_v.std(0) + 1e-12
        lr = LogisticRegression(max_iter=1000).fit((x_v - mu) / sd, y_v)
        fused = lr.decision_function((x_t - mu) / sd)
        row = {"family": family, "partition": p, "model": model, "seed": int(run.name.removeprefix("seed")),
               "validation_pairs": len(y_v), "coef_visual": lr.coef_[0, 0], "coef_string": lr.coef_[0, 1]}
        for name, s in (("visual", s_vis_t), ("string", s_str_t), ("fused", fused)):
            row.update({f"{name}_{k}": v for k, v in metrics(y_t, s).items()})
        fusion.append(row)
    if missing:
        print(f"\n{len(missing)} runs have no validation scores (run make_jobs.py r5_validation), e.g. {missing[0]}")
    fusion = pd.DataFrame(fusion)
    fusion.to_csv(res / "fusion_val_runs.csv", index=False)
    cols = [c for c in fusion.columns if c.startswith(("visual_", "string_", "fused_", "coef_"))]
    g = fusion.groupby(["family", "model"])[cols]
    summary = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).join(g.size().rename("runs")).reset_index()
    summary.to_csv(res / "fusion_val.csv", index=False)

    print("\nFusion (logistic regression fitted on the validation split, applied to the test split; mean over runs)")
    for _, r in summary.iterrows():
        print(f"  {r.family:16s} {r.model:24s} ROC-AUC visual {r.visual_roc_auc_mean:.5f}  string "
              f"{r.string_roc_auc_mean:.5f}  fused {r.fused_roc_auc_mean:.5f} (s.d. {r.fused_roc_auc_sd:.5f})   "
              f"TPR@0.1%FPR {r['visual_tpr_at_fpr_0.001_mean']:.4f} / {r['string_tpr_at_fpr_0.001_mean']:.4f} / "
              f"{r['fused_tpr_at_fpr_0.001_mean']:.4f}   TPR@1%FPR fused {r['fused_tpr_at_fpr_0.01_mean']:.4f} "
              f"(n={int(r.runs)})")
    print(f"\nwrote {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
