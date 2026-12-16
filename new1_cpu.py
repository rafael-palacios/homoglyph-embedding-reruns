#!/usr/bin/env python3
"""CPU analyses for the new submission, round 1 (no GPU). Each section can be run alone with --only.

identical   Pairs whose candidate equals its reference (also after NFKC + casefold, and as UTS #39 skeletons),
            per dataset, partition, split and class. Woodbridge's own data labels some identical pairs as spoofs.
            Every finished run is re-scored without them (identical.csv, identical_effect.csv).
labels      Controlled negatives that may in fact be confusable with their reference: the substituted negative
            candidate has the same UTS #39 skeleton as the reference, or equals a spoof of that reference. Runs
            scored on the controlled test split are re-scored without them (ctrl_label_check.csv,
            ctrl_label_effect.csv).
thresholds  Operating points chosen on the validation split and applied unchanged to the test split and to
            every other evaluation of the run (other test split, unseen fonts, process names, held-out splits):
            thresholds for a validation FPR of 0.1% and 1% and the validation best-F1 threshold; achieved FPR
            and TPR with Wilson 95% intervals, and the precision they imply at a spoof prevalence of 10%, 1% and
            0.1% (thresholds_runs.csv, thresholds_summary.csv). Needs evals/validation (r5_validation,
            n1_baselines_eval).
fusion_thr  The same for the visual + string-edit combiner of round5_cpu.py (fitted on validation), on the
            original and the controlled Woodbridge data (fusion_thresholds.csv).
joint       Joint non-visual baseline on the controlled data: gradient boosting on every string feature
            together (composition of both names, lengths, edit distances, rendered widths, skeleton distance,
            glyph-weighted edit distance); also the candidate-only composition baseline (joint_baseline.csv).
glyph       Glyph-similarity baseline: a substitution-cost table from pixel distances between rendered glyphs
            (DejaVu Sans, the training font and size), used in a weighted edit distance (training-free), and
            gradient boosting on it with the edit distances (glyph_baselines.csv).
coverage    Process names: share of substitutions covered by the Unicode confusables data and by the Woodbridge
            training inventory; every method scored on the spoofs whose substitutions are all covered and on
            those with an uncovered one (process_coverage.csv, process_coverage_auc.csv).
errors      Error analysis on the Woodbridge test split (p0, original and controlled): TPR at the validation
            threshold for FPR 1%, by substitution type, script, number of substitutions and position; misses per
            replacement character; the most frequent false positives (error_*.csv).
heldout     Held-out substitutions: every model and baseline on the held-out and seen test splits of
            woodbridge_hosrc<f>_p0, against the controlled-data models that saw those substitutions
            (heldout_models.csv, heldout_baselines.csv, heldout_summary.csv).
stats       Holm-adjusted p values and a Nadeau-Bengio corrected resampled t test for the paired comparisons of
            aggregate.py (paired_by_partition.csv), with a smallest difference of practical interest
            (stats_corrected.csv).

Example:
  python new1_cpu.py --confusables $WORK/data/confusables.txt                 # every section
  python new1_cpu.py --confusables $WORK/data/confusables.txt --only heldout glyph
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from round4_cpu import load_confusables, metrics, t_interval  # noqa: E402
from shortcut_baseline import composition, features  # noqa: E402

SECTIONS = ("identical", "labels", "thresholds", "fusion_thr", "joint", "glyph", "coverage", "errors", "heldout",
            "stats")
FAMILIES = ("woodbridge", "woodbridge_ctrl", "synthetic", "synthetic_ctrl")
PREVALENCE = (0.1, 0.01, 0.001)
SKEL: dict[str, str] = {}


# ----------------------------------------------------------------------------------------------- helpers
def skeleton(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFD", "".join(SKEL.get(ch, ch) for ch in text))


def norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def labels_of(rows) -> np.ndarray:
    return np.array([r[2] for r in rows], dtype=np.int64)


def safe_auc(y, s) -> float:
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z, p = 1.959964, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def evaluations(work: Path):
    """Yield (data, model, seed, evaluation, folder) for every evaluation with saved scores."""
    for path in sorted((work / "runs").glob("*_p*/*/seed*/evals/*/scores.npy")):
        run = path.parents[2]
        yield run.parent.parent.name, run.parent.name, int(run.name.removeprefix("seed")), path.parent.name, path.parent


def eval_pairs(work: Path, folder: Path) -> Path:
    return Path(json.loads((folder / "metrics.json").read_text())["pairs"])


def family_partition(data: str) -> tuple[str, int]:
    family, _, part = data.rpartition("_p")
    return family, int(part)


_ROWS: dict[Path, list] = {}


def rows_of(path: Path):
    path = Path(path)
    if path not in _ROWS:
        _ROWS[path] = common.read_rows(path)
    return _ROWS[path]


def save(frame: pd.DataFrame, res: Path, name: str) -> None:
    frame.to_csv(res / name, index=False)
    print(f"  wrote {res / name} ({len(frame)} rows)", flush=True)


# ------------------------------------------------------------------------------------------ glyph table
_GLYPH_FONT = None


def _glyph_font():
    global _GLYPH_FONT
    if _GLYPH_FONT is None:
        from matplotlib import font_manager
        from PIL import ImageFont

        _GLYPH_FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans", fallback_to_default=False), 25)
    return _GLYPH_FONT


@lru_cache(maxsize=None)
def glyph(ch: str) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.new("L", (40, 36), 0)
    ImageDraw.Draw(img).text((6, 2), ch, font=_glyph_font(), fill=255)
    return np.asarray(img, dtype=np.float32) / 255.0


@lru_cache(maxsize=None)
def glyph_distance(a: str, b: str) -> float:
    """Normalized L1 distance between two rendered glyphs (same origin, best horizontal shift within 2 px)."""
    if a == b:
        return 0.0
    ga, gb = glyph(a), glyph(b)
    mass = max(ga.sum(), gb.sum(), 1.0)
    best = min(np.abs(ga - np.roll(gb, s, axis=1)).sum() for s in range(-2, 3))
    return float(min(best / mass, 1.0))


def glyph_edit(a: str, b: str) -> float:
    """Edit distance with glyph distances as substitution costs (insertion and deletion cost 1)."""
    prev = [float(j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [float(i)] + [0.0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + glyph_distance(ca, cb))
        prev = cur
    return prev[-1]


def _glyph_row(pair):
    cand, ref = pair
    d = glyph_edit(cand, ref)
    return d, d / max(len(cand), len(ref), 1)


def glyph_features(rows, workers: int) -> np.ndarray:
    pairs = [(c, r) for c, r, _ in rows]
    if workers > 1:
        with Pool(workers) as pool:
            out = pool.map(_glyph_row, pairs, chunksize=5000)
    else:
        out = [_glyph_row(p) for p in pairs]
    return np.asarray(out, dtype=np.float32)


def skeleton_features(rows) -> np.ndarray:
    out = []
    for c, r, _ in rows:
        a, b = skeleton(c), skeleton(r)
        d = Levenshtein.distance(a, b)
        out.append([d, d / max(len(a), len(b), 1), float(a == b)])
    return np.asarray(out, dtype=np.float32)


def joint_features(rows, workers: int) -> np.ndarray:
    from subsets import width_features

    w = width_features(rows)
    return np.column_stack([features(rows, "character_set_edit"), w, np.abs(w[:, 0] - w[:, 1]),
                            skeleton_features(rows), glyph_features(rows, workers)])


def subsample(rows, n: int, seed: int = 0):
    if len(rows) <= n:
        return rows
    rng = np.random.default_rng(seed)
    return [rows[i] for i in rng.choice(len(rows), n, replace=False)]


# ---------------------------------------------------------------------------------------------- sections
def sec_identical(work, res, args):
    counts = []
    for family in FAMILIES + ("process",):
        for p in (args.partitions if family != "process" else [None]):
            folder = work / "data" / (family if p is None else f"{family}_p{p}")
            for split in ("train", "validation", "test"):
                path = folder / f"{split}.pkl"
                if not path.exists():
                    continue
                rows = rows_of(path)
                for label in (1, 0):
                    sel = [(c, r) for c, r, y in rows if y == label]
                    counts.append({"family": family, "partition": p, "split": split, "label": label, "pairs": len(sel),
                                   "identical": sum(c == r for c, r in sel),
                                   "identical_nfkc_casefold": sum(norm(c) == norm(r) for c, r in sel),
                                   "identical_skeleton": sum(skeleton(c) == skeleton(r) for c, r in sel) if SKEL else None})
    counts = pd.DataFrame(counts)
    save(counts, res, "identical.csv")
    print(counts[counts.identical > 0].to_string(index=False))
    effect = []
    for data, model, seed, ev, folder in evaluations(work):
        if not data.startswith("woodbridge"):
            continue
        rows = rows_of(eval_pairs(work, folder))
        y = np.load(folder / "labels.npy").astype(int)
        s = np.load(folder / "scores.npy").astype(np.float64)
        keep = np.array([c != r for c, r, _ in rows])
        if keep.all():
            continue
        effect.append({"data": data, "model": model, "seed": seed, "evaluation": ev, "removed": int((~keep).sum()),
                       "roc_auc": safe_auc(y, s), "roc_auc_without_identical": safe_auc(y[keep], s[keep])})
    if effect:
        effect = pd.DataFrame(effect)
        effect["change"] = effect.roc_auc_without_identical - effect.roc_auc
        save(effect, res, "identical_effect.csv")
        print(effect.groupby(["data", "evaluation"]).change.describe()[["count", "mean", "min", "max"]].to_string())


def sec_labels(work, res, args):
    check, effect = [], []
    for family in ("woodbridge_ctrl", "synthetic_ctrl"):
        for p in args.partitions:
            folder = work / "data" / f"{family}_p{p}"
            if not (folder / "test.pkl").exists():
                continue
            spoofs = defaultdict(set)
            for split in ("train", "validation", "test"):
                for c, r, y in rows_of(folder / f"{split}.pkl"):
                    if y == 1:
                        spoofs[r].add(c)
            test = rows_of(folder / "test.pkl")
            flags = np.array([y == 0 and (skeleton(c) == skeleton(r) or c in spoofs[r]) for c, r, y in test])
            same_skel = sum(y == 0 and skeleton(c) == skeleton(r) for c, r, y in test)
            known = sum(y == 0 and c in spoofs[r] for c, r, y in test)
            neg = int((labels_of(test) == 0).sum())
            check.append({"family": family, "partition": p, "test_negatives": neg,
                          "negatives_same_skeleton_as_reference": same_skel, "negatives_equal_to_a_spoof": known,
                          "flagged": int(flags.sum()), "share_flagged": flags.sum() / neg})
            for data, model, seed, ev, f in evaluations(work):
                if eval_pairs(work, f).resolve() != (folder / "test.pkl").resolve():
                    continue
                y = np.load(f / "labels.npy").astype(int)
                s = np.load(f / "scores.npy").astype(np.float64)
                effect.append({"family": family, "partition": p, "data": data, "model": model, "seed": seed,
                               "evaluation": ev, "roc_auc": safe_auc(y, s),
                               "roc_auc_without_flagged": safe_auc(y[~flags], s[~flags])})
    save(pd.DataFrame(check), res, "ctrl_label_check.csv")
    print(pd.DataFrame(check).to_string(index=False))
    if effect:
        effect = pd.DataFrame(effect)
        effect["change"] = effect.roc_auc_without_flagged - effect.roc_auc
        save(effect, res, "ctrl_label_effect.csv")
        print(effect.groupby(["family", "data", "model"]).change.mean().to_string())


def thresholds_from_validation(yv, sv, best_f1: float | None) -> dict[str, float]:
    neg = np.sort(sv[yv == 0])
    out = {}
    for target in (0.001, 0.01):
        k = int(np.floor(target * len(neg)))
        out[f"val_fpr_{target}"] = float(neg[len(neg) - k - 1]) if k < len(neg) else float(neg[0])  # predict s > t
    if best_f1 is not None:
        out["val_best_f1"] = float(np.nextafter(best_f1, -np.inf))  # the paper's rule is s >= t
    return out


def operating_point(y, s, thr) -> dict:
    pred = s > thr
    pos, neg = y == 1, y == 0
    tp, fp = int((pred & pos).sum()), int((pred & neg).sum())
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    tpr, fpr = tp / max(n_pos, 1), fp / max(n_neg, 1)
    lo_t, hi_t = wilson(tp, n_pos)
    lo_f, hi_f = wilson(fp, n_neg)
    row = {"positives": n_pos, "negatives": n_neg, "tpr": tpr, "tpr_ci_low": lo_t, "tpr_ci_high": hi_t,
           "fpr": fpr, "fpr_ci_low": lo_f, "fpr_ci_high": hi_f}
    for pi in PREVALENCE:
        row[f"precision_at_prevalence_{pi}"] = tpr * pi / (tpr * pi + fpr * (1 - pi)) if tpr + fpr > 0 else float("nan")
    return row


def sec_thresholds(work, res, args):
    by_run = defaultdict(dict)
    for data, model, seed, ev, folder in evaluations(work):
        by_run[(data, model, seed)][ev] = folder
    out = []
    for (data, model, seed), evs in sorted(by_run.items()):
        if "validation" not in evs:
            continue
        yv = np.load(evs["validation"] / "labels.npy").astype(int)
        sv = np.load(evs["validation"] / "scores.npy").astype(np.float64)
        best = json.loads((evs["validation"] / "metrics.json").read_text()).get("validation_threshold")
        thr = thresholds_from_validation(yv, sv, best)
        for ev, folder in evs.items():
            if ev == "validation":
                continue
            y = np.load(folder / "labels.npy").astype(int)
            s = np.load(folder / "scores.npy").astype(np.float64)
            for rule, t in thr.items():
                out.append({"data": data, "model": model, "seed": seed, "evaluation": ev, "rule": rule,
                            "threshold": t, **operating_point(y, s, t)})
    if not out:
        print("  no runs with a validation evaluation")
        return
    out = pd.DataFrame(out)
    save(out, res, "thresholds_runs.csv")
    out["family"] = out.data.map(lambda d: family_partition(d)[0])
    out["partition"] = out.data.map(lambda d: family_partition(d)[1])
    rows = []
    for key, g in out.groupby(["family", "model", "evaluation", "rule"]):
        per_part = g.groupby("partition")[["fpr", "tpr"]].mean()
        row = dict(zip(["family", "model", "evaluation", "rule"], key))
        row.update({"runs": len(g), "partitions": len(per_part)})
        for m in ("fpr", "tpr"):
            lo, hi = t_interval(per_part[m])
            row.update({f"{m}_mean": g[m].mean(), f"{m}_sd": g[m].std(), f"{m}_ci95_low": lo, f"{m}_ci95_high": hi})
        for pi in PREVALENCE:
            row[f"precision_at_prevalence_{pi}"] = g[f"precision_at_prevalence_{pi}"].mean()
        rows.append(row)
    summary = pd.DataFrame(rows)
    save(summary, res, "thresholds_summary.csv")
    show = summary[summary.rule == "val_fpr_0.01"]
    print(show[["family", "model", "evaluation", "runs", "fpr_mean", "tpr_mean"]].to_string(index=False))


def sec_fusion_thr(work, res, args):
    from round4_cpu import to_feature
    from sklearn.linear_model import LogisticRegression

    out = []
    for family in ("woodbridge", "woodbridge_ctrl"):
        for p in args.partitions:
            folder = work / "data" / f"{family}_p{p}"
            if not (folder / "validation.pkl").exists():
                continue
            train, val, test = (rows_of(folder / f"{s}.pkl") for s in ("train", "validation", "test"))
            gb = HistGradientBoostingClassifier(random_state=0).fit(features(train, "character_set_edit"), labels_of(train))
            str_val = gb.predict_proba(features(val, "character_set_edit"))[:, 1]
            str_test = gb.predict_proba(features(test, "character_set_edit"))[:, 1]
            yv, yt = labels_of(val), labels_of(test)
            thr = thresholds_from_validation(yv, str_val, None)
            for rule, t in thr.items():
                out.append({"family": family, "partition": p, "model": "string_edit", "seed": 0, "rule": rule,
                            **operating_point(yt, str_test, t)})
            for run in sorted((work / "runs" / f"{family}_p{p}").glob("*/seed*")):
                ev_v, ev_t = run / "evals" / "validation", run / "evals" / "test"
                if "__" in run.parent.name or not (ev_v / "scores.npy").exists() or not (ev_t / "scores.npy").exists():
                    continue
                xv = np.column_stack([to_feature(np.load(ev_v / "scores.npy")), to_feature(str_val)])
                xt = np.column_stack([to_feature(np.load(ev_t / "scores.npy")), to_feature(str_test)])
                mu, sd = xv.mean(0), xv.std(0) + 1e-12
                lr = LogisticRegression(max_iter=1000).fit((xv - mu) / sd, yv)
                fv, ft = lr.decision_function((xv - mu) / sd), lr.decision_function((xt - mu) / sd)
                for rule, t in thresholds_from_validation(yv, fv, None).items():
                    out.append({"family": family, "partition": p, "model": f"{run.parent.name}+string_edit",
                                "seed": int(run.name.removeprefix("seed")), "rule": rule, **operating_point(yt, ft, t)})
            print(f"  {family}_p{p}: fusion thresholds done", flush=True)
    out = pd.DataFrame(out)
    save(out, res, "fusion_thresholds.csv")
    if len(out):
        print(out[out.rule == "val_fpr_0.01"].groupby(["family", "model"])[["fpr", "tpr", "precision_at_prevalence_0.01"]]
              .mean().to_string())


def sec_joint(work, res, args):
    out = []
    for family in ("woodbridge_ctrl", "synthetic_ctrl"):
        for p in args.partitions:
            folder = work / "data" / f"{family}_p{p}"
            if not (folder / "test.pkl").exists():
                continue
            train = subsample(rows_of(folder / "train.pkl"), args.max_train)
            test = rows_of(folder / "test.pkl")
            y_tr, y_te = labels_of(train), labels_of(test)
            sets = {"candidate_composition": lambda rows: np.asarray([composition(c) for c, _, _ in rows], np.float32),
                    "joint_all_string_features": lambda rows: joint_features(rows, args.workers)}
            for name, make in sets.items():
                gb = HistGradientBoostingClassifier(random_state=0).fit(make(train), y_tr)
                s = gb.predict_proba(make(test))[:, 1]
                out.append({"family": family, "partition": p, "features": name, "train_pairs": len(train),
                            **metrics(y_te, s)})
                print(f"  {family}_p{p} {name:28s} ROC-AUC {out[-1]['roc_auc']:.4f}", flush=True)
    save(pd.DataFrame(out), res, "joint_baseline.csv")


def glyph_baselines(train_rows, test_sets: dict, args) -> list[dict]:
    """Training-free glyph edit distance, and gradient boosting on glyph + plain edit distances + lengths."""
    def feats(rows):
        g = glyph_features(rows, args.workers)
        e = np.asarray([[Levenshtein.distance(c, r), len(c), len(r)] for c, r, _ in rows], np.float32)
        return np.column_stack([g, e])

    train = subsample(train_rows, args.max_train)
    gb = HistGradientBoostingClassifier(random_state=0).fit(feats(train), labels_of(train))
    out = []
    for name, rows in test_sets.items():
        x = feats(rows)
        y = labels_of(rows)
        out.append({"test": name, "method": "glyph_edit_training_free", **metrics(y, -x[:, 1])})
        out.append({"test": name, "method": "glyph_edit_boosted", **metrics(y, gb.predict_proba(x)[:, 1])})
    return out


def sec_glyph(work, res, args):
    out = []
    for family in ("woodbridge", "woodbridge_ctrl"):
        for p in args.partitions:
            folder = work / "data" / f"{family}_p{p}"
            if not (folder / "train.pkl").exists():
                continue
            tests = {"test": rows_of(folder / "test.pkl")}
            if p == 0 and (work / "data" / "process" / "test.pkl").exists():
                tests["process"] = rows_of(work / "data" / "process" / "test.pkl")
            for r in glyph_baselines(rows_of(folder / "train.pkl"), tests, args):
                out.append({"family": family, "partition": p, **r})
                print(f"  {family}_p{p} {r['test']:8s} {r['method']:26s} ROC-AUC {r['roc_auc']:.4f}", flush=True)
    save(pd.DataFrame(out), res, "glyph_baselines.csv")


def substitutions(cand: str, ref: str) -> list[tuple[str, str]]:
    return [(a, b) for a, b in zip(ref, cand) if a != b]


def sec_coverage(work, res, args):
    process = rows_of(work / "data" / "process" / "test.pkl")
    wb = rows_of(work / "data" / "woodbridge_p0" / "train.pkl")
    inventory = {(a, b) for c, r, y in wb if y == 1 and len(c) == len(r) for a, b in substitutions(c, r)}
    cats = []
    for c, r, y in process:
        if y == 0:
            cats.append("negative")
        elif len(c) != len(r):
            cats.append("length_changing")
        else:
            subs = substitutions(c, r)
            if not subs:
                cats.append("identical")
                continue
            conf = all(skeleton(b) == skeleton(a) for a, b in subs)
            inv = all((a, b) in inventory for a, b in subs)
            cats.append(f"confusables_{'all' if conf else 'not_all'}__inventory_{'all' if inv else 'not_all'}")
    cats = np.array(cats)
    counts = pd.Series(cats).value_counts().rename_axis("category").reset_index(name="pairs")
    save(counts, res, "process_coverage.csv")
    print(counts.to_string(index=False))
    subsets = {"confusables_covered": np.char.startswith(cats, "confusables_all"),
               "confusables_not_covered": np.char.startswith(cats, "confusables_not_all"),
               "inventory_covered": np.char.endswith(cats, "inventory_all"),
               "inventory_not_covered": np.char.endswith(cats, "inventory_not_all")}
    neg = cats == "negative"
    y_all = labels_of(process)
    rows = []

    def score_subsets(method, data, seed, s):
        for name, mask in subsets.items():
            sel = mask | neg
            rows.append({"method": method, "data": data, "seed": seed, "subset": name, "positives": int(mask.sum()),
                         "roc_auc": safe_auc(y_all[sel], s[sel]),
                         "tpr_at_fpr_0.01": common.tpr_at_fpr(y_all[sel], s[sel], 0.01) if mask.any() else np.nan})

    for data, model, seed, ev, folder in evaluations(work):
        if ev == "process":
            score_subsets(model, data, seed, np.load(folder / "scores.npy").astype(np.float64))
    score_subsets("skeleton", "-", 0, -skeleton_features(process)[:, 1])
    score_subsets("glyph_edit_training_free", "-", 0, -glyph_features(process, args.workers)[:, 1])
    gb = HistGradientBoostingClassifier(random_state=0).fit(features(wb, "character_set_edit"), labels_of(wb))
    score_subsets("string_edit", "woodbridge_p0", 0, gb.predict_proba(features(process, "character_set_edit"))[:, 1])
    rows = pd.DataFrame(rows)
    save(rows, res, "process_coverage_auc.csv")
    print(rows.groupby(["method", "data", "subset"]).roc_auc.mean().unstack().to_string())


def categorize(cand: str, ref: str) -> dict:
    if cand == ref:
        return {"type": "identical", "script": "none", "n_subs": "0", "position": "none"}
    if len(cand) != len(ref):
        kind = "length_changing"
        diff = next((i for i, (a, b) in enumerate(zip(cand, ref)) if a != b), min(len(cand), len(ref)))
        extra = [ch for ch in cand if ord(ch) > 127]
        n = "-"
    else:
        subs = [(i, b) for i, (a, b) in enumerate(zip(ref, cand)) if a != b]
        na = [b for _, b in subs if ord(b) > 127]
        kind = "non_ascii_only" if len(na) == len(subs) else "ascii_only" if not na else "mixed"
        diff = subs[0][0]
        extra = na
        n = str(min(len(subs), 3)) + ("+" if len(subs) >= 3 else "")
    scripts = {unicodedata.name(ch, "?").split()[0] for ch in extra}
    script = "none" if not extra else "latin" if scripts == {"LATIN"} else "non_latin"
    third = diff / max(len(ref), 1)
    return {"type": kind, "script": script, "n_subs": n,
            "position": "start" if third < 1 / 3 else "middle" if third < 2 / 3 else "end"}


def sec_errors(work, res, args):
    cat_rows, char_rows, fps, fns = [], [], [], []
    for data in ("woodbridge_p0", "woodbridge_ctrl_p0"):
        test = rows_of(work / "data" / data / "test.pkl")
        y = labels_of(test)
        cats = pd.DataFrame([categorize(c, r) if l == 1 else {} for c, r, l in test])
        repl = [[b for a, b in zip(r, c) if a != b and ord(b) > 127] if l == 1 and len(c) == len(r) else []
                for c, r, l in test]
        mean_scores, n_runs = np.zeros(len(test)), Counter()
        for run in sorted((work / "runs" / data).glob("*/seed*")):
            ev_t, ev_v = run / "evals" / "test", run / "evals" / "validation"
            if "__" in run.parent.name or not (ev_t / "scores.npy").exists() or not (ev_v / "scores.npy").exists():
                continue
            model, seed = run.parent.name, int(run.name.removeprefix("seed"))
            s = np.load(ev_t / "scores.npy").astype(np.float64)
            yv, sv = np.load(ev_v / "labels.npy").astype(int), np.load(ev_v / "scores.npy").astype(np.float64)
            t = thresholds_from_validation(yv, sv, None)["val_fpr_0.01"]
            hit = s > t
            for col in ("type", "script", "n_subs", "position"):
                for value, idx in cats[y == 1].groupby(col).groups.items():
                    idx = np.asarray(idx)
                    sel = np.concatenate([idx, np.flatnonzero(y == 0)])
                    cat_rows.append({"data": data, "model": model, "seed": seed, "attribute": col, "value": value,
                                     "positives": len(idx), "tpr_at_val_fpr_0.01": hit[idx].mean(),
                                     "roc_auc_vs_all_negatives": safe_auc(y[sel], s[sel])})
            missed = Counter(b for i in np.flatnonzero((y == 1) & ~hit) for b in repl[i])
            total = Counter(b for i in np.flatnonzero(y == 1) for b in repl[i])
            for ch, n in total.items():
                if n >= 50:
                    char_rows.append({"data": data, "model": model, "seed": seed, "replacement": ch,
                                      "code_point": f"U+{ord(ch):04X}", "name": unicodedata.name(ch, "?"),
                                      "occurrences": n, "miss_rate": missed[ch] / n})
            # rank-normalize so that models with different score scales can be averaged
            mean_scores += pd.Series(s).rank(pct=True).to_numpy()
            n_runs[data] += 1
        if n_runs[data]:
            mean_scores /= n_runs[data]
            order = np.argsort(-mean_scores)
            fps += [{"data": data, "candidate": test[i][0], "reference": test[i][1], "mean_score_rank": mean_scores[i]}
                    for i in order if y[i] == 0][:50]
            fns += [{"data": data, "candidate": test[i][0], "reference": test[i][1], "mean_score_rank": mean_scores[i],
                     **categorize(test[i][0], test[i][1])} for i in order[::-1] if y[i] == 1][:50]
    if not cat_rows:
        print("  no runs with test and validation evaluations")
        return
    cat = pd.DataFrame(cat_rows)
    save(cat, res, "error_by_category_runs.csv")
    summary = cat.groupby(["data", "model", "attribute", "value"])[["positives", "tpr_at_val_fpr_0.01",
                                                                    "roc_auc_vs_all_negatives"]].mean().reset_index()
    save(summary, res, "error_by_category.csv")
    chars = pd.DataFrame(char_rows).groupby(["data", "model", "replacement", "code_point", "name"])[
        ["occurrences", "miss_rate"]].mean().reset_index().sort_values("miss_rate", ascending=False)
    save(chars, res, "error_by_replacement.csv")
    save(pd.DataFrame(fps), res, "error_top_false_positives.csv")
    save(pd.DataFrame(fns), res, "error_top_false_negatives.csv")
    print(summary[summary.attribute == "type"].pivot_table(index="model", columns=["data", "value"],
                                                           values="tpr_at_val_fpr_0.01").round(3).to_string())


def sec_heldout(work, res, args):
    folders = sorted((work / "data").glob("woodbridge_ho*_p0"))
    if not folders:
        print("  no held-out datasets (heldout.py)")
        return
    models, base = [], []
    for folder in folders:
        name = folder.name.removeprefix("woodbridge_").removesuffix("_p0")
        tests = {split: rows_of(folder / f"{split}.pkl") for split in ("test", "test_seen")}
        for run in sorted((work / "runs" / folder.name).glob("*/seed*")):
            for split, ev in (("test", "test"), ("test_seen", "test_seen")):
                f = run / "evals" / ev
                if (f / "scores.npy").exists():
                    y, s = np.load(f / "labels.npy").astype(int), np.load(f / "scores.npy").astype(np.float64)
                    models.append({"fold": name, "split": split, "training": "without held-out substitutions",
                                   "model": run.parent.name, "seed": int(run.name.removeprefix("seed")), **metrics(y, s)})
        for run in sorted((work / "runs" / "woodbridge_ctrl_p0").glob("*/seed*")):
            for split in ("test", "test_seen"):
                f = run / "evals" / f"{name}_{split}"
                if (f / "scores.npy").exists():
                    y, s = np.load(f / "labels.npy").astype(int), np.load(f / "scores.npy").astype(np.float64)
                    models.append({"fold": name, "split": split, "training": "all substitutions (woodbridge_ctrl)",
                                   "model": run.parent.name, "seed": int(run.name.removeprefix("seed")), **metrics(y, s)})
        train = rows_of(folder / "train.pkl")
        gb = HistGradientBoostingClassifier(random_state=0).fit(features(train, "character_set_edit"), labels_of(train))
        for split, rows in tests.items():
            y = labels_of(rows)
            base.append({"fold": name, "split": split, "method": "string_edit",
                         **metrics(y, gb.predict_proba(features(rows, "character_set_edit"))[:, 1])})
            if SKEL:
                base.append({"fold": name, "split": split, "method": "skeleton", **metrics(y, -skeleton_features(rows)[:, 1])})
        for r in glyph_baselines(train, tests, args):
            base.append({"fold": name, "split": r.pop("test"), **r})
        print(f"  {name}: baselines done", flush=True)
    models, base = pd.DataFrame(models), pd.DataFrame(base)
    save(models, res, "heldout_models.csv")
    save(base, res, "heldout_baselines.csv")
    if len(models):
        summary = models.groupby(["training", "model", "split"])[["roc_auc", "tpr_at_fpr_0.001", "tpr_at_fpr_0.01"]] \
            .agg(["mean", "std", "count"]).reset_index()
        summary.columns = ["_".join(c).rstrip("_") for c in summary.columns]
        save(summary, res, "heldout_summary.csv")
        print(models.pivot_table(index=["model"], columns=["training", "split"], values="roc_auc").round(4).to_string())
    print(base.pivot_table(index="method", columns="split", values="roc_auc").round(4).to_string())


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def sec_stats(work, res, args):
    path = res / "paired_by_partition.csv"
    if not path.exists():
        print("  run aggregate.py first")
        return
    pairs = pd.read_csv(path)
    sizes = {"woodbridge": (976_122, 256_886), "woodbridge_ctrl": (976_122, 256_886),
             "synthetic": (976_122, 256_886), "synthetic_ctrl": (976_122, 256_886)}
    out = []
    for (family, a, b), g in pairs.groupby(["family", "model_a", "model_b"]):
        d = g.sort_values("partition").mean_diff.to_numpy()
        k = len(d)
        if k < 2:
            continue
        n_train, n_test = sizes.get(family, (976_122, 256_886))
        mean, var = d.mean(), d.var(ddof=1)
        t_plain = mean / np.sqrt(var / k) if var > 0 else np.inf
        t_nb = mean / np.sqrt(var * (1 / k + n_test / n_train)) if var > 0 else np.inf
        lo, hi = t_interval(pd.Series(d))
        half_nb = student_t.ppf(0.975, k - 1) * np.sqrt(var * (1 / k + n_test / n_train))
        out.append({"family": family, "model_a": a, "model_b": b, "partitions": k, "mean_diff": mean,
                    "ci95_low": lo, "ci95_high": hi, "nb_ci95_low": mean - half_nb, "nb_ci95_high": mean + half_nb,
                    "p_t": float(2 * student_t.sf(abs(t_plain), k - 1)),
                    "p_nadeau_bengio": float(2 * student_t.sf(abs(t_nb), k - 1))})
    out = pd.DataFrame(out)
    for col in ("p_t", "p_nadeau_bengio"):
        out[f"{col}_holm"] = out.groupby("family")[col].transform(lambda p: holm(p.to_numpy()))
    out["practically_relevant"] = (out.mean_diff.abs() >= args.min_effect) & \
        ((out.nb_ci95_low > 0) | (out.nb_ci95_high < 0))
    out["min_effect"] = args.min_effect
    save(out, res, "stats_corrected.csv")
    print(out[["family", "model_a", "model_b", "mean_diff", "p_t_holm", "p_nadeau_bengio_holm",
               "practically_relevant"]].to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=SECTIONS, default=list(SECTIONS))
    ap.add_argument("--confusables", type=Path, default=None, help="Unicode confusables.txt (UTS #39)")
    ap.add_argument("--partitions", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-train", type=int, default=300_000, help="training pairs for the glyph and joint baselines")
    ap.add_argument("--min-effect", type=float, default=0.001, help="smallest ROC-AUC difference of practical interest")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--work", default=None)
    args = ap.parse_args()
    work = common.work_root(args.work)
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    if args.confusables:
        SKEL.update(load_confusables(args.confusables))
    elif any(s in args.only for s in ("labels", "coverage", "joint")):
        raise SystemExit("--confusables is needed for the labels, coverage and joint sections")
    for name in args.only:
        print(f"\n=== {name}", flush=True)
        globals()[f"sec_{name}"](work, res, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
