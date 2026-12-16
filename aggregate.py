#!/usr/bin/env python3
"""Summarize every finished run and evaluation under $WORK/runs into $WORK/results/.

  runs.csv                one row per run and evaluation (all metrics)
  main_summary.csv/.tex   test metrics, mean +/- s.d. over all partitions and seeds, per dataset and model
  by_partition.csv        the same per partition (mean over seeds), to separate data and seed variability
  paired_tests.csv        paired comparisons between models on the same test pairs (same partition and seed):
                          mean ROC-AUC difference, runs won overall and in each partition, the number of runs
                          in which a per-run paired DeLong test is significant in either direction, and two
                          estimates that treat the partition, not the run, as the unit of replication (the 5
                          seeds of a partition share its test pairs, so the 15 runs are not independent):
                          a linear mixed model (difference ~ 1 + random partition intercept) and a t interval
                          over the 3 partition means (2 degrees of freedom)
  paired_by_partition.csv the paired differences per partition (mean and s.d. over seeds, runs won)
  delong_per_run.csv      the per-run DeLong tests
  slice_sweep.csv/.pdf    test and validation ROC-AUC against slice width (selected models, p0)
  fonts.csv               ROC-AUC on the test split rendered in unseen fonts
  process.csv             ROC-AUC on Woodbridge's process-name test split
  controlled.csv          models on the shortcut-controlled test split (synthetic and Woodbridge), models
                          trained on the controlled data, and those scored on the original test split
  width8.csv              Woodbridge sliced models at a common slice width of 8 px, stride 4 (p0), next to the
                          same models at their selected widths, same seeds
  fonts_same_pairs.csv    Woodbridge models trained on original or on controlled data, scored on the SAME
                          original test pairs (p0) in the training font and in unseen fonts, same seeds
  process.csv             also on the ASCII-only candidates of the process-name set (no non-ASCII shortcut),
                          when $WORK/data/process/test.pkl is present
  det_curves.pdf          DET curves of the four models on each dataset (p0, first seed)
  report.txt              the text printed by this script

Example:
  python aggregate.py
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

FAMILY_TITLES = {"woodbridge": "Woodbridge", "woodbridge_ctrl": "Woodbridge, controlled",
                 "synthetic": "Synthetic", "synthetic_ctrl": "Synthetic, controlled"}  # figure titles
LABELS = {"interaction_cnn": "Interaction CNN", "cross_attention_2block": "Two-block cross-attention",
          "whole_image_cnn": "Whole-image CNN", "conv1d": "Conv1D",
          # Woodbridge controls for the pairwise comparison (make_jobs.py mechanism)
          "bilstm": "BiLSTM", "transformer": "Transformer", "cross_attention_1block": "One-block cross-attention",
          "whole_image_cnn_wide": "Whole-image CNN, wide",
          # baselines added for the new submission (extra_models.py, woodbridge_original.py)
          "crnn": "CRNN", "resnet18": "ResNet-18 (ImageNet)", "glyphnet": "GlyphNet (candidate only)",
          "woodbridge_original": "Woodbridge et al. (2018)"}
ORDER = list(LABELS)
MAIN_MODELS = ORDER[:4]
PAIRS = [("interaction_cnn", "whole_image_cnn"), ("cross_attention_2block", "whole_image_cnn"),
         ("interaction_cnn", "cross_attention_2block"), ("whole_image_cnn", "conv1d"),
         ("interaction_cnn", "conv1d"), ("cross_attention_2block", "conv1d"),
         # pairwise comparison against independent sequence encoders with the same slices
         ("interaction_cnn", "bilstm"), ("interaction_cnn", "transformer"),
         ("bilstm", "whole_image_cnn"), ("transformer", "whole_image_cnn"),
         # capacity: a pairwise model as small as the whole-image CNN, and a whole-image CNN as large as
         # the two-block cross-attention model
         ("cross_attention_1block", "whole_image_cnn"), ("cross_attention_2block", "cross_attention_1block"),
         ("whole_image_cnn_wide", "whole_image_cnn"), ("cross_attention_2block", "whole_image_cnn_wide"),
         ("interaction_cnn", "whole_image_cnn_wide"), ("cross_attention_1block", "whole_image_cnn_wide"),
         # new baselines: column reading of a 2D feature map, a pretrained encoder, the published Siamese network
         ("bilstm", "crnn"), ("crnn", "whole_image_cnn"), ("cross_attention_2block", "resnet18"),
         ("resnet18", "whole_image_cnn"), ("cross_attention_2block", "woodbridge_original"),
         ("whole_image_cnn", "woodbridge_original"), ("cross_attention_2block", "glyphnet")]
SELECTED = {"woodbridge": "interaction_cnn", "synthetic": "cross_attention_2block"}  # models of the width sweep


def large_slice(df: pd.DataFrame) -> pd.Series:
    """Runs trained on the larger 71 GB MIG slice: the width sweep and the four main models on the controlled
    Woodbridge data (round 3), and the wide whole-image CNN on the controlled Woodbridge data and the two-block
    cross-attention model at 8 px (round 4). Their training times are not comparable with those of the runs on
    16-18 GB slices and are left out of the time columns."""
    sweep = (df.variant != "paper") & (df.family.map(SELECTED) == df.model)
    ctrl = (df.family == "woodbridge_ctrl") & df.model.isin(MAIN_MODELS + ["whole_image_cnn_wide"])
    w8 = (df.family == "woodbridge") & df.model.isin(["cross_attention_2block", "interaction_cnn"]) & \
        (df.variant == "sw8_st4")
    # new submission: ResNet-18 on original Woodbridge and on the held-out sets ran on the 71 GB slice
    resnet = (df.model == "resnet18") & ((df.family == "woodbridge") | df.family.str.startswith("woodbridge_ho"))
    return sweep | ctrl | w8 | resnet
METRICS = ["roc_auc", "tpr_at_fpr_0.001", "tpr_at_fpr_0.01", "accuracy_0_5", "f1_0_5", "mcc_0_5"]


def delong_paired(y: np.ndarray, s1: np.ndarray, s2: np.ndarray):
    """Paired DeLong test for two ROC-AUCs on the same samples (fast algorithm of Sun and Xu, 2014)."""
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())
    aucs, v_pos, v_neg = [], [], []
    for s in (s1, s2):
        x, z = s[pos], s[neg]
        tx, tz = rankdata(x), rankdata(z)
        t = rankdata(np.concatenate([x, z]))
        aucs.append((t[:m].sum() - m * (m + 1) / 2) / (m * n))
        v_pos.append((t[:m] - tx) / n)
        v_neg.append(1.0 - (t[m:] - tz) / m)
    cov = np.cov(np.vstack(v_pos)) / m + np.cov(np.vstack(v_neg)) / n
    diff = aucs[0] - aucs[1]
    se = float(np.sqrt(max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 0.0)))
    p = float(2 * norm.sf(abs(diff) / se)) if se > 0 else float("nan")
    return aucs[0], aucs[1], diff, p


def collect(work: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((work / "runs").glob("*/*/seed*/evals/*/metrics.json")):
        evaluation = path.parent.name
        run = path.parents[2]
        data, folder = run.parent.parent.name, run.parent.name
        match = re.fullmatch(r"(.+)_p(\d+)", data)
        family, partition = (match.group(1), int(match.group(2))) if match else (data, -1)
        model, _, variant = folder.partition("__")
        m = json.loads(path.read_text())
        t = json.loads((run / "train" / "metrics.json").read_text())
        cfg = t["resolved_config"]
        row = {
            "family": family, "partition": partition, "model": model, "variant": variant or "paper",
            "slice_width": cfg.get("slice_width"), "stride": cfg.get("stride"),
            "seed": int(run.name.removeprefix("seed")), "evaluation": evaluation, "run": str(run),
            "best_validation_roc_auc": t["best_validation_roc_auc"], "best_epoch": t["best_epoch"],
            "parameters": t["trainable_parameter_count"], "training_hours": t["training_seconds"] / 3600,
            "gpu_peak_memory_gb": (t.get("gpu_peak_memory_bytes") or float("nan")) / 2**30,
            "roc_auc": m["roc_auc"], "tpr_at_fpr_0.001": m["tpr_at_fpr_0.001"], "tpr_at_fpr_0.01": m["tpr_at_fpr_0.01"],
            "accuracy_0_5": m["at_0_5"]["accuracy"], "f1_0_5": m["at_0_5"]["f1"], "mcc_0_5": m["at_0_5"]["mcc"],
            "font_coverage": m.get("font_coverage"),
            "roc_auc_covered": m.get("covered_pairs", {}).get("roc_auc"),
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    large = large_slice(df).to_numpy()
    df["gpu_slice"] = np.where(large, "71 GB", "16-18 GB")
    df.loc[large, "training_hours"] = np.nan  # not comparable; see large_slice()
    return df


def mean_sd(frame: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    g = frame.groupby(keys)[cols]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).join(g.size().rename("runs"))
    return out.reset_index()


def main_tables(df: pd.DataFrame, res: Path) -> None:
    main = df[(df.evaluation == "test") & (df.variant == "paper")]
    if main.empty:
        return
    summary = mean_sd(main, ["family", "model"], METRICS + ["best_validation_roc_auc", "training_hours"])
    summary["order"] = summary.model.map(ORDER.index)
    summary = summary.sort_values(["family", "order"]).drop(columns="order")
    summary.to_csv(res / "main_summary.csv", index=False)
    mean_sd(main, ["family", "partition", "model"], ["roc_auc", "accuracy_0_5"]).to_csv(res / "by_partition.csv", index=False)

    tex = ["% Dataset & Model & ROC-AUC & TPR@FPR=0.1% & TPR@FPR=1% & Accuracy & F1 & MCC (mean $\\pm$ s.d. over runs) & runs"]
    print("Test metrics, mean +/- s.d. over partitions and seeds")
    for _, r in summary.iterrows():
        cells = [f"{r[f'{c}_mean']:.4f} $\\pm$ {r[f'{c}_sd']:.4f}" for c in METRICS]
        tex.append(f"{r.family} & {LABELS.get(r.model, r.model)} & " + " & ".join(cells) + f" & {int(r.runs)} \\\\")
        print(f"  {r.family:15s} {LABELS.get(r.model, r.model):26s} ROC-AUC {r.roc_auc_mean:.5f} +/- {r.roc_auc_sd:.5f}  "
              f"TPR@0.1%FPR {r['tpr_at_fpr_0.001_mean']:.4f}  acc {r.accuracy_0_5_mean:.4f}  (n={int(r.runs)})")
    (res / "main_table.tex").write_text("\n".join(tex) + "\n")


def paired_tests(df: pd.DataFrame, res: Path) -> None:
    main = df[(df.evaluation == "test") & (df.variant == "paper")]
    per_run, summary, by_partition = [], [], []
    for family in sorted(main.family.unique()):
        f = main[main.family == family].set_index(["partition", "seed", "model"])
        for a, b in PAIRS:
            keys = sorted({k[:2] for k in f.index if k[2] == a} & {k[:2] for k in f.index if k[2] == b})
            if not keys:
                continue
            for p, s in keys:
                ra, rb = Path(f.loc[(p, s, a), "run"]), Path(f.loc[(p, s, b), "run"])
                y = np.load(ra / "evals" / "test" / "labels.npy").astype(int)
                sa = np.load(ra / "evals" / "test" / "scores.npy").astype(float)
                sb = np.load(rb / "evals" / "test" / "scores.npy").astype(float)
                auc_a, auc_b, diff, pval = delong_paired(y, sa, sb)
                per_run.append(dict(family=family, model_a=a, model_b=b, partition=p, seed=s,
                                    auc_a=auc_a, auc_b=auc_b, diff=diff, delong_p=pval))
            d = pd.DataFrame([r for r in per_run if r["family"] == family and r["model_a"] == a and r["model_b"] == b])
            n = len(d)
            parts = d.groupby("partition")["diff"]
            for p, g in parts:
                by_partition.append(dict(family=family, model_a=a, model_b=b, partition=p, runs=len(g),
                                         mean_diff=g.mean(), sd_diff=g.std(), runs_a_better=int((g > 0).sum())))
            means = parts.mean()
            k = len(means)
            half = student_t.ppf(0.975, k - 1) * means.std() / np.sqrt(k) if k > 1 else float("nan")
            summary.append(dict(
                family=family, model_a=a, model_b=b, runs=n, partitions=k,
                mean_diff=d["diff"].mean(), sd_diff=d["diff"].std(),
                runs_a_better=int((d["diff"] > 0).sum()),
                runs_a_better_by_partition="/".join(str(int((g > 0).sum())) for _, g in parts),
                partitions_a_better=int((means > 0).sum()),
                delong_sig_a_better=int(((d.delong_p < 0.05) & (d["diff"] > 0)).sum()),
                delong_sig_b_better=int(((d.delong_p < 0.05) & (d["diff"] < 0)).sum()),
                partition_mean_ci95_low=means.mean() - half, partition_mean_ci95_high=means.mean() + half,
                **mixed_model(d),
            ))
    if not summary:
        return
    pd.DataFrame(per_run).to_csv(res / "delong_per_run.csv", index=False)
    pd.DataFrame(by_partition).to_csv(res / "paired_by_partition.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(res / "paired_tests.csv", index=False)
    print("\nPaired comparisons on the test split (A - B in ROC-AUC, same partition and seed)")
    print("  CI over partitions: t interval over the partition means (2 d.f.); mixed: random partition intercept")
    for _, r in s.iterrows():
        print(f"  {r.family:15s} {LABELS[r.model_a]} vs {LABELS[r.model_b]}: diff {r.mean_diff:+.5f}, "
              f"A better in {r.runs_a_better}/{r.runs} runs ({r.runs_a_better_by_partition} per partition), "
              f"CI over partitions [{r.partition_mean_ci95_low:+.5f}, {r.partition_mean_ci95_high:+.5f}], "
              f"mixed {r.mixed_diff:+.5f} [{r.mixed_ci95_low:+.5f}, {r.mixed_ci95_high:+.5f}] "
              f"(partition s.d. {r.mixed_partition_sd:.5f}, seed s.d. {r.mixed_residual_sd:.5f}), "
              f"DeLong p<0.05 for A/B in {r.delong_sig_a_better}/{r.delong_sig_b_better} runs")


def mixed_model(d: pd.DataFrame) -> dict:
    """Difference ~ 1 + random partition intercept (REML). With 3 partitions the partition variance is poorly
    estimated, so the interval over partition means is reported as well."""
    import warnings

    import statsmodels.formula.api as smf

    nan = dict(mixed_diff=float("nan"), mixed_se=float("nan"), mixed_ci95_low=float("nan"),
               mixed_ci95_high=float("nan"), mixed_partition_sd=float("nan"), mixed_residual_sd=float("nan"))
    if d.partition.nunique() < 2 or d["diff"].std() == 0:
        return nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = smf.mixedlm("diff ~ 1", d.assign(diff=d["diff"] * 1000), groups=d.partition).fit(reml=True)
        except (ValueError, np.linalg.LinAlgError):
            return nan
    low, high = fit.conf_int().loc["Intercept"]
    return dict(mixed_diff=fit.fe_params["Intercept"] / 1000, mixed_se=fit.bse["Intercept"] / 1000,
                mixed_ci95_low=low / 1000, mixed_ci95_high=high / 1000,
                mixed_partition_sd=float(np.sqrt(max(fit.cov_re.iloc[0, 0], 0.0))) / 1000,
                mixed_residual_sd=float(np.sqrt(fit.scale)) / 1000)


def slice_sweep(df: pd.DataFrame, res: Path) -> None:
    selected = df.family.map(SELECTED) == df.model
    df = df[selected]
    sweep_models = df[(df.evaluation == "test") & (df.variant != "paper")][["family", "model"]].drop_duplicates()
    if sweep_models.empty:
        return
    seeds = set(df[(df.evaluation == "test") & (df.variant != "paper")].seed)
    keep = (df.evaluation == "test") & (df.partition == 0) & df.seed.isin(seeds)
    keep &= df.set_index(["family", "model"]).index.isin(sweep_models.set_index(["family", "model"]).index)
    s = mean_sd(df[keep], ["family", "model", "slice_width", "stride"], ["roc_auc", "best_validation_roc_auc"])
    s.to_csv(res / "slice_sweep.csv", index=False)
    print("\nSlice-width sensitivity (p0; test ROC-AUC, mean +/- s.d. over seeds)")
    for _, r in s.iterrows():
        print(f"  {r.family:15s} {LABELS[r.model]:26s} width {int(r.slice_width):2d} stride {int(r.stride):2d}: "
              f"{r.roc_auc_mean:.5f} +/- {r.roc_auc_sd:.5f} (validation {r.best_validation_roc_auc_mean:.5f}, n={int(r.runs)})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    families = list(s.family.unique())
    fig, axes = plt.subplots(1, len(families), figsize=(4.5 * len(families), 3.6), squeeze=False)
    for ax, family in zip(axes[0], families):
        g = s[s.family == family].sort_values("slice_width")
        ax.errorbar(g.slice_width, g.roc_auc_mean, yerr=g.roc_auc_sd, marker="o", capsize=3, label="test")
        ax.errorbar(g.slice_width, g.best_validation_roc_auc_mean, yerr=g.best_validation_roc_auc_sd,
                    marker="s", capsize=3, ls="--", label="validation")
        ax.set_xscale("log", base=2)
        ax.set_xticks(g.slice_width, [str(int(w)) for w in g.slice_width])
        ax.set_xlabel("Slice width (pixels)")
        ax.set_ylabel("ROC-AUC")
        ax.set_title(f"{FAMILY_TITLES.get(family, family)}: {LABELS[g.model.iloc[0]]}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(res / "slice_sweep.pdf")
    fig.savefig(res / "slice_sweep.png", dpi=200)


def width8(df: pd.DataFrame, res: Path) -> None:
    """Sliced Woodbridge models at a common width of 8 px (stride 4) against their selected widths (p0)."""
    w8 = df[(df.family == "woodbridge") & (df.partition == 0) & (df.variant == "sw8_st4") & (df.evaluation == "test")]
    if w8.empty:
        return
    seeds = set(w8.seed)
    sel = df[(df.family == "woodbridge") & (df.partition == 0) & (df.variant == "paper") & (df.evaluation == "test")
             & df.seed.isin(seeds) & df.model.isin(set(w8.model))]
    both = pd.concat([sel.assign(width="selected"), w8.assign(width="8/4")])
    cols = ["roc_auc", "tpr_at_fpr_0.001", "tpr_at_fpr_0.01", "training_hours", "gpu_peak_memory_gb", "parameters"]
    t = mean_sd(both, ["model", "width", "slice_width", "stride"], cols)
    t["order"] = t.model.map(ORDER.index)
    t = t.sort_values(["order", "width"]).drop(columns="order")
    t.to_csv(res / "width8.csv", index=False)
    print("\nCommon slice width (Woodbridge p0, seeds " + " ".join(map(str, sorted(seeds))) +
          "; selected width vs 8 px stride 4; hours blank for runs on the 71 GB GPU slice)")
    for _, r in t.iterrows():
        hours = "" if pd.isna(r.training_hours_mean) else f", {r.training_hours_mean:.2f} h"
        print(f"  {LABELS[r.model]:26s} {int(r.slice_width):2d}/{int(r.stride):<2d} ROC-AUC {r.roc_auc_mean:.5f} +/- "
              f"{r.roc_auc_sd:.5f}  TPR@0.1%FPR {r['tpr_at_fpr_0.001_mean']:.4f}{hours} (n={int(r.runs)})")


def fonts_same_pairs(df: pd.DataFrame, res: Path) -> None:
    """Original-data and controlled-data Woodbridge models (p0) on the same original test pairs, by font."""
    ctrl = df[(df.family == "woodbridge_ctrl") & (df.partition == 0) & (df.variant == "paper")
              & ((df.evaluation == "orig_test") | df.evaluation.str.startswith("orig_font_"))]
    if not ctrl.evaluation.str.startswith("orig_font_").any():
        return
    seeds = set(ctrl.seed)
    orig = df[(df.family == "woodbridge") & (df.partition == 0) & (df.variant == "paper") & df.seed.isin(seeds)
              & ((df.evaluation == "test") | df.evaluation.str.startswith("font_"))]
    font = lambda e: "dejavusans (training)" if e in ("test", "orig_test") else e.removeprefix("orig_").removeprefix("font_")  # noqa: E731
    both = pd.concat([orig.assign(trained_on="original"), ctrl.assign(trained_on="controlled")])
    both = both.assign(font=both.evaluation.map(font))
    t = mean_sd(both, ["model", "trained_on", "font"], ["roc_auc", "roc_auc_covered", "font_coverage"])
    t["order"] = t.model.map(ORDER.index)
    t = t.sort_values(["order", "font", "trained_on"], ascending=[True, True, False]).drop(columns="order")
    t.to_csv(res / "fonts_same_pairs.csv", index=False)
    print("\nUnseen fonts on the same original Woodbridge test pairs (p0, seeds " + " ".join(map(str, sorted(seeds))) +
          "): trained on original -> trained on controlled data")
    for (model, f), g in t.groupby(["model", "font"], sort=False):
        o, c = g[g.trained_on == "original"], g[g.trained_on == "controlled"]
        if len(o) and len(c):
            print(f"  {LABELS[model]:26s} {f:24s} {o.roc_auc_mean.iloc[0]:.4f} -> {c.roc_auc_mean.iloc[0]:.4f}")


def other_evaluations(df: pd.DataFrame, res: Path) -> None:
    base = df[df.variant == "paper"]
    font_runs = set(base[base.evaluation.str.startswith("font_")].run)
    fonts = base[base.run.isin(font_runs) & (base.evaluation.str.startswith("font_") | (base.evaluation == "test"))]
    if font_runs:
        f = mean_sd(fonts, ["family", "model", "evaluation"], ["roc_auc", "roc_auc_covered", "font_coverage"])
        f.to_csv(res / "fonts.csv", index=False)
        print("\nUnseen fonts (p0; 'test' is the training font DejaVu Sans; ROC-AUC on all pairs / on pairs fully covered by the font)")
        for _, r in f.iterrows():
            cov = "" if pd.isna(r.font_coverage_mean) else f" / {r.roc_auc_covered_mean:.5f} (coverage {r.font_coverage_mean:.3f})"
            print(f"  {r.family:15s} {LABELS[r.model]:26s} {r.evaluation:28s} {r.roc_auc_mean:.5f} +/- {r.roc_auc_sd:.5f}{cov}")

    proc = base[base.evaluation == "process"]
    if not proc.empty:
        cols = ["roc_auc", "tpr_at_fpr_0.01", "accuracy_0_5"]
        pairs = res.parent / "data" / "process" / "test.pkl"
        if pairs.exists():
            # ASCII-only candidates: every negative of the process set, and the spoofs without non-ASCII
            # characters, so that the candidate's character set does not reveal the class
            rows = common.read_rows(pairs)
            y = np.array([r[2] for r in rows])
            keep = np.array([all(ord(ch) < 128 for ch in r[0]) for r in rows])
            sub = []
            for run in proc.run:
                d = Path(run) / "evals" / "process"
                labels = np.load(d / "labels.npy")
                if not np.array_equal(labels, y):
                    raise SystemExit(f"labels of {d} do not match {pairs}")
                sub.append(roc_auc_score(y[keep], np.load(d / "scores.npy")[keep]))
            proc = proc.assign(roc_auc_ascii_only=sub)
            cols.append("roc_auc_ascii_only")
            print(f"\nProcess names, ASCII-only candidates: {keep.sum()} pairs, {y[keep].sum()} positives")
        p = mean_sd(proc, ["family", "model"], cols)
        p.to_csv(res / "process.csv", index=False)
        print("\nProcess-name test split (independent data; models trained on each dataset's p0)")
        for _, r in p.iterrows():
            sub = f", ASCII-only {r.roc_auc_ascii_only_mean:.5f} +/- {r.roc_auc_ascii_only_sd:.5f}" if "roc_auc_ascii_only_mean" in r else ""
            print(f"  trained on {r.family:15s} {LABELS[r.model]:26s} ROC-AUC {r.roc_auc_mean:.5f} +/- {r.roc_auc_sd:.5f}{sub}")

    ctrl = base[(base.family.isin(["synthetic", "woodbridge"]) & base.evaluation.isin(["test", "ctrl_test"]))
                | (base.family.isin(["synthetic_ctrl", "woodbridge_ctrl"]) & base.evaluation.isin(["test", "orig_test"]))]
    ctrl = ctrl[ctrl.family.str.startswith("synthetic") | ctrl.family.str.endswith("_ctrl")
                | ctrl.run.isin(set(ctrl[ctrl.evaluation == "ctrl_test"].run))]
    if (ctrl.evaluation == "ctrl_test").any() or ctrl.family.str.endswith("_ctrl").any():
        trained_ctrl = ctrl.family.str.endswith("_ctrl")
        c = ctrl.assign(dataset=ctrl.family.str.removesuffix("_ctrl"),
                        setting=np.select([trained_ctrl & (ctrl.evaluation == "orig_test"), trained_ctrl,
                                           ctrl.evaluation == "ctrl_test"],
                                          ["trained on controlled, tested on original", "trained and tested on controlled",
                                           "trained on original, tested on controlled"], "trained and tested on original"))
        c = mean_sd(c, ["dataset", "setting", "model"], ["roc_auc", "tpr_at_fpr_0.01", "accuracy_0_5"])
        c = c.sort_values(["dataset", "setting", "model"], key=lambda col: col.map(ORDER.index) if col.name == "model" else col)
        c.to_csv(res / "controlled.csv", index=False)
        print("\nShortcut control (models trained and scored on original or shortcut-controlled data)")
        for _, r in c.iterrows():
            print(f"  {r.dataset:11s} {r.setting:42s} {LABELS[r.model]:26s} ROC-AUC {r.roc_auc_mean:.5f} +/- {r.roc_auc_sd:.5f} (n={int(r.runs)})")

    for name, title in (("process_baselines.csv", "Non-visual baselines on process names (process_baselines.py)"),):
        path = res / name
        if path.exists():
            print(f"\n{title}")
            for _, r in pd.read_csv(path).iterrows():
                sub = f", ASCII-only {r.ascii_only_roc_auc:.4f}" if "ascii_only_roc_auc" in r else ""
                print(f"  trained on {r.trained_on:20s} {r.features:24s} ROC-AUC {r.test_roc_auc:.4f}{sub}")

    shortcut = res / "shortcut_baseline.csv"
    if shortcut.exists():
        print("\nNon-visual baselines (shortcut_baseline.py)")
        for _, r in pd.read_csv(shortcut).iterrows():
            print(f"  {r.data:22s} {r.features:20s} ROC-AUC {r.test_roc_auc:.4f}")


def det_curves(df: pd.DataFrame, res: Path) -> None:
    main = df[(df.evaluation == "test") & (df.variant == "paper") & (df.partition == 0)]
    families = [f for f in ("woodbridge", "woodbridge_ctrl", "synthetic", "synthetic_ctrl") if f in set(main.family)]
    if not families:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import det_curve

    fig, axes = plt.subplots(1, len(families), figsize=(4.5 * len(families), 4.2), squeeze=False)
    ticks = [0.0005, 0.001, 0.01, 0.05, 0.2, 0.5]
    labels = ["0.05%", "0.1%", "1%", "5%", "20%", "50%"]
    for ax, family in zip(axes[0], families):
        f = main[main.family == family]
        seed = sorted(f.seed)[0]
        for model in MAIN_MODELS:
            r = f[(f.model == model) & (f.seed == seed)]
            if r.empty:
                continue
            d = Path(r.run.iloc[0]) / "evals" / "test"
            fpr, fnr, _ = det_curve(np.load(d / "labels.npy"), np.load(d / "scores.npy"))
            ax.plot(norm.ppf(np.clip(fpr, 1e-6, 1 - 1e-6)), norm.ppf(np.clip(fnr, 1e-6, 1 - 1e-6)), label=LABELS[model])
        ax.set_xticks(norm.ppf(ticks[1:]), labels[1:])
        ax.set_yticks(norm.ppf(ticks), labels)
        ax.set_xlim(norm.ppf(0.0003), norm.ppf(0.5))
        ax.set_ylim(norm.ppf(0.0003), norm.ppf(0.5))
        ax.axvline(norm.ppf(0.001), color="gray", lw=0.8, ls=":")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("False negative rate")
        ax.set_title(f"{FAMILY_TITLES.get(family, family)} (p0, seed {seed})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(res / "det_curves.pdf")
    fig.savefig(res / "det_curves.png", dpi=200)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=None)
    args = ap.parse_args()
    work = common.work_root(args.work)
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    df = collect(work)
    if df.empty:
        raise SystemExit(f"no finished runs under {work / 'runs'}")
    df.assign(run=[str(Path(r).relative_to(work)) for r in df.run]).to_csv(res / "runs.csv", index=False)

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        print(f"{df[df.evaluation == 'test'].shape[0]} finished runs, {len(df)} evaluations")
        main_tables(df, res)
        paired_tests(df, res)
        slice_sweep(df, res)
        width8(df, res)
        fonts_same_pairs(df, res)
        other_evaluations(df, res)
        det_curves(df, res)
    print(buffer.getvalue())
    (res / "report.txt").write_text(buffer.getvalue())
    print(f"wrote {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
