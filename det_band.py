"""DET curves with a band over runs, for the new submission (no GPU, no training).

For each panel (original Woodbridge data; shortcut-controlled data) and each model, every finished run on
partitions p0-p2 with the given seeds is read from <run>/evals/test/{scores,labels}.npy, its false-negative rate
is interpolated on a common grid of false-positive rates, and the mean is drawn with a band from the lowest to the
highest run. The number of runs found per model is printed and written in the legend.

Writes $WORK/results/det_band.pdf, det_band.png and det_band.csv (mean, min and max FNR per FPR).

Example:
  python det_band.py                      # seeds 7 1 2, partitions 0 1 2
  python det_band.py --seeds 7 1 2 --partitions 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_curve

import common

# (folder under runs/<data>_p<k>/, label); sliced models on the original data at the common width 8/4
PANELS = {
    "woodbridge": ("Original data", [
        ("bilstm__sw8_st4", "BiLSTM (8/4)"),
        ("cross_attention_1block__sw8_st4", "One-block cross-attention (8/4)"),
        ("crnn", "CRNN"),
        ("resnet18", "ResNet-18 (ImageNet)"),
        ("whole_image_cnn", "Whole-image CNN"),
        ("woodbridge_original", "Woodbridge et al. (2018)"),
    ]),
    "woodbridge_ctrl": ("Shortcut-controlled data", [
        ("cross_attention_2block", "Two-block cross-attention"),
        ("cross_attention_1block", "One-block cross-attention"),
        ("crnn", "CRNN"),
        ("resnet18", "ResNet-18 (ImageNet)"),
        ("whole_image_cnn", "Whole-image CNN"),
        ("woodbridge_original", "Woodbridge et al. (2018)"),
    ]),
}
COLORS = {"bilstm": "C0", "cross_attention_1block": "C1", "cross_attention_2block": "C5", "crnn": "C2",
          "resnet18": "C3", "whole_image_cnn": "C7", "woodbridge_original": "C4"}
GRID = np.logspace(np.log10(3e-4), np.log10(0.5), 300)


def fnr_on_grid(run: Path) -> np.ndarray | None:
    d = run / "evals" / "test"
    if not (d / "scores.npy").exists():
        return None
    y, s = np.load(d / "labels.npy"), np.load(d / "scores.npy")
    fpr, tpr, _ = roc_curve(y, s)
    return 1.0 - np.interp(GRID, fpr, tpr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 1, 2])
    ap.add_argument("--partitions", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    work = common.work_root(args.work)
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ticks = [0.001, 0.01, 0.05, 0.2, 0.5]
    tick_labels = ["0.1%", "1%", "5%", "20%", "50%"]
    yticks = [0.01, 0.05, 0.1, 0.2, 0.5]
    rows = []
    fig, axes = plt.subplots(1, len(PANELS), figsize=(5.0 * len(PANELS), 4.4), squeeze=False)
    for ax, (data, (title, models)) in zip(axes[0], PANELS.items()):
        for folder, label in models:
            curves = []
            for p in args.partitions:
                for seed in args.seeds:
                    c = fnr_on_grid(work / "runs" / f"{data}_p{p}" / folder / f"seed{seed}")
                    if c is not None:
                        curves.append(c)
            print(f"{data:16s} {label:34s} {len(curves)} runs")
            if not curves:
                continue
            c = np.vstack(curves)
            mean, lo, hi = c.mean(0), c.min(0), c.max(0)
            x = norm.ppf(GRID)
            line, = ax.plot(x, norm.ppf(np.clip(mean, 1e-6, 1 - 1e-6)), lw=1.4, label=f"{label} (n={len(curves)})",
                            color=COLORS.get(folder.split("__")[0]))
            ax.fill_between(x, norm.ppf(np.clip(lo, 1e-6, 1 - 1e-6)), norm.ppf(np.clip(hi, 1e-6, 1 - 1e-6)),
                            color=line.get_color(), alpha=0.2, lw=0)
            rows.append(pd.DataFrame({"data": data, "model": folder, "runs": len(curves), "fpr": GRID,
                                      "fnr_mean": mean, "fnr_min": lo, "fnr_max": hi}))
        ax.set_xticks(norm.ppf(ticks), tick_labels)
        ax.set_yticks(norm.ppf(yticks), [f"{t:.0%}" for t in yticks])
        ax.set_xlim(norm.ppf(3e-4), norm.ppf(0.5))
        ax.set_ylim(norm.ppf(0.005), norm.ppf(0.7))
        ax.axvline(norm.ppf(0.001), color="gray", lw=0.8, ls=":")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("False negative rate")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(res / "det_band.pdf")
    fig.savefig(res / "det_band.png", dpi=200)
    if rows:
        pd.concat(rows).to_csv(res / "det_band.csv", index=False)
    print(f"wrote {res / 'det_band.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
