#!/usr/bin/env python3
"""Where in a name do the models find the spoof? Occlusion of the candidate image (no training).

For a sample of test spoofs whose candidate has the reference's length and differs from it by character
substitutions, the candidate image is occluded window by window (--window px wide, --step px apart, set to the
background) and the drop of the model's spoof logit is recorded. A model that compares the two names should lose
most when the window covers a substituted character. Reported per model:

  hit_window      share of spoofs whose most important window overlaps a substituted character
  chance_window   the same for a window drawn at random (share of windows that overlap one)
  hit_char        share of spoofs whose most important character (largest drop among the windows that overlap
                  it) is a substituted one; chance_char = substituted characters / name length
  drop_sub, drop_other  mean logit drop of windows on substituted characters and of the other windows

Character spans come from the font's advance widths (DejaVu Sans, the renderer's font size), measured from the
first ink column, as the paper's datasets crop the image to its ink before slicing. Runs on the GPU or CPU.

Writes $WORK/results/occlusion.csv (one row per run and sample) and occlusion_pairs.csv.gz (per spoof).

Example:
  python occlusion.py --auto --pairs-from woodbridge_p0 --sample 2000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from latency import load_model, preprocess  # noqa: E402


def char_spans(name: str, height: int) -> list[tuple[float, float]]:
    from matplotlib import font_manager
    from PIL import ImageFont

    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans", fallback_to_default=False), int(height * 0.8))
    left = font.getbbox(name)[0]
    edges = [font.getlength(name[:i]) - left for i in range(len(name) + 1)]
    return [(edges[i], edges[i + 1]) for i in range(len(name))]


def crop(image: np.ndarray) -> np.ndarray:
    content = np.flatnonzero(~np.all(image == image[0, 0], axis=0))
    return image[:, content[0]:content[-1] + 1] if content.size else image


def logits(model, cfg, cands: list[np.ndarray], refs: list[np.ndarray], dev, batch: int) -> np.ndarray:
    import torch

    out = []
    no_crop = {**cfg, "remove_padding": False}  # images are already cropped; occluded edges must stay
    with torch.no_grad():
        for i in range(0, len(cands), batch):
            xa, la = preprocess(cands[i:i + batch], no_crop)
            xb, lb = preprocess(refs[i:i + batch], no_crop)
            out.append(model(xa.to(dev), la.to(dev), xb.to(dev), lb.to(dev)).float().cpu().numpy())
    return np.concatenate(out)


def analyse(run: Path, rows, args, dev) -> tuple[dict, pd.DataFrame]:
    from rendering.renderer import render_name

    model, cfg = load_model(run, dev)
    if cfg["architecture"] in ("woodbridge_original",):
        raise SystemExit("occlusion is implemented for the models trained with the paper's renderer")
    h, bg = int(cfg["image_height"]), str(cfg["background"])
    background = 0.0 if bg == "black" else 1.0
    per_pair = []
    for cand, ref, _ in rows:
        ci, ri = crop(render_name(cand, height=h, background=bg)), crop(render_name(ref, height=h, background=bg))
        spans = char_spans(cand, h)
        subs = [i for i, (a, b) in enumerate(zip(cand, ref)) if a != b]
        starts = list(range(0, max(ci.shape[1] - args.window, 0) + 1, args.step))
        variants = [ci]
        for s in starts:
            v = ci.copy()
            v[:, s:s + args.window] = background
            variants.append(v)
        z = logits(model, cfg, variants, [ri] * len(variants), dev, args.batch)
        drops = z[0] - z[1:]
        overlap = np.array([[min(s + args.window, b) > max(s, a) for (a, b) in spans] for s in starts])  # [win, char]
        on_sub = overlap[:, subs].any(1)
        best = int(np.argmax(drops))
        char_drop = np.array([drops[overlap[:, j]].max() if overlap[:, j].any() else -np.inf for j in range(len(cand))])
        per_pair.append({"run": str(run), "candidate": cand, "reference": ref, "logit": float(z[0]),
                         "hit_window": bool(on_sub[best]), "chance_window": float(on_sub.mean()),
                         "hit_char": bool(int(np.argmax(char_drop)) in subs), "chance_char": len(subs) / len(cand),
                         "drop_sub": float(drops[on_sub].mean()) if on_sub.any() else np.nan,
                         "drop_other": float(drops[~on_sub].mean()) if (~on_sub).any() else np.nan})
    frame = pd.DataFrame(per_pair)
    summary = {"run": str(run), "model": cfg["architecture"], "pairs": len(frame),
               **{c: float(frame[c].mean()) for c in ("hit_window", "chance_window", "hit_char", "chance_char",
                                                         "drop_sub", "drop_other")}}
    print(f"{cfg['architecture']:24s} hit(window) {summary['hit_window']:.3f} vs chance {summary['chance_window']:.3f}   "
          f"hit(char) {summary['hit_char']:.3f} vs chance {summary['chance_char']:.3f}", flush=True)
    return summary, frame


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="*", default=[])
    ap.add_argument("--auto", action="store_true",
                    help="seed-7 p0 runs of every model trained on woodbridge_p0 and woodbridge_ctrl_p0")
    ap.add_argument("--pairs-from", default="woodbridge_p0", help="dataset whose test spoofs are occluded")
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--non-ascii-only", action="store_true", default=True,
                    help="only spoofs with at least one non-ASCII substitution (default)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--itau", default=None)
    ap.add_argument("--work", default=None)
    args = ap.parse_args()
    work = common.work_root(args.work)
    common.setup(common.itau_root(args.itau), work)
    import torch

    dev = torch.device("cpu") if args.cpu else common.device()
    test = common.read_rows(work / "data" / args.pairs_from / "test.pkl")
    pool = [r for r in test if r[2] == 1 and len(r[0]) == len(r[1]) and r[0] != r[1]
            and (not args.non_ascii_only or any(ord(a) > 127 for a, b in zip(r[0], r[1]) if a != b))]
    rng = np.random.default_rng(0)
    rows = [pool[i] for i in rng.choice(len(pool), min(args.sample, len(pool)), replace=False)]
    runs = list(args.runs)
    if args.auto:
        for data in ("woodbridge_p0", "woodbridge_ctrl_p0"):
            # woodbridge_original uses its own renderer (150x12 px, Arial), so occlusion does not apply to it
            runs += sorted(p.parents[1] for p in (work / "runs" / data).glob("*/seed7/train/best.pt")
                           if "__" not in p.parents[2].name and p.parents[2].name != "woodbridge_original")
    summaries, frames = [], []
    for run in runs:
        s, f = analyse(run, rows, args, dev)
        s["training_data"] = run.parent.parent.name
        s["pairs_from"] = args.pairs_from
        summaries.append(s)
        frames.append(f)
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(summaries)
    path = res / "occlusion.csv"
    if path.exists():
        old = pd.read_csv(path)
        out = pd.concat([old[~(old.run.isin(out.run) & (old.pairs_from == args.pairs_from))], out], ignore_index=True)
    out.to_csv(path, index=False)
    pd.concat(frames).assign(pairs_from=args.pairs_from).to_csv(res / f"occlusion_pairs_{args.pairs_from}.csv.gz",
                                                                 index=False)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
