#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# This file is a derivative of run_siamese.py in github.com/endgameinc/homoglyph (Woodbridge et al., 2018;
# Copyright Endgame, Inc.), which is licensed under the GNU Affero General Public License v3.0. It is
# distributed under the same license (LICENSES/AGPL-3.0.txt). The rest of this repository is MIT-licensed.
"""The Siamese network of Woodbridge et al. (2018) as published, re-implemented in PyTorch.

Follows their public code (github.com/endgameinc/homoglyph, run_siamese.py, Keras 1.2.2) line by line:

  input       each name lower-cased and drawn with PIL in a 150 x 12 single-channel float image ('F' mode,
              ink 1.0 on 0.0), font size 10, at (0, 0); their font is Arial (--font; see below)
  encoder     Conv2D 128 5x5 (valid) - LeakyReLU 0.1 - MaxPool 2x2 - Conv2D 64 3x3 (valid) - LeakyReLU 0.1 -
              MaxPool 2x2 - Flatten - Dense 32 (linear); Glorot-uniform weights and zero biases (Keras defaults)
  distance    Euclidean distance between the two 32-d embeddings (a small constant inside the root, as theirs)
  loss        contrastive loss (Hadsell et al., 2006) with margin 1, label 1 = spoof (similar pair)
  optimizer   RMSprop, learning rate 1e-3, rho 0.9, epsilon 1e-8 (Keras 1.2.2 defaults), batch size 8

Their protocol picks the number of epochs (at most 25) on the validation split and retrains from scratch for
that many epochs; here, as for every model of the paper, the model is trained for 25 epochs and the epoch with
the best validation ROC-AUC is kept, which selects the same epoch without a second run. The score of a pair is
1 / (1 + distance), a monotone transform of their -distance (same ROC-AUC), in (0, 1].

The paper's names are stored without ".com" (make_partitions.py), so the images hold the domain without its
TLD. Arial is not redistributable: pass --font /path/to/Arial.ttf; otherwise the metric-compatible Liberation
Sans is used if found, else DejaVu Sans (the font used is written to metrics.json).

Usage:
  python woodbridge_original.py --data $WORK/data/woodbridge_p0 --seed 7 \
      --out $WORK/runs/woodbridge_p0/woodbridge_original/seed7
  python woodbridge_original.py --run <run folder> --pairs <pairs.pkl> --name process [--font F.ttf]

Writes the same files as run_one.py / evaluate.py (train/metrics.json, train/best.pt, evals/<name>/metrics.json,
scores.npy, labels.npy), so aggregate.py and the CPU analyses read the runs like any other.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

IMAGE_SIZE = (150, 12)  # PIL (width, height), as theirs
FONT_SIZE = 10
FONT_CANDIDATES = (
    "~/.fonts/Arial.ttf", "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/arial.ttf", "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "~/.fonts/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
)


def default_font() -> str:
    for path in FONT_CANDIDATES:
        p = Path(path).expanduser()
        if p.exists():
            return str(p)
    import matplotlib

    return str(Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf" / "DejaVuSans.ttf")


_FONT = None


def _init(font_path: str) -> None:
    global _FONT
    from PIL import ImageFont

    _FONT = ImageFont.truetype(font_path, FONT_SIZE)


def _render(name: str) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.new("F", IMAGE_SIZE)
    ImageDraw.Draw(img).text((0, 0), name.lower(), font=_FONT)
    return np.clip(np.round(np.asarray(img) * 255), 0, 255).astype(np.uint8)


def render_names(names: list[str], font: str, cache_dir: Path, workers: int) -> np.ndarray:
    key = hashlib.sha1(("\n".join(names) + "\0" + font).encode("utf-8")).hexdigest()[:20]
    path = cache_dir / f"{key}.npy"
    if path.exists():
        return np.load(path)
    with Pool(workers, initializer=_init, initargs=(font,)) as pool:
        images = np.stack(pool.map(_render, names, chunksize=2000))
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}.npy")
    np.save(tmp, images)
    os.replace(tmp, path)
    return images


class PairTensors:
    """Unique names of a pair file rendered once, kept on the device as uint8; pairs are index pairs."""

    def __init__(self, rows, font: str, cache_dir: Path, workers: int, device) -> None:
        import torch

        names = sorted({n for c, r, _ in rows for n in (c, r)})
        index = {n: i for i, n in enumerate(names)}
        self.images = torch.from_numpy(render_names(names, font, cache_dir, workers)).to(device)
        self.a = torch.tensor([index[c] for c, _, _ in rows], device=device)
        self.b = torch.tensor([index[r] for _, r, _ in rows], device=device)
        self.y = torch.tensor([float(y) for _, _, y in rows], device=device)

    def batch(self, idx):
        f = lambda i: (self.images[i].float() / 255.0).unsqueeze(1)  # noqa: E731  [B, 1, 12, 150]
        return f(self.a[idx]), f(self.b[idx]), self.y[idx]


def build_model():
    import torch.nn as nn

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Conv2d(1, 128, 5), nn.LeakyReLU(0.1), nn.MaxPool2d(2),
                                     nn.Conv2d(128, 64, 3), nn.LeakyReLU(0.1), nn.MaxPool2d(2),
                                     nn.Flatten(), nn.Linear(64 * 1 * 35, 32))
            for m in self.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)

        def forward(self, x):
            return self.net(x)

    return Encoder()


def distance(encoder, xa, xb):
    import torch

    return torch.sqrt(((encoder(xa) - encoder(xb)) ** 2 + 5e-5).sum(1))


def contrastive(d, y, margin: float = 1.0):
    import torch

    return (y * d.pow(2) + (1 - y) * torch.clamp(margin - d, min=0).pow(2)).mean()


def predict(encoder, data: PairTensors, batch: int = 4096) -> np.ndarray:
    import torch

    encoder.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(data.y), batch):
            idx = torch.arange(start, min(start + batch, len(data.y)), device=data.y.device)
            xa, xb, _ = data.batch(idx)
            out.append((1.0 / (1.0 + distance(encoder, xa, xb))).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def threshold_metrics(labels, scores, threshold) -> dict:
    from sklearn.metrics import confusion_matrix, matthews_corrcoef

    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"threshold": float(threshold), "accuracy": float((tp + tn) / len(labels)), "precision": float(prec),
            "recall": float(rec), "f1": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
            "mcc": float(matthews_corrcoef(labels, pred)), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def best_f1_threshold(labels, scores) -> float:
    from sklearn.metrics import precision_recall_curve

    p, r, t = precision_recall_curve(labels, scores)
    if t.size == 0:
        return 0.5
    f1 = np.divide(2 * p[:-1] * r[:-1], p[:-1] + r[:-1], out=np.zeros_like(p[:-1]), where=(p[:-1] + r[:-1]) > 0)
    return float(t[int(np.argmax(f1))])


def score_metrics(labels, scores, validation_threshold) -> dict:
    from sklearn.metrics import roc_auc_score

    both = 0 < labels.sum() < len(labels)
    out = {"n": int(len(labels)), "positives": int(labels.sum()),
           "roc_auc": float(roc_auc_score(labels, scores)) if both else float("nan"),
           "tpr_at_fpr_0.001": common.tpr_at_fpr(labels, scores, 1e-3) if both else float("nan"),
           "tpr_at_fpr_0.01": common.tpr_at_fpr(labels, scores, 1e-2) if both else float("nan"),
           "at_0_5": threshold_metrics(labels, scores, 0.5)}
    if validation_threshold is not None:
        out["at_validation_threshold"] = threshold_metrics(labels, scores, validation_threshold)
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def evaluate(run: Path, pairs: Path, name: str, font: str | None, workers: int, cache_dir: Path) -> dict:
    import torch

    dev = common.device()
    ckpt = torch.load(run / "train" / "best.pt", map_location=dev, weights_only=False)
    train = json.loads((run / "train" / "metrics.json").read_text())
    encoder = build_model().to(dev)
    encoder.load_state_dict(ckpt["model"])
    rows = common.read_rows(pairs)
    use_font = font or train["resolved_config"]["font_path"]
    data = PairTensors(rows, use_font, cache_dir, workers, dev)
    scores = predict(encoder, data)
    labels = np.array([y for _, _, y in rows], dtype=np.int64)
    threshold = float(train["validation"]["best_f1_threshold"])
    result = {"run_dir": str(run), "pairs": str(pairs), "font": font or f"{use_font} (training font)",
              "architecture": "woodbridge_original", "seed": int(ckpt["config"]["seed"]),
              "best_epoch": int(ckpt["best_epoch"]), "validation_threshold": threshold,
              **score_metrics(labels, scores, threshold)}
    if font:
        covered = common.font_coverage(rows, font)
        result["font_coverage"] = float(covered.mean())
        result["covered_pairs"] = score_metrics(labels[covered], scores[covered], threshold)
    out = run / "evals" / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "scores.npy", scores.astype(np.float32))
    np.save(out / "labels.npy", labels.astype(np.int8))
    write_json(out / "metrics.json", result)
    return result


def train(args, cache_dir: Path) -> None:
    import torch
    from sklearn.metrics import roc_auc_score

    common_seed = int(args.seed)
    torch.manual_seed(common_seed)
    np.random.seed(common_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dev = common.device()
    font = args.font or default_font()
    config = {"architecture": "woodbridge_original", "seed": common_seed, "font_path": font, "font_size": FONT_SIZE,
              "image_size": list(IMAGE_SIZE), "batch_size": args.batch_size, "learning_rate": 1e-3,
              "optimizer": "RMSprop(alpha=0.9, eps=1e-8)", "loss": "contrastive, margin 1", "max_epochs": args.epochs,
              "dataset": args.data.name}
    t0 = time.perf_counter()
    tr = PairTensors(common.read_rows(args.data / "train.pkl"), font, cache_dir, args.workers, dev)
    va = PairTensors(common.read_rows(args.data / "validation.pkl"), font, cache_dir, args.workers, dev)
    print(f"rendered {len(tr.images)} + {len(va.images)} names in {time.perf_counter() - t0:.0f} s with {font}",
          flush=True)
    encoder = build_model().to(dev)
    opt = torch.optim.RMSprop(encoder.parameters(), lr=1e-3, alpha=0.9, eps=1e-8)
    gen = torch.Generator(device="cpu").manual_seed(common_seed)
    out = args.out / "train"
    out.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)
    best_auc, best_epoch, history, seconds = -1.0, 0, [], 0.0
    yv = va.y.cpu().numpy()
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        encoder.train()
        order = torch.randperm(len(tr.y), generator=gen).to(dev)
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            xa, xb, y = tr.batch(order[i:i + args.batch_size])
            loss = contrastive(distance(encoder, xa, xb), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(y)
        auc = float(roc_auc_score(yv, predict(encoder, va)))
        elapsed = time.perf_counter() - start
        seconds += elapsed
        history.append({"epoch": epoch, "train_loss": total / len(order), "validation_roc_auc": auc, "seconds": elapsed})
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            torch.save({"model": encoder.state_dict(), "config": config, "best_epoch": epoch}, out / "best.pt")
        print(f"epoch={epoch}/{args.epochs} train_loss={total / len(order):.5f} val_auc={auc:.6f} ({elapsed:.0f} s)",
              flush=True)
    encoder.load_state_dict(torch.load(out / "best.pt", map_location=dev, weights_only=False)["model"])
    sv = predict(encoder, va)
    thr = best_f1_threshold(yv, sv)
    write_json(out / "metrics.json", {
        "status": "complete", "dataset": args.data.name, "architecture": "woodbridge_original", "resolved_config": config,
        "best_validation_roc_auc": best_auc, "best_epoch": best_epoch, "epochs_completed": len(history),
        "trainable_parameter_count": sum(p.numel() for p in encoder.parameters()),
        "training_seconds": seconds,
        "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated(dev)) if torch.cuda.is_available() else None,
        "validation": {"roc_auc": float(roc_auc_score(yv, sv)), "best_f1_threshold": thr,
                       "at_best_f1": threshold_metrics(yv.astype(int), sv, thr),
                       "at_0_5": threshold_metrics(yv.astype(int), sv, 0.5)},
        "history": history, "test_set_used": False})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="train: folder with train.pkl, validation.pkl, test.pkl")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, help="train: run folder")
    ap.add_argument("--run", type=Path, help="evaluate: run folder")
    ap.add_argument("--pairs", type=Path, help="evaluate: pair file")
    ap.add_argument("--name", help="evaluate: evaluation name")
    ap.add_argument("--font", default=None, help="train: font file (default Arial if found); evaluate: render with it")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4, help="processes used to render names")
    ap.add_argument("--work", default=None)
    args = ap.parse_args()
    cache_dir = common.work_root(args.work) / "woodbridge_original_cache"

    if args.run:
        out = args.run / "evals" / args.name
        if (out / "metrics.json").exists():
            print(f"already evaluated: {out}")
            return 0
        r = evaluate(args.run, args.pairs.resolve(), args.name, args.font, args.workers, cache_dir)
        print(f"{out}: ROC-AUC {r['roc_auc']:.6f}", flush=True)
        return 0
    if not (args.data and args.out):
        raise SystemExit("give --data and --out to train, or --run, --pairs and --name to evaluate")
    if (args.out / "evals" / "test" / "metrics.json").exists():
        print(f"already finished: {args.out}")
        return 0
    if not (args.out / "train" / "metrics.json").exists():
        train(args, cache_dir)
    r = evaluate(args.out, (args.data / "test.pkl").resolve(), "test", None, args.workers, cache_dir)
    t = json.loads((args.out / "train" / "metrics.json").read_text())
    print(f"{args.out}: best epoch {t['best_epoch']}, validation ROC-AUC {t['best_validation_roc_auc']:.6f}, "
          f"test ROC-AUC {r['roc_auc']:.6f}, test accuracy@0.5 {r['at_0_5']['accuracy']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
