#!/usr/bin/env python3
"""Inference cost of screening one candidate name against a list of N protected names (no training).

For every trained model given, on the GPU (or CPU) it runs on:

  render      names rendered per second (CPU, one process): needed once per protected name and once per
              candidate
  encode      protected names encoded per second, from rendered images: the per-name representation that can be
              computed once and stored (the embedding of an independent encoder; the slice sequence after the
              Conv1D frontend for cross-attention and the Interaction CNN, whose pair head must still run per pair)
  score       seconds to score ONE candidate against N stored protected names (N = 10^4, 10^5, 10^6 by default):
              independent encoders run only their small pair head on the stored embeddings; pairwise models run
              their cross-attention or interaction head on every pair. GlyphNet scores the candidate alone (one
              forward pass, whatever N).
  memory      size of the stored representations of N names

Measurements longer than --max-seconds, or stored representations above --max-store-gb, are measured at the
largest N that fits and extrapolated linearly (column "extrapolated"). Times are medians over --repeats
candidates after one warm-up. Write the GPU type with the results: the 1g.18gb and 3g.71gb MIG slices differ.

Usage:
  python latency.py --auto                       # p0 seed-7 run of every Woodbridge model (original data)
  python latency.py --runs $WORK/runs/woodbridge_p0/interaction_cnn/seed7 ... --out latency_large.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

INDEPENDENT = {"conv1d", "bilstm", "transformer", "whole_image_cnn", "crnn", "resnet18"}
PAIRWISE = {"cross_attention_1block", "cross_attention_2block", "interaction_cnn"}


def sync(dev) -> None:
    import torch

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def load_model(run: Path, dev):
    import torch
    from architecture_search.modeling import PairClassifier
    from architecture_search.training import _load_checkpoint

    if (run / "train" / "metrics.json").exists() and \
            json.loads((run / "train" / "metrics.json").read_text())["architecture"] == "woodbridge_original":
        import woodbridge_original as wo

        model = wo.build_model().to(dev)
        model.load_state_dict(torch.load(run / "train" / "best.pt", map_location=dev, weights_only=False)["model"])
        cfg = json.loads((run / "train" / "metrics.json").read_text())["resolved_config"]
        return model.eval(), cfg
    ckpt = _load_checkpoint(run / "train" / "best.pt", dev)
    cfg = ckpt["resolved_config"]
    model = PairClassifier(cfg).to(dev)
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg


def preprocess(images: list[np.ndarray], cfg: dict):
    """Rendered images -> the model's input batch (crop padding, slice or keep whole), as the paper's datasets."""
    import torch
    from architecture_search.data import collate_pairs, collate_whole_images
    from extra_models import WHOLE_IMAGE
    from rendering.slicer import slice_image

    out = []
    for image in images:
        if cfg.get("remove_padding", True):
            content = np.flatnonzero(~np.all(image == image[0, 0], axis=0))
            if content.size:
                image = image[:, content[0]:content[-1] + 1]
        if cfg["architecture"] in WHOLE_IMAGE:
            out.append(torch.from_numpy(np.asarray(image, dtype=np.float32)).unsqueeze(0))
        else:
            w = int(cfg["slice_width"])
            if image.shape[1] < w:
                image = np.concatenate([image, np.full((image.shape[0], w - image.shape[1]), image[0, 0],
                                                       dtype=np.float32)], axis=1)
            out.append(torch.from_numpy(slice_image(image, slice_width=w, stride=int(cfg["stride"]))))
    collate = collate_whole_images if cfg["architecture"] in WHOLE_IMAGE else collate_pairs
    x, lengths, _, _, _ = collate([(t, t, torch.tensor(0.0)) for t in out])
    return x, lengths


def render(names: list[str], cfg: dict) -> tuple[list[np.ndarray], float]:
    start = time.perf_counter()
    if cfg["architecture"] == "woodbridge_original":
        import woodbridge_original as wo

        wo._init(cfg["font_path"])
        images = [wo._render(n).astype(np.float32) / 255.0 for n in names]
    else:
        from rendering.renderer import render_name

        images = [render_name(n, height=int(cfg["image_height"]), background=str(cfg["background"])) for n in names]
    return images, (time.perf_counter() - start) / len(names)


class Screener:
    """Stores the representation of protected names and scores one candidate against them."""

    def __init__(self, model, cfg: dict, dev, batch: int) -> None:
        self.model, self.cfg, self.dev, self.batch = model, cfg, dev, batch
        self.arch = cfg["architecture"]

    def encode(self, images: list[np.ndarray]):
        import torch

        if self.arch == "woodbridge_original":
            x = torch.from_numpy(np.stack(images)).unsqueeze(1).to(self.dev)
            return self.model(x)
        x, lengths = preprocess(images, self.cfg)
        x, lengths = x.to(self.dev), lengths.to(self.dev)
        if self.arch in PAIRWISE:
            seq, mask, _ = self.model.encoder.encode_slices(x, lengths)
            return seq, mask
        if self.arch == "glyphnet":
            return self.model.net(x)
        return self.model.encoder(x, lengths)

    def store(self, images: list[np.ndarray], chunk: int = 2048):
        import torch

        parts = []
        with torch.no_grad():
            for i in range(0, len(images), chunk):
                parts.append(self.encode(images[i:i + chunk]))
        if self.arch in PAIRWISE:
            return parts  # list of (seq, mask) chunks, padded per chunk
        return torch.cat(parts)

    def score(self, cand, stored) -> None:
        import torch

        with torch.no_grad():
            if self.arch == "glyphnet":
                return
            if self.arch == "woodbridge_original":
                for i in range(0, len(stored), self.batch * 16):
                    torch.sqrt(((stored[i:i + self.batch * 16] - cand) ** 2).sum(1))
                return
            if self.arch in INDEPENDENT:
                for i in range(0, len(stored), self.batch * 16):
                    ref = stored[i:i + self.batch * 16]
                    self.model.pair_head(cand.expand(len(ref), -1), ref)
                return
            seq_c, mask_c = cand
            for seq, mask in stored:
                for i in range(0, len(seq), self.batch):
                    s, m = seq[i:i + self.batch], mask[i:i + self.batch]
                    self.model.pair_head(seq_c.expand(len(s), -1, -1), mask_c.expand(len(s), -1), s, m)

    @staticmethod
    def nbytes(stored) -> int:
        if isinstance(stored, list):
            return sum(s.element_size() * s.nelement() + m.element_size() * m.nelement() for s, m in stored)
        return stored.element_size() * stored.nelement()


def measure(run: Path, names: list[str], sizes: list[int], args, dev) -> list[dict]:
    model, cfg = load_model(run, dev)
    arch = cfg["architecture"]
    screener = Screener(model, cfg, dev, args.batch)
    base = min(max(sizes), args.base_names)
    images, render_s = render(names[:base], cfg)
    # Sorting by width keeps padding small within a chunk, as a deployed index would
    order = np.argsort([im.shape[1] for im in images])
    images = [images[i] for i in order]
    cand_images = images[:: max(1, len(images) // args.repeats)][: args.repeats]
    sync(dev)
    start = time.perf_counter()
    stored_base = screener.store(images)
    sync(dev)
    encode_s = (time.perf_counter() - start) / len(images)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rows = []
    for n in sizes:
        reps = int(np.ceil(n / base))
        extrapolated = reps > 1
        store_gb = Screener.nbytes(stored_base) * n / base / 2**30
        stored = stored_base
        if extrapolated and store_gb <= args.max_store_gb and arch not in PAIRWISE:
            import torch

            stored = torch.cat([stored_base] * reps)[:n]
            extrapolated = False
        times = []
        for k, im in enumerate([cand_images[0]] + cand_images):
            with __import__("torch").no_grad():
                cand = screener.encode([im])
            sync(dev)
            t = time.perf_counter()
            screener.score(cand, stored)
            sync(dev)
            if k:
                times.append(time.perf_counter() - t)
            if sum(times) > args.max_seconds:
                break
        score_s = float(np.median(times)) * (n / base if extrapolated else 1.0)
        rows.append({"run": str(run), "model": arch, "parameters": params, "protected_names": n,
                     "render_ms_per_name": render_s * 1e3, "encode_ms_per_name": encode_s * 1e3,
                     "score_seconds_per_candidate": score_s,
                     "pairs_per_second": (n / score_s) if score_s > 0 else float("inf"),
                     "stored_representation_gb": store_gb, "extrapolated": bool(extrapolated),
                     "device": device_name(dev)})
        print(f"{arch:24s} N={n:>8d}  score/candidate {score_s * 1e3:10.2f} ms  encode {encode_s * 1e3:.3f} ms/name  "
              f"store {store_gb:.3f} GB{'  (extrapolated)' if extrapolated else ''}", flush=True)
    return rows


def device_name(dev) -> str:
    import torch

    if dev.type != "cuda":
        return "cpu"
    mig = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return torch.cuda.get_device_name(dev) + (f" ({mig})" if mig.startswith("MIG") else "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="*", default=[])
    ap.add_argument("--auto", action="store_true", help="the p0 seed-7 run of every model in woodbridge_p0")
    ap.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000])
    ap.add_argument("--base-names", type=int, default=100_000, help="names actually rendered and stored")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-seconds", type=float, default=120.0)
    ap.add_argument("--max-store-gb", type=float, default=4.0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="default $WORK/results/latency.csv")
    ap.add_argument("--itau", default=None)
    ap.add_argument("--work", default=None)
    args = ap.parse_args()
    work = common.work_root(args.work)
    common.setup(common.itau_root(args.itau), work)
    import torch

    dev = torch.device("cpu") if args.cpu else common.device()
    runs = list(args.runs)
    if args.auto:
        runs += sorted(p.parent.parent for p in (work / "runs" / "woodbridge_p0").glob("*/seed7/train/best.pt")
                       if "__" not in p.parents[2].name)
    rows = common.read_rows(work / "data" / "woodbridge_p0" / "train.pkl")
    names = sorted({n for c, r, _ in rows for n in (c, r)})
    rng = np.random.default_rng(0)
    names = [names[i] for i in rng.permutation(len(names))]
    out = []
    for run in runs:
        out += measure(run, names, sorted(args.sizes), args, dev)
    path = args.out or work / "results" / "latency.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(out)
    if path.exists():
        old = pd.read_csv(path)
        frame = pd.concat([old[~(old.run.isin(frame.run) & old.device.isin(frame.device))], frame], ignore_index=True)
    frame.to_csv(path, index=False)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
