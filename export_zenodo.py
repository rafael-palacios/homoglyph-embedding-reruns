#!/usr/bin/env python3
"""Package code, datasets and results for the Zenodo record of the paper (no GPU).

Writes to --out (default $WORK/zenodo):

  homoglyph-embedding-reruns-v<version>.zip   this repository at HEAD (git archive)
  datasets-v<version>.zip                     every dataset of the paper as UTF-8 CSV
                                              (fraudulent_name, real_name, label), with the
                                              generation reports, a manifest, the data README,
                                              NOTICE and the AGPL-3.0 text
  results-v<version>.zip                      the aggregated result tables of $WORK/results
  scores-v<version>.zip                       (--scores) per-run test scores and metrics of $WORK/runs
  itau-model-code-4f93925.zip                 (--include-itau) the paper's model code at commit 4f93925;
                                              only with the permission of its owners, since that
                                              repository has no license
  README.md, LICENSES/, NOTICE.md             copied for upload as separate files
  SHA256SUMS.txt                              checksums of everything above

Datasets exported (whatever exists in $WORK/data):
  woodbridge_p{0,1,2}          Woodbridge domain-name benchmark, partitions p0 (original split) to p2
  woodbridge_ctrl_p{0,1,2}     shortcut-controlled versions
  woodbridge_hosrc{0,1,2}_p0   held-out substitution folds (train, validation, test = held-out, test_seen)
  synthetic_p{0,1,2}           synthetic substitution benchmark
  synthetic_ctrl_p{0,1,2}      its shortcut-controlled versions
  process                      Woodbridge process-name test split

Usage:
  python export_zenodo.py --work $WORK --version 1.0 [--scores] [--include-itau --itau $ITAU]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET = re.compile(r"^(woodbridge|synthetic)(_ctrl|_hosrc\d+)?_p\d+$|^process$")
ITAU_COMMIT = "4f93925"
SPLIT_ORDER = ["train", "validation", "test", "test_seen"]


def zip_open(path: Path) -> zipfile.ZipFile:
    return zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True)


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def export_code(out: Path, version: str) -> dict:
    commit = git("rev-parse", "HEAD", cwd=HERE)
    dirty = git("status", "--porcelain", "--untracked-files=no", cwd=HERE)
    if dirty:
        print("WARNING: the repository has uncommitted changes; the code zip holds HEAD only:\n" + dirty)
    target = out / f"homoglyph-embedding-reruns-v{version}.zip"
    subprocess.run(["git", "archive", "--format=zip", f"--prefix=homoglyph-embedding-reruns-v{version}/",
                    "-o", str(target), "HEAD"], cwd=HERE, check=True)
    print(f"code: {target.name} (commit {commit[:7]})")
    return {"file": target.name, "commit": commit}


def split_key(name: str) -> tuple[int, str]:
    return (SPLIT_ORDER.index(name) if name in SPLIT_ORDER else len(SPLIT_ORDER), name)


def export_datasets(work: Path, out: Path, version: str) -> list[dict]:
    data = work / "data"
    folders = sorted(p for p in data.iterdir() if p.is_dir() and DATASET.match(p.name))
    skipped = sorted(p.name for p in data.iterdir() if p.is_dir() and not DATASET.match(p.name))
    if skipped:
        print(f"datasets: not exported (not part of the paper): {', '.join(skipped)}")
    target = out / f"datasets-v{version}.zip"
    manifest = []
    with zip_open(target) as zf:
        for folder in folders:
            for pkl in sorted(folder.glob("*.pkl"), key=lambda p: split_key(p.stem)):
                with pkl.open("rb") as handle:
                    rows = pickle.load(handle)
                name = f"data/{folder.name}/{pkl.stem}.csv"
                with zf.open(name, "w", force_zip64=True) as raw:
                    text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                    writer = csv.writer(text)
                    writer.writerow(["fraudulent_name", "real_name", "label"])
                    writer.writerows(rows)
                    text.flush()
                    text.detach()
                spoofs = int(sum(int(r[2]) for r in rows))
                manifest.append({"dataset": folder.name, "split": pkl.stem, "pairs": len(rows),
                                 "spoofs": spoofs, "negatives": len(rows) - spoofs, "file": name})
                print(f"  {name}: {len(rows):,} pairs, {spoofs:,} spoofs")
            for report in sorted(folder.glob("*.json")):
                zf.write(report, f"data/{folder.name}/{report.name}")
        if (data / "partitions.json").exists():
            zf.write(data / "partitions.json", "data/partitions.json")
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["dataset", "split", "pairs", "spoofs", "negatives", "file"])
        writer.writeheader()
        writer.writerows(manifest)
        zf.writestr("data/MANIFEST.csv", buf.getvalue())
        zf.write(HERE / "zenodo" / "README.md", "README.md")
        zf.write(HERE / "NOTICE.md", "NOTICE.md")
        zf.write(HERE / "LICENSES" / "AGPL-3.0.txt", "LICENSES/AGPL-3.0.txt")
    print(f"datasets: {target.name} ({len(manifest)} files)")
    return manifest


def export_results(work: Path, out: Path, version: str) -> str:
    res = work / "results"
    target = out / f"results-v{version}.zip"
    with zip_open(target) as zf:
        for path in sorted(res.rglob("*")):
            if path.is_file() and not path.name.startswith("."):
                zf.write(path, f"results/{path.relative_to(res)}")
        zf.write(HERE / "LICENSES" / "MIT.txt", "LICENSES/MIT.txt")
    print(f"results: {target.name}")
    return target.name


def export_scores(work: Path, out: Path, version: str) -> str:
    runs = work / "runs"
    target = out / f"scores-v{version}.zip"
    keep = {"scores.npy", "labels.npy", "metrics.json"}
    n = 0
    with zip_open(target) as zf:
        for path in sorted(runs.rglob("*")):
            if path.is_file() and path.name in keep:
                zf.write(path, f"runs/{path.relative_to(runs)}")
                n += 1
    print(f"scores: {target.name} ({n} files)")
    return target.name


def export_itau(itau: Path, out: Path) -> str:
    git("cat-file", "-e", f"{ITAU_COMMIT}^{{commit}}", cwd=itau)
    target = out / f"itau-model-code-{ITAU_COMMIT}.zip"
    subprocess.run(["git", "archive", "--format=zip", f"--prefix=Itau-{ITAU_COMMIT}/", "-o", str(target),
                    ITAU_COMMIT], cwd=itau, check=True)
    print(f"model code: {target.name}")
    return target.name


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=os.environ.get("WORK"), help="working folder ($WORK)")
    ap.add_argument("--out", help="output folder (default $WORK/zenodo)")
    ap.add_argument("--version", default="1.0")
    ap.add_argument("--scores", action="store_true", help="also pack per-run scores (about 0.6 GB)")
    ap.add_argument("--include-itau", action="store_true",
                    help="also pack the paper's model code (only with its owners' permission)")
    ap.add_argument("--itau", default=os.environ.get("ITAU"), help="clone of github.com/setliu22/Itau")
    args = ap.parse_args()
    if not args.work:
        raise SystemExit("set --work or WORK")
    work = Path(args.work)
    out = Path(args.out) if args.out else work / "zenodo"
    out.mkdir(parents=True, exist_ok=True)

    summary = {"version": args.version, "code": export_code(out, args.version)}
    summary["datasets"] = export_datasets(work, out, args.version)
    summary["results"] = export_results(work, out, args.version)
    if args.scores:
        summary["scores"] = export_scores(work, out, args.version)
    if args.include_itau:
        if not args.itau:
            raise SystemExit("--include-itau needs --itau or ITAU")
        summary["itau"] = export_itau(Path(args.itau), out)

    shutil.copy(HERE / "zenodo" / "README.md", out / "README.md")
    shutil.copy(HERE / "NOTICE.md", out / "NOTICE.md")
    (out / "LICENSES").mkdir(exist_ok=True)
    for name in ("AGPL-3.0.txt", "MIT.txt"):
        shutil.copy(HERE / "LICENSES" / name, out / "LICENSES" / name)
    (out / "export_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    lines = [f"{sha256(p)}  {p.relative_to(out)}" for p in files]
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    total = sum(p.stat().st_size for p in files)
    print(f"wrote {out} ({len(files)} files, {total / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
