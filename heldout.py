#!/usr/bin/env python3
"""Held-out substitution datasets: test on homoglyph replacements that never occur in training.

All earlier experiments drew training spoofs, test spoofs and the substituted negatives of the controlled
data from one substitution inventory, so a model could have learned which replacement characters occur
instead of a general sense of visual similarity. This script splits the non-ASCII replacement characters
of a Woodbridge partition into groups, holds one group out, and builds a shortcut-controlled dataset in
which the held-out characters never appear in the training or validation splits:

  --group source  (default) a replacement belongs to the ASCII character it replaces (its most frequent
                  source in the aligned training spoofs, otherwise its NFD base letter): holding out the
                  sources {e, k, ...} removes every accented or modified variant of those letters
  --group mark    a replacement belongs to its modification, read from its Unicode name (ACUTE, CARON,
                  STROKE, HOOK, DOT BELOW, ...; non-Latin letters form one group): holding out CARON
                  removes every letter with a caron
  --group codepoint  every replacement character is its own group (weakest: unseen code points whose
                  look-alike variants may have been seen)

Groups are assigned to --folds folds balanced by their number of occurrences in the training spoofs
(greedy, largest first). For fold f, with H the held-out replacement characters:

  train.pkl, validation.pkl  pairs whose candidate contains no character of H. Negatives are the
                  Woodbridge negatives with substitutions drawn as in make_controlled.py, but only from
                  replacements outside H (shortcut-controlled, as woodbridge_ctrl).
  test.pkl        HELD-OUT test: spoofs whose every non-ASCII character is in H (at least one), and the
                  test negatives substituted with replacements from H only, with the number of non-ASCII
                  characters drawn from the held-out spoofs of the same length; negatives that could not
                  receive any held-out replacement are dropped (they would be ASCII-only, a class cue).
  test_seen.pkl   SEEN test: spoofs with no character of H, and the test negatives substituted from
                  replacements outside H (the woodbridge_ctrl test split without H).
  heldout_report.json  groups and characters held out, pair counts, non-ASCII distributions per class.

Spoofs that mix held-out and seen replacements are in neither test file (counted in the report).
Training and validation never contain a held-out character, so model selection never sees one either.

Example (CPU, a few minutes each):
  for F in 0 1 2; do python heldout.py --partition 0 --fold $F; done        # woodbridge_hosrc{F}_p0
  python heldout.py --partition 0 --fold 0 --group mark                     # woodbridge_homark0_p0
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from make_controlled import counts_by_length, histogram, length_bucket, non_ascii, substitute  # noqa: E402

PREFIX = {"source": "hosrc", "mark": "homark", "codepoint": "hocp"}


def aligned_substitutions(rows) -> Counter:
    """(source, replacement) counts over the aligned (equal-length) spoofs, non-ASCII replacements only."""
    pairs: Counter = Counter()
    for cand, ref, label in rows:
        if label == 1 and len(cand) == len(ref):
            for a, b in zip(ref, cand):
                if a != b and ord(b) > 127:
                    pairs[(a, b)] += 1
    return pairs


def nfd_base(ch: str) -> str | None:
    base = unicodedata.normalize("NFD", ch)[0]
    return base.lower() if ord(base) < 128 and base.isalnum() else None


def mark_group(ch: str) -> str:
    name = unicodedata.name(ch, "")
    if not name.startswith("LATIN"):
        return "NON-LATIN"
    if " WITH " in name:
        return name.split(" WITH ", 1)[1].split(" AND ")[0]
    return "OTHER LATIN"  # e.g. dotless i, small capitals, IPA letters


def group_of(chars: set[str], pairs: Counter, mode: str) -> dict[str, str]:
    majority: dict[str, Counter] = defaultdict(Counter)
    for (a, b), n in pairs.items():
        majority[b][a] += n
    out = {}
    for ch in chars:
        if mode == "codepoint":
            out[ch] = f"U+{ord(ch):04X}"
        elif mode == "mark":
            out[ch] = mark_group(ch)
        else:
            src = majority[ch].most_common(1)[0][0] if ch in majority else nfd_base(ch)
            out[ch] = src.lower() if src else "other"
    return out


def assign_folds(weights: dict[str, int], folds: int) -> dict[str, int]:
    totals = [0] * folds
    out = {}
    for g in sorted(weights, key=lambda g: (-weights[g], g)):
        k = int(np.argmin(totals))
        out[g] = k
        totals[k] += weights[g]
    return out


def restricted_table(pairs: Counter, rows, allowed: set[str]):
    """make_controlled.substitution_table restricted to replacements in ``allowed``."""
    occurrences: Counter = Counter()
    for cand, ref, label in rows:
        if label == 1 and len(cand) == len(ref):
            occurrences.update(ref)
    counts: dict[str, Counter] = defaultdict(Counter)
    for (a, b), n in pairs.items():
        if b in allowed:
            counts[a][b] += n
    table = {}
    for source, counter in counts.items():
        replacements = sorted(counter)
        w = np.array([counter[r] for r in replacements], dtype=float)
        table[source] = (w.sum() / max(occurrences[source], 1), replacements, w / w.sum())
    return table


def substitute_negatives(rows, table, counts, rng, *, drop_unsubstituted: bool):
    out, shortfall, dropped = [], 0, 0
    for cand, ref, label in rows:
        if label == 0:
            k = int(rng.choice(counts[max(length_bucket(cand), 1)]))
            new, done = substitute(cand, k, table, rng)
            shortfall += k - done
            if drop_unsubstituted and done == 0:
                dropped += 1
                continue
            if new != ref:
                cand = new
        out.append((cand, ref, label))
    return out, shortfall, dropped


def describe(rows) -> dict:
    return {"rows": len(rows), "positives": sum(y for _, _, y in rows),
            "non_ascii_positive": histogram(non_ascii(c) for c, _, y in rows if y == 1),
            "non_ascii_negative": histogram(non_ascii(c) for c, _, y in rows if y == 0)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partition", type=int, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--group", choices=sorted(PREFIX), default="source")
    ap.add_argument("--work", default=None)
    args = ap.parse_args()
    if not 0 <= args.fold < args.folds:
        raise SystemExit("--fold must be in [0, --folds)")
    work = common.work_root(args.work)
    src = work / "data" / f"woodbridge_p{args.partition}"
    dst = work / "data" / f"woodbridge_{PREFIX[args.group]}{args.fold}_p{args.partition}"
    data = {s: common.read_rows(src / f"{s}.pkl") for s in ("train", "validation", "test")}

    pairs = aligned_substitutions(data["train"])
    chars = {ch for rows in data.values() for c, _, y in rows if y == 1 for ch in c if ord(ch) > 127}
    groups = group_of(chars, pairs, args.group)
    weights: Counter = Counter()
    for c, _, y in data["train"]:
        if y == 1:
            weights.update(groups[ch] for ch in c if ord(ch) > 127)
    for g in set(groups.values()):
        weights.setdefault(g, 0)
    fold_of = assign_folds(dict(weights), args.folds)
    held_groups = sorted(g for g, k in fold_of.items() if k == args.fold)
    held = {ch for ch, g in groups.items() if fold_of[g] == args.fold}
    seen = {b for _, b in pairs} - held

    def touched(name: str) -> bool:
        return any(ch in held for ch in name)

    def pure_held(name: str) -> bool:
        extra = [ch for ch in name if ord(ch) > 127]
        return bool(extra) and all(ch in held for ch in extra)

    rng = np.random.default_rng(5000 + 100 * args.fold + 10 * list(PREFIX).index(args.group) + args.partition)
    seen_table = restricted_table(pairs, data["train"], seen)
    held_table = restricted_table(pairs, data["train"], held)
    train_pos_kept = [r for r in data["train"] if r[2] == 1 and not touched(r[0])]
    seen_counts = counts_by_length(train_pos_kept)
    held_counts = counts_by_length([r for r in data["train"] if r[2] == 1 and pure_held(r[0])])

    report: dict = {"partition": args.partition, "group_mode": args.group, "fold": args.fold, "folds": args.folds,
                    "held_out_groups": held_groups,
                    "held_out_characters": "".join(sorted(held)),
                    "held_out_code_points": [f"U+{ord(c):04X}" for c in sorted(held)],
                    "group_weights": {g: int(weights[g]) for g in sorted(weights, key=lambda g: -weights[g])},
                    "fold_of_group": fold_of, "splits": {}}
    out = {}
    for split in ("train", "validation"):
        kept = [r for r in data[split] if not (r[2] == 1 and touched(r[0]))]
        rows, shortfall, _ = substitute_negatives(kept, seen_table, seen_counts, rng, drop_unsubstituted=False)
        assert not any(touched(c) for c, _, _ in rows)
        out[split] = rows
        report["splits"][split] = {**describe(rows), "spoofs_removed": len(data[split]) - len(kept),
                                   "negative_substitutions_not_possible": int(shortfall)}
    test = data["test"]
    negatives = [r for r in test if r[2] == 0]
    held_pos = [r for r in test if r[2] == 1 and pure_held(r[0])]
    seen_pos = [r for r in test if r[2] == 1 and not touched(r[0])]
    mixed = sum(1 for r in test if r[2] == 1 and touched(r[0]) and not pure_held(r[0]))
    rows, shortfall, dropped = substitute_negatives(held_pos + negatives, held_table, held_counts, rng,
                                                    drop_unsubstituted=True)
    out["test"] = rows
    report["splits"]["test"] = {**describe(rows), "negatives_dropped_no_heldout_replacement_possible": int(dropped),
                                "negative_substitutions_not_possible": int(shortfall),
                                "mixed_spoofs_excluded": int(mixed)}
    rows, shortfall, _ = substitute_negatives(seen_pos + negatives, seen_table, seen_counts, rng,
                                              drop_unsubstituted=False)
    out["test_seen"] = rows
    report["splits"]["test_seen"] = {**describe(rows), "negative_substitutions_not_possible": int(shortfall)}

    for name, rows in out.items():
        common.write_rows(rows, dst / f"{name}.pkl")
    (dst / "heldout_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"{dst.name}: held-out groups {held_groups} ({len(held)} characters: {''.join(sorted(held))})")
    for name, s in report["splits"].items():
        print(f"  {name:10s} {s['rows']:8d} pairs, {s['positives']:7d} spoofs; non-ASCII + {s['non_ascii_positive']} "
              f"- {s['non_ascii_negative']}")
    print(f"wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
