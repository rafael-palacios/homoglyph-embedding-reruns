# Code and data for: Embedding Models for Fine-Grained Visual Homoglyph Detection

Seton Liu, Hailey Boriel, Valerie Xin, Rafael Palacios, Miguel Domingos de Santana Wanderley,
Guilherme Rinaldo and Amar Gupta. Submitted to *Machine Learning and Knowledge Extraction* (MAKE).

This record contains everything needed to rebuild the datasets, rerun the experiments and check the
tables of the paper.

## Files

| File | Contents |
|---|---|
| `homoglyph-embedding-reruns-v1.0.zip` | Scripts that build the partitions and the shortcut-controlled, held-out and synthetic datasets, train and evaluate every model, and compute the statistics, tables and figures, with the frozen model configurations (`configs/`). Snapshot of <https://github.com/rafael-palacios/homoglyph-embedding-reruns>. |
| `datasets-v1.0.zip` | Every dataset used in the paper, as UTF-8 CSV files (see below). |
| `results-v1.0.zip` | Aggregated results: per-run metrics (`runs.csv`), summaries, paired comparisons with corrected tests, baselines, held-out, font, process-name, threshold, latency and occlusion results. |
| `scores-v1.0.zip` (if present) | Test scores and labels of every run, for recomputing any metric. |
| `itau-model-code-4f93925.zip` | The paper's model and training code (github.com/setliu22/Itau, commit `4f93925`), included with the permission of its authors. |
| `NOTICE.md`, `LICENSES/` | Licenses and attribution. |
| `SHA256SUMS.txt` | Checksums. |

## Datasets

Each CSV file has the columns `fraudulent_name` (the candidate), `real_name` (the reference) and `label`
(1 = the candidate is a visual spoof of the reference, 0 = not). `data/MANIFEST.csv` lists the size of
every file, and the JSON files next to the data are the reports written when each dataset was generated.

| Folder | Description |
|---|---|
| `woodbridge_p0` | Domain-name benchmark of Woodbridge et al. (2018), original split: 976,122 / 51,380 / 256,886 pairs. |
| `woodbridge_p1`, `woodbridge_p2` | The same pairs with the reference names reassigned to the splits at random; negatives rebuilt within each split with the original rule. |
| `woodbridge_ctrl_p*` | Shortcut-controlled versions: every negative candidate carries homoglyph substitutions drawn from the training spoofs, so the candidate's character set no longer reveals the class. Spoofs are unchanged. |
| `woodbridge_hosrc0_p0` – `woodbridge_hosrc2_p0` | Held-out substitution folds: the replacements of the source letters `a c d k q z`, `b e g l x` and `f m o t v` never occur in `train` or `validation`. `test` uses only held-out replacements; `test_seen` uses only the others. |
| `synthetic_p*`, `synthetic_ctrl_p*` | Synthetic substitution benchmark and its shortcut-controlled versions (described in the paper; solvable by string rules). |
| `process` | Process-name test split of Woodbridge et al. (307,521 pairs), used only for testing. |

Names are stored without the `.com` suffix, as in the paper.

## Reproducing

See `README.md` inside the code archive. In short: create the Python environment from
`requirements.txt`, build the datasets with `make_partitions.py`, `make_controlled.py`, `heldout.py` and
`prepare_synthetic.py` (or use the CSV files here), run the jobs listed by `make_jobs.py`, then
`aggregate.py` and `new1_cpu.py` to produce the tables.

## Licenses

The scripts and result tables are under the MIT License. The datasets and `woodbridge_original.py` are
derived from <https://github.com/endgameinc/homoglyph> and are distributed under the GNU Affero General
Public License v3.0. See `NOTICE.md`. When you use the datasets, please cite both the paper and
Woodbridge et al., *Detecting Homoglyph Attacks with a Siamese Neural Network*, IEEE SPW 2018,
<https://doi.org/10.1109/SPW.2018.00012>.
