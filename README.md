# Repeated experiments for "Embedding Models for Fine-Grained Visual Homoglyph Detection"

This repository contains the scripts that produced every result of the repeated experiments in
*Embedding Models for Fine-Grained Visual Homoglyph Detection* (Liu, Boriel, Xin, Palacios, Wanderley,
Rinaldo and Gupta). It uses the paper's model and training code without modification, and adds data
preparation, job lists, evaluation and aggregation. The aggregated results reported in the paper are in
[`results/`](results/).

| Experiment | Stage | What it produces |
|---|---|---|
| Variability over seeds and data partitions | `main` | 4 models × 2 datasets × 3 partitions × 5 seeds; mean ± s.d. |
| Sliced models vs. whole-image CNN | `main` | Paired comparisons on the same partition and seed (DeLong per run; per partition; mixed model and interval over partitions) |
| Unseen fonts | `fonts` | Test ROC-AUC with the test split rendered in 4 fonts not used in training |
| Character-set shortcut | `shortcut_baseline.py`, `make_controlled.py`, `ctrl`, `ctrl_eval` | How far non-visual cues go; a shortcut-controlled version of the synthetic data; models tested on it and retrained on it |
| Independently collected data | `process` | Test ROC-AUC on Woodbridge's process-name test split |
| Slice-width sensitivity | `sweep` | Selected model of each dataset with slice widths 4–32 px, 3 seeds |
| What the Woodbridge gain comes from | `mechanism`, `mechanism_eval` | BiLSTM and Transformer (independent encoders of the same slices), one-block cross-attention (a pairwise model as small as the whole-image CNN) and a wide whole-image CNN (as large as two-block cross-attention); 3 partitions × 5 seeds |
| Length, width and edit-distance cues | `subsets.py`, `make_controlled.py --source woodbridge`, `woodbridge_ctrl_eval`, `woodbridge_ctrl`, `woodbridge_ctrl_orig_eval` | Models and string baselines on test subsets without length or width differences and per edit distance; Woodbridge models on a shortcut-controlled Woodbridge test split, and retrained on the controlled data |

## The paper's code

The model and training code is in github.com/setliu22/Itau, **not on its default branch**: it is on branch
`agent-update-domains-spoof-no-com-metrics` (commit `4f93925`), in `synth_dataset/architecture_search/`.
That branch also holds the screening results from which the frozen configurations in `configs/` were
taken (`model_results/architecture_search_exports/`).

The models are trained with the paper's final protocol (`run_selected_winner_training.py`): 25 epochs, no
early stopping, the checkpoint with the best validation ROC-AUC is kept and then scored once on the test
split. **Hyperparameters are not re-tuned**; each model uses its best screening configuration. Only the
seed, the partition and, in the sweep, the slice width change.

| Model | Woodbridge config | Synthetic config |
|---|---|---|
| Interaction CNN (selected for Woodbridge in screening) | 16-px slices, stride 8 | 16-px slices, stride 16 |
| Two-block cross-attention (selected for synthetic in screening) | 6-px slices, stride 3 | 6-px slices, stride 6 |
| Whole-image CNN (unsliced reference) | — | — |
| Conv1D (sliced, no pair interaction) | 6-px slices | 6-px slices |

The `mechanism` stage adds four Woodbridge models. BiLSTM, Transformer and one-block cross-attention use
their best screening configurations (`nocom` studies; the Transformer from `nocom_transformer_max2`). The
wide whole-image CNN is the paper's whole-image configuration with 240 instead of 64 hidden channels and
nothing else changed (not re-tuned).

| Model | Slices | Trainable parameters |
|---|---|---|
| BiLSTM (independent slice encoder, no pair interaction) | 16 px, stride 8 | 378,369 |
| Transformer (independent slice encoder, no pair interaction) | 16 px, stride 8 | 527,489 |
| One-block cross-attention | 6 px, stride 6 | 322,306 |
| Whole-image CNN, wide | — | 2,214,865 |
| *For comparison:* Interaction CNN / two-block cross-attention / whole-image CNN | | 301,793 / 2,190,849 / 309,313 |

## Resources

The paper's runs used NVIDIA H200 GPUs partitioned into MIG instances: 18 GB instances for all runs except
the slice-width sweep, which needs a larger one (below).

| | Runs | GPU-hours measured |
|---|---|---|
| `main` | 120 | 255 |
| `ctrl` | 36 | 41 |
| `sweep` | 36 | 150 |
| `fonts`, `process`, `ctrl_eval` (evaluation only) | 260 | a few minutes each |

Training time per run on an 18 GB instance, mean over runs: Woodbridge 3.7 h (Interaction CNN), 3.9 h
(two-block cross-attention), 1.9 h (whole-image CNN), 0.8 h (Conv1D); synthetic 1.5–2.0 h. Each concurrent
job also needs about 16 GB of RAM and 5 CPU cores (4 data-loading workers). Rendered images and data take
30–40 GB of disk.

The Interaction CNN compares every slice of one name with every slice of the other, so halving the slice
width and stride quadruples its interaction map. With 4-px slices (stride 2) one Woodbridge run needs about
67 GB of GPU memory and about 12 hours; with 8-px slices it takes about 9 hours. Set this before running the
sweep, to reduce memory fragmentation:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## 0. Get the code and the data

```bash
git clone https://github.com/setliu22/Itau.git
git -C Itau switch -c paper 4f93925   # the paper's code (branch agent-update-domains-spoof-no-com-metrics)
git clone https://github.com/setliu22/fine-grained-homoglyph-detection.git   # contains Woodbridge's data
git clone https://github.com/rafael-palacios/homoglyph-embedding-reruns.git make
```

Set two variables (absolute paths):

```bash
export ITAU=$PWD/Itau
export WORK=$HOME/make_results   # data, rendered images, runs and results go here
```

`fine-grained-homoglyph-detection/data/raw/` holds Woodbridge's `domains_spoof.pkl` and
`process_spoof.pkl`; the same files are in github.com/endgameinc/homoglyph.

## 1. Python environment

```bash
python3.10 -m venv ~/venvs/make && source ~/venvs/make/bin/activate
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r make/requirements.txt
```

`requirements.txt` pins the versions used for the paper's runs: Python 3.10.12, PyTorch 2.14.0 with
CUDA 12.6 and cuDNN 9.10.2, NVIDIA driver 580.178.04. The first `pip install` gets the CUDA 12.6 build of
PyTorch; choose the build that matches your driver at pytorch.org. Other versions should work, but
cuDNN and PyTorch versions change the last digits of the results (step 6).

## 2. Woodbridge partitions

```bash
python make/make_partitions.py --partitions 0 1 2 \
    --domains-pkl fine-grained-homoglyph-detection/data/raw/domains_spoof.pkl \
    --process-pkl fine-grained-homoglyph-detection/data/raw/process_spoof.pkl \
    --val10k $ITAU/synth_dataset/base_datasets/validate_pairs_ref_10k.parquet
```

- **p0** is the original split of Woodbridge et al.
- **p1, p2** re-assign the reference names to train/validation/test at random, with the same number of
  names per split. In Woodbridge's data each reference has 9 spoofs and 5 negatives, and the negatives
  are the 5 reference names of the same split nearest in Levenshtein distance (ties at random; this rule
  holds for every reference checked). The script keeps each reference with its spoofs and rebuilds the
  negatives within each new split by the same rule. Simply re-splitting the original pairs would leak:
  test negatives would contain training references.
- `$WORK/data/partitions.json` reports the checks: no reference name shared between splits, 98% of test
  pairs contain no string seen in training (as in p0), and the same mean edit distance of the negatives in
  each split.

The script also writes the base files that the synthetic generator needs and the process-name test split.

## 3. Synthetic partitions

All three synthetic partitions are generated with the paper's generator, unchanged, on each partition's
base files, with generation seed 42 + k. About 1.5 hours of CPU each, one core.

The generator is run through `run_generator.py`, which changes only how it stores its table of spoof
variants: the unwrapped generator keeps edit descriptions for every variant of every name, some 72 GB for
p0. The wrapper keeps each variant once and rebuilds its edit descriptions when needed, with the
generator's own functions; peak memory is 5.5 GB for p0, and its output files are byte-for-byte identical
to an unwrapped run's (checked on p0).

```bash
mkdir -p $WORK/logs
for P in 0 1 2; do
  python make/prepare_synthetic.py --partition $P --generate > $WORK/logs/synth_p$P.log 2>&1 || { echo "p$P failed"; break; }
done
tail -2 $WORK/logs/synth_p*.log      # each log ends with "wrote ...data/synthetic_p<k>"
```

`synth_dataset/generated_datasets/mix65/generation_metrics.json` in the paper's repository records the
original generation run, and the regenerated p0 reproduces every count in it: split sizes and class counts
(976,122 / 9,999 / 256,886 pairs), real-name pools (69,723 / 3,488 / 18,349), 799,076 distinct positive
candidates and 45 negative length buckets.

Negative candidates are drawn from the reference names of the Woodbridge benchmark (91,560 names for p0),
which the generator uses by itself when no other list is given. The original run had used a filtered
subset of 87,211 of these names that was not published, so the regenerated p0 is a new draw of the same
design rather than a copy of the original file; the regenerated data can be rebuilt entirely from public
sources. (`--negative-names swap-lookup` uses the 87,337 names of the archived adjacent-swap lookup
instead; it has no names of 1 to 3 characters and gives 42 negative length buckets instead of 45.)

## 4. Shortcut control and non-visual baselines (CPU)

```bash
for P in 0 1 2; do python make/make_controlled.py --partition $P; done
python make/shortcut_baseline.py --data woodbridge_p0 synthetic_p0 synthetic_ctrl_p0
```

In the synthetic data, positive candidates carry the non-ASCII substitutions and negative candidates are
unmodified legitimate names, so the class can be read off the candidate's character set.
`make_controlled.py` writes `synthetic_ctrl_p<k>`, in which every negative candidate (a legitimate name
paired with a different reference) receives homoglyph substitutions copied from the positives, with the
same number of non-ASCII characters per candidate at each name length, the same rate of substitution per
source character and the same choice of replacements. The candidate still imitates a different name, so
the label stays 0, but its character set no longer reveals the class.
`data/synthetic_ctrl_p<k>/control_report.json` shows the non-ASCII distributions of both classes before
and after.

`shortcut_baseline.py` trains gradient-boosting classifiers that never see an image, on five feature
sets. Test ROC-AUC on p0:

| Features | Woodbridge | Synthetic | Synthetic, controlled |
|---|---|---|---|
| Candidate's non-ASCII count | 0.822 | 0.999 | 0.503 |
| Candidate's character composition | 0.873 | 0.999 | 0.597 |
| Composition of both strings | 0.888 | 0.999 | 0.682 |
| The two lengths | 0.876 | 0.915 | 0.915 |
| All of the above + edit distances | 0.990 | 1.000 | 0.999 |

The full table is in `results/shortcut_baseline.csv`.

### Woodbridge shortcut control and test subsets

```bash
for P in 0 1 2; do python make/make_controlled.py --partition $P --source woodbridge; done
wget -P $WORK/data https://www.unicode.org/Public/security/latest/confusables.txt
python make/subsets.py --confusables $WORK/data/confusables.txt   # after the GPU stages (step 7)
```

`--source woodbridge` applies the same control to the Woodbridge benchmark, whose negatives are also
unmodified legitimate names. The Woodbridge models are scored on its test split (`woodbridge_ctrl_eval` in
step 7) and retrained on it (`woodbridge_ctrl`, then scored on the original test split with
`woodbridge_ctrl_orig_eval`); build its render cache first (step 5, `--data woodbridge_ctrl_p0 ...`).

`subsets.py` re-scores every finished evaluation from its saved scores, on subsets of the test pairs: pairs
whose two names have the same number of characters, pairs whose rendered text widths differ by at most
2 pixels (so the image width, the number of slices and the padding carry no class information), both, and
pairs at Levenshtein distance 1, 2 and 3 or more. The same subsets are scored with string baselines: gradient
boosting on the two lengths, on the two rendered widths, or on composition and edit-distance features, and
the training-free distance between Unicode confusable skeletons (UTS #39). It writes
`subsets_runs.csv`, `subsets_summary.csv` and `subsets_baselines.csv`.

## 5. Render caches (CPU, recommended)

```bash
python make/build_caches.py --workers 32 --data woodbridge_p0 woodbridge_p1 woodbridge_p2 \
    synthetic_p0 synthetic_p1 synthetic_p2 synthetic_ctrl_p0 synthetic_ctrl_p1 synthetic_ctrl_p2
```

As in the paper, every name is rendered once (DejaVu Sans, 32 px, white on black) into
`$WORK/render_cache/`, and the cache is checked against fresh renders. Training builds a missing cache
itself, but then the GPU waits.

## 6. Check that the pipeline reproduces the paper

```bash
mkdir -p $WORK/jobs
python make/make_jobs.py main --partitions 0 --seeds 7 > $WORK/jobs/check.txt
bash make/run_gpu.sh $WORK/jobs/check.txt
grep "test ROC-AUC" $WORK/logs/check/*.log
```

The Woodbridge Interaction CNN with the original seed (7) on p0 reached a test ROC-AUC of 0.99432 (best
epoch 11), against 0.9942 (best epoch 10) in the original run; cuDNN is deterministic, but a different GPU
or library version changes the last digits. The synthetic p0 is regenerated (step 3), so two-block
cross-attention comes close to the original 0.99999 (0.999989) without matching it exactly.

## 7. Run the stages (GPU)

```bash
python make/make_jobs.py main     --partitions 0 1 2 --seeds 7 1 2 3 4 > $WORK/jobs/main.txt
python make/make_jobs.py sweep    --seeds 7 1 2                        > $WORK/jobs/sweep.txt
python make/make_jobs.py ctrl     --partitions 0 1 2 --seeds 7 1 2     > $WORK/jobs/ctrl.txt
bash make/run_gpu.sh $WORK/jobs/main.txt      # then sweep.txt and ctrl.txt
```

After `main` has finished:

```bash
python make/make_jobs.py fonts     --seeds 7 1 2 3 4                    > $WORK/jobs/fonts.txt
python make/make_jobs.py process   --seeds 7 1 2 3 4                    > $WORK/jobs/process.txt
python make/make_jobs.py ctrl_eval --partitions 0 1 2 --seeds 7 1 2 3 4 > $WORK/jobs/ctrl_eval.txt
bash make/run_gpu.sh $WORK/jobs/fonts.txt     # then process.txt and ctrl_eval.txt
```

- `run_gpu.sh` uses the devices in `CUDA_VISIBLE_DEVICES` (GPU indices or MIG UUIDs), otherwise all GPUs.
  `GPUS="0 1 2 3"` restricts them; `JOBS_PER_GPU=2` runs two jobs per GPU if memory, CPU and RAM allow.
- Run each job list in **one** session only: two sessions running the same list duplicate its jobs.
- The three 4-px Interaction CNN runs of the sweep need about 70 GB of GPU memory (the paper used a 71 GB
  MIG instance with `expandable_segments`, one job at a time). Putting them in their own job list, run on
  that GPU, and the rest of the sweep in another avoids out-of-memory errors.
- Every job skips finished work, so a job list can simply be started again. Resuming an interrupted
  training from its checkpoint fails with some PyTorch versions (`RNG state must be a torch.ByteTensor`);
  delete the run folder of an interrupted training so that it starts again from scratch.
- On a SLURM cluster, submit each line of a job list as its own job instead.
- The Woodbridge controls are separate stages, run after `main`:

  ```bash
  python make/make_jobs.py mechanism --partitions 0 1 2 --seeds 7 1 2 3 4 > $WORK/jobs/mechanism.txt
  bash make/run_gpu.sh $WORK/jobs/mechanism.txt
  python make/make_jobs.py mechanism_eval --seeds 7 1 2 3 4 > $WORK/jobs/mechanism_eval.txt
  python make/make_jobs.py woodbridge_ctrl_eval --partitions 0 1 2 --seeds 7 1 2 3 4 > $WORK/jobs/woodbridge_ctrl_eval.txt
  bash make/run_gpu.sh $WORK/jobs/mechanism_eval.txt   # then woodbridge_ctrl_eval.txt
  python make/make_jobs.py woodbridge_ctrl --partitions 0 1 2 --seeds 7 1 2 > $WORK/jobs/woodbridge_ctrl.txt
  python make/make_jobs.py woodbridge_ctrl_orig_eval --partitions 0 1 2 --seeds 7 1 2 > $WORK/jobs/woodbridge_ctrl_orig_eval.txt
  bash make/run_gpu.sh $WORK/jobs/woodbridge_ctrl.txt  # then woodbridge_ctrl_orig_eval.txt
  ```

  The wide whole-image CNN is the slowest model (about 8 times the time per epoch of the others).
- The `fonts` stage uses DejaVu Serif, DejaVu Sans Mono and STIX General (shipped with matplotlib) and
  GNU Unifont (in the paper's repository). Other font files can be given with `--fonts a.ttf b.ttf ...`.
  Characters missing from a font are drawn as boxes, so the results are also given for the pairs that a
  font fully covers.
- Round-4 stages (seeds 7 1 2 by default), written by `round4_jobs.sh` as one job list per machine so that
  two machines sharing `$WORK` never share a list (`run_gpu.sh` keeps its counter in the list's log folder):

  ```bash
  bash make/round4_jobs.sh            # $WORK/jobs/r4_small.txt, r4_large.txt and r4_after.txt
  python make/make_jobs.py r4_ctrl_orig_fonts > $WORK/jobs/r4_orig_fonts.txt
  python make/process_baselines.py --train woodbridge_p0 woodbridge_ctrl_p0   # CPU
  ```

  | Stage | What it adds |
  |---|---|
  | `r4_ctrl_mechanism` | BiLSTM, Transformer, one-block cross-attention and wide whole-image CNN trained on the controlled Woodbridge data |
  | `r4_ctrl_mechanism_orig_eval` | Those models on the original test split |
  | `r4_width8` | Woodbridge sliced models at a common slice width of 8 px, stride 4 (p0) |
  | `r4_ctrl_generalization` | Controlled-data models (p0) on their controlled test split in unseen fonts, and on process names |
  | `r4_ctrl_orig_fonts` | Controlled-data Woodbridge models (p0) on the original test split in unseen fonts |

  The wide whole-image CNN on controlled data and the two-block cross-attention model at 8 px were trained
  on a larger MIG slice (3g.71gb); `aggregate.py` leaves their training times out (`large_slice`), as it does for the width sweep and the round-3 retraining on the controlled Woodbridge data, which also ran on a 71 GB slice.
- After a machine reset, `cleanup_interrupted.py <job list>` lists (and with `--delete` removes) the
  folders of the runs and evaluations of that list that were interrupted; only folders named in the list are
  touched, so runs of another machine on the same disk are safe.

Failed jobs of a job list:

```bash
grep -L -E 'test ROC-AUC|ROC-AUC [0-9]|already (finished|evaluated)' $WORK/logs/<job list>/job*.log
```

## 7b. New submission, round 1

The reviewers of the new submission asked for a test on substitutions never seen in training, stronger
baselines, validation-chosen operating points and inference cost. Scripts (all write the usual run layout):

| Script | What it adds |
|---|---|
| `heldout.py` | Held-out substitution datasets `woodbridge_hosrc<f>_p0`: the non-ASCII replacements of some source letters never occur in training or validation; `test.pkl` = held-out test, `test_seen.pkl` = seen test, both shortcut-controlled |
| `extra_models.py` | CRNN (2D CNN read column by column by a BiLSTM), ImageNet-pretrained ResNet-18 (Siamese, fine-tuned), and GlyphNet as in the paper's repository (candidate image only), trained with the paper's loop (configs `woodbridge_{crnn,resnet18,glyphnet}.yaml`) |
| `woodbridge_original.py` | The Siamese network of Woodbridge et al. (2018) as published (150 x 12 images, contrastive loss, RMSprop, batch 8), in PyTorch |
| `latency.py` | Time to screen one candidate against 10^4-10^6 protected names, with stored reference representations |
| `occlusion.py` | Occlusion of the candidate image: does the most important window cover a substituted character? |
| `new1_cpu.py` | Identical pairs, label check of the controlled negatives, validation-chosen thresholds (also for the fusion), joint non-visual baseline, glyph-similarity baseline, process-name coverage, error analysis, held-out summary, Holm and Nadeau-Bengio corrected tests |
| `new1_prepare.sh`, `new1_jobs.sh` | CPU preparation; job lists `n1_small.txt` (SmallGPU), `n1_large.txt` (LargeGPU) and `n1_after.txt` |

```bash
bash make/new1_prepare.sh            # held-out datasets, render caches, ResNet-18 weights (CPU, once)
bash make/new1_jobs.sh               # $WORK/jobs/n1_{small,large,after}.txt
bash make/run_gpu.sh $WORK/jobs/n1_small.txt                  # SmallGPU
JOBS_PER_GPU=2 bash make/run_gpu.sh $WORK/jobs/n1_large.txt   # LargeGPU
bash make/run_gpu.sh $WORK/jobs/n1_after.txt                  # evaluations, latency, occlusion
python make/new1_cpu.py --confusables $WORK/data/confusables.txt
python make/aggregate.py
```

## 8. Results

```bash
python make/aggregate.py
```

Writes to `$WORK/results/`. The files in [`results/`](results/) are the output of this step for the
paper.

| File | Contents |
|---|---|
| `main_summary.csv`, `main_table.tex` | Test metrics, mean ± s.d. over 15 runs per model and dataset |
| `by_partition.csv` | The same per partition, to separate data and seed variability |
| `paired_tests.csv`, `paired_by_partition.csv`, `delong_per_run.csv` | Paired comparisons between models on the same partition and seed; per partition; with the partition as the unit of replication (mixed model, interval over partition means) |
| `subsets_summary.csv`, `subsets_runs.csv`, `subsets_baselines.csv` | Models and string baselines on length-, width- and edit-distance subsets (`subsets.py`) |
| `fonts.csv` | Unseen fonts |
| `shortcut_baseline.csv`, `controlled.csv` | Non-visual baselines; models on the shortcut-controlled data (synthetic and Woodbridge) |
| `process.csv` | Process-name test split, also on its ASCII-only candidates (no non-ASCII shortcut) |
| `process_baselines.csv`, `process_composition.csv` | Non-visual baselines on process names, trained on the original or the controlled Woodbridge data; share of non-ASCII candidates per class (`process_baselines.py`) |
| `width8.csv` | Woodbridge sliced models at a common slice width of 8 px against their selected widths |
| `fonts_same_pairs.csv` | Original-data and controlled-data Woodbridge models on the same original test pairs, by font |
| `string_baselines.csv`, `string_vs_visual.csv` | String-edit and skeleton baselines trained on the full training split of every partition; each visual model against the string-edit baseline, per partition and with a 95% interval over partitions (`round4_cpu.py`) |
| `fusion.csv`, `fusion_runs.csv` | Visual, string-edit and cross-fitted combined scores on the same test pairs (`round4_cpu.py`; superseded by `fusion_val*.csv`, whose combiner is fitted on the validation split) |
| `fusion_val.csv`, `fusion_val_runs.csv` | Visual, string-edit and combined scores on the test pairs, with the combiner fitted on the validation split (`round5_cpu.py`; needs the `r5_validation` evaluations) |
| `split_counts.csv` | Pairs, classes, reference names and candidates of every split, dataset and partition (`round5_cpu.py`) |
| `overlap.csv` | Overlap of names between the training and test splits of every benchmark and partition (`round4_cpu.py`) |
| `round4_cpu.log` | Text output of `round4_cpu.py` |
| `round5_cpu.log` | Text output of `round5_cpu.py` |
| `slice_sweep.csv`, `slice_sweep.pdf` | Slice-width sensitivity |
| `det_curves.pdf` | DET curves (p0, seed 1) |
| `report.txt`, `runs.csv` | Everything above as text; one row per run and evaluation |

## Files

| File | Purpose |
|---|---|
| `configs/*.yaml` | Frozen configurations of the 4 models on each dataset and of the 4 Woodbridge controls, from the paper's screening |
| `common.py` | Imports the paper's code, replaces its hard-coded paths, relaxes the slice-width check for the sweep, evaluation |
| `make_partitions.py` | Woodbridge partitions, base files for the generator, process-name test split |
| `prepare_synthetic.py` | Synthetic partitions: runs the paper's generator |
| `run_generator.py` | Runs the paper's generator with a compact variant table (5.5 GB instead of ~72 GB) |
| `make_controlled.py` | Shortcut-controlled synthetic and Woodbridge partitions |
| `shortcut_baseline.py` | Non-visual baselines |
| `subsets.py` | Models and string baselines on length-, width- and edit-distance subsets of the test pairs |
| `process_baselines.py` | Does the process-name set carry the character-set shortcut? Composition and baselines |
| `round4_cpu.py` | String baselines trained on the full training split of every partition, compared with the visual models; cross-fitted fusion of visual and string scores; overlap of names between splits |
| `round5_cpu.py` | Fusion of visual and string scores fitted on the validation split and applied to the test split; sizes of every split |
| `build_caches.py` | Render caches |
| `run_one.py` | Trains one model with one seed on one partition and scores it on the test split |
| `evaluate.py` | Scores a trained model on other pairs or in another font |
| `make_jobs.py`, `run_gpu.sh` | Job lists and a queue that keeps every GPU busy |
| `round4_jobs.sh`, `cleanup_interrupted.py` | Round-4 job lists for two machines; cleanup after a machine reset |
| `aggregate.py` | Tables, statistical tests and figures |
| `heldout.py`, `extra_models.py`, `woodbridge_original.py`, `latency.py`, `occlusion.py`, `new1_cpu.py`, `new1_prepare.sh`, `new1_jobs.sh` | New submission, round 1 (section 7b) |

## Notes

- The paper's code validates on the full Woodbridge validation split of 51,380 pairs
  (`architecture_search/constants.py`); 9,999 is the size of the synthetic validation split. This package
  keeps 51,380, as the original runs did.
- Woodbridge et al., *Detecting homoglyph attacks with a Siamese neural network*, IEEE Security and Privacy
  Workshops 2018. Their data: github.com/endgameinc/homoglyph.

## License

The scripts and results in this repository are released under the MIT License (see `LICENSE`). The
paper's model and training code (github.com/setliu22/Itau) and Woodbridge's data
(github.com/endgameinc/homoglyph, AGPL-3.0) are not part of this repository and keep their own terms.

## License and archived release

The scripts are under the MIT License (`LICENSE`, also `LICENSES/MIT.txt`), except `woodbridge_original.py`,
which is derived from the AGPL-3.0 code of Woodbridge et al. and is distributed under the GNU Affero
General Public License v3.0 (`LICENSES/AGPL-3.0.txt`). Datasets built from the Woodbridge data are
AGPL-3.0 as well; see `NOTICE.md`.

Code, datasets and results of the paper are archived on Zenodo (DOI in the paper's Data Availability
Statement). `export_zenodo.py` builds that package from `$WORK`:

```
python make/export_zenodo.py --work $WORK --version 1.0 --scores --include-itau --itau $ITAU
```
