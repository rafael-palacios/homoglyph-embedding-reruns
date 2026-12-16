#!/bin/bash
# Job lists for the new submission, round 1: one list per machine, so the two machines never share one.
#
#   $WORK/jobs/n1_small.txt  SmallGPU (4 x 1g.18gb): held-out substitutions, new baselines, short 8-px runs
#   $WORK/jobs/n1_large.txt  LargeGPU (1 x 3g.71gb, run with JOBS_PER_GPU=2): ResNet-18 and the long 8-px
#                            runs (Interaction CNN, two-block cross-attention) on p1 and p2
#   $WORK/jobs/n1_after.txt  either machine, once the runs it needs have finished (evaluation only):
#                            held-out models on the seen split, controlled-data models on the held-out
#                            splits, the baselines on the other test split, fonts, process names and
#                            validation; then inference cost and occlusion
#
# Each list is in priority order: the held-out-substitution experiment first, because the main reviewer's
# recommendation depends on it.
#
# Usage (on the server, with WORK and ITAU set and the Python environment active), after new1_prepare.sh:
#   bash make/new1_jobs.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${WORK:?set WORK}" "${ITAU:?set ITAU}"
J="$WORK/jobs"
mkdir -p "$J"
MJ="python $HERE/make_jobs.py"
HO_SEEDS="7 1"          # per fold; 3 folds x 2 seeds = 6 runs per model
FOLDS="0 1 2"

{
  echo "# SmallGPU, new submission round 1. Run with: bash make/run_gpu.sh \$WORK/jobs/n1_small.txt"
  echo "# 1) held-out substitutions: 8 models x 3 folds x 2 seeds (48 runs; ResNet-18 is on LargeGPU)"
  $MJ n1_heldout --folds $FOLDS --seeds $HO_SEEDS --models interaction_cnn cross_attention_2block \
      cross_attention_1block bilstm whole_image_cnn crnn glyphnet woodbridge_original
  echo "# 2) new baselines on original and controlled Woodbridge, p0-p2 x 3 seeds (54 runs)"
  $MJ n1_baselines --models crnn glyphnet woodbridge_original
  echo "# 3) common slice width 8/4 on p1 and p2: BiLSTM, Transformer, one-block cross-attention (18 runs)"
  $MJ n1_width8 --models bilstm transformer cross_attention_1block
  echo "# 4) ResNet-18 on controlled Woodbridge, p0-p2 x 3 seeds (9 runs; slow on a 1g slice)"
  $MJ n1_baselines --models resnet18 --datasets woodbridge_ctrl
} > "$J/n1_small.txt"

{
  echo "# LargeGPU, new submission round 1. Run with: JOBS_PER_GPU=2 bash make/run_gpu.sh \$WORK/jobs/n1_large.txt"
  echo "# 1) held-out substitutions: ResNet-18, 3 folds x 2 seeds (6 runs)"
  $MJ n1_heldout --folds $FOLDS --seeds $HO_SEEDS --models resnet18
  echo "# 2) common slice width 8/4 on p1 and p2: Interaction CNN (~9 h each) and two-block cross-attention (12 runs)"
  $MJ n1_width8 --models interaction_cnn cross_attention_2block
  echo "# 3) ResNet-18 on original Woodbridge, p0-p2 x 3 seeds (9 runs)"
  $MJ n1_baselines --models resnet18 --datasets woodbridge
} > "$J/n1_large.txt"

{
  echo "# After the runs above, new submission round 1 (evaluation only). Run on either machine with run_gpu.sh."
  echo "# Jobs whose run has not finished yet fail with 'no trained model'; start the list again later."
  echo "# 1) held-out models on the seen test split; controlled-data models (seen every substitution) on the held-out splits"
  $MJ n1_heldout_eval --folds $FOLDS --seeds $HO_SEEDS
  echo "# 2) new baselines: other test split, validation, process names, unseen fonts"
  $MJ n1_baselines_eval
  echo "# 3) inference cost (one candidate against 10^4-10^6 protected names) and occlusion analysis"
  echo "python $HERE/latency.py --auto"
  echo "python $HERE/occlusion.py --auto --pairs-from woodbridge_p0"
  echo "python $HERE/occlusion.py --auto --pairs-from woodbridge_ctrl_p0"
} > "$J/n1_after.txt"

for f in n1_small n1_large n1_after; do
  echo "$J/$f.txt: $(grep -cv '^#' "$J/$f.txt") jobs"
done
