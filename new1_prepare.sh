#!/bin/bash
# CPU preparation for the new submission, round 1. Run ONCE, on one machine, before any GPU list.
#   1. held-out substitution datasets (heldout.py): woodbridge_hosrc{0,1,2}_p0
#   2. their render caches (the two machines must not build the same cache at the same time)
#   3. ImageNet weights of ResNet-18 in the torch cache (needs internet; see below if the node has none)
#
# Usage (WORK and ITAU set, Python environment active):
#   bash make/new1_prepare.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${WORK:?set WORK}" "${ITAU:?set ITAU}"
WORKERS="${WORKERS:-12}"

for F in 0 1 2; do
  python "$HERE/heldout.py" --partition 0 --fold "$F"
done
python "$HERE/build_caches.py" --workers "$WORKERS" --data woodbridge_hosrc0_p0 woodbridge_hosrc1_p0 woodbridge_hosrc2_p0

if python -c "import torchvision; torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)"; then
  echo "ResNet-18 ImageNet weights are in the torch cache (${TORCH_HOME:-~/.cache/torch})"
else
  cat <<EOF
Could not download the ResNet-18 weights. Download resnet18-f37072fd.pth on a machine with internet
(https://download.pytorch.org/models/resnet18-f37072fd.pth), copy it to the server and set
  pretrained_path: /path/to/resnet18-f37072fd.pth
in $HERE/configs/woodbridge_resnet18.yaml before starting the GPU lists.
EOF
fi

if ! ls ~/.fonts/Arial.ttf /usr/share/fonts/truetype/msttcorefonts/Arial.ttf >/dev/null 2>&1; then
  echo "Note: Arial not found; woodbridge_original.py will use Liberation Sans or DejaVu Sans. To use the"
  echo "      original font, copy Arial.ttf to ~/.fonts/ before starting the GPU lists."
fi
echo "Preparation finished. Next: bash $HERE/new1_jobs.sh"
