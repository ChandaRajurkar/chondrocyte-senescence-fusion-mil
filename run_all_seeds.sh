#!/usr/bin/env bash
# Full pipeline: segmentation (if needed), data checks, the repeated grouped
# cross-validation of all eight models (one full 5-fold CV per seed), the
# cross-seed summary, and the secondary statistics.
#
# Run from this folder:   bash run_all_seeds.sh
# Only some seeds:        bash run_all_seeds.sh 42 43    (default: config.CV_SEEDS = 42 43 44 45 46)
#
# Results: senescence_classifier/Outputs/seed_<N>/{classical,deep,proposed}/
# Logs:    senescence_classifier/Outputs/seed_<N>/logs/
# Summary: senescence_classifier/Outputs/summary/
# Resumable: a model whose results already exist for a seed is skipped.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
O=senescence_classifier/Outputs

echo "== Environment"
python - <<'PY'
import torch, sys
print("python", sys.version.split()[0], "| torch", torch.__version__,
      "| CUDA:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "not available (CPU)")
PY

if [ ! -f "$O/morphology/combined_morphology_cellpose.csv" ]; then
  echo "== Cell segmentation (Cellpose cyto2)"
  python -m senescence_classifier.segment_cells
fi

echo "== Data-integrity check (duplicate copies, CV groups)"
python -m senescence_classifier.common.exclusions

if [ $# -gt 0 ]; then SEEDS="$*"; else
  SEEDS=$(python -c "from senescence_classifier.common import config as c; print(*c.CV_SEEDS)")
fi
echo "== Seeds: $SEEDS"

run () {   # run <seed> <log name> <python module> <result path>
  local seed=$1 name=$2 mod=$3 res=$4
  local L="$O/seed_$seed/logs"; mkdir -p "$L"
  if [ -f "$O/seed_$seed/$res/metrics.json" ] || [ -f "$O/seed_$seed/$res" ]; then
    echo "   seed $seed: $name already done, skipped"; return
  fi
  echo "== $(date '+%d %b %H:%M') seed $seed: $name"
  if ! SENES_SEED=$seed python -m "senescence_classifier.$mod" > "$L/$name.log" 2>&1; then
    echo "   FAILED: seed $seed $name (last lines of $L/$name.log)"; tail -20 "$L/$name.log"; exit 1
  fi
}

for s in $SEEDS; do
  run "$s" classical          classical.train_classical       classical/classical_summary.json
  run "$s" attention_mil      proposed.train_mil              proposed/AttentionMIL
  run "$s" train_dinov2_probe deep.train_dinov2_probe         deep/DINOv2_Probe
  run "$s" train_fusion       proposed.train_fusion           proposed/MorphoFusionNet
  run "$s" train_efficientnet deep.train_efficientnet         deep/EfficientNetB0
  run "$s" train_resnet18     deep.train_resnet18             deep/ResNet18
done

echo "== Summary across seeds (Table I, bootstrap intervals, comparisons)"
python -m senescence_classifier.aggregate_seeds
echo "== Secondary statistics (Supplementary Tables S4-S7)"
python -m senescence_classifier.burden_and_supplementary_stats
echo "== Done. Results in $O/"
