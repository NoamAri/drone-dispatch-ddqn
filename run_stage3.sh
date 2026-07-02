#!/usr/bin/env bash
# Stage 3 — dynamic hubs, synthetic MOVING demand.
# Evaluates the 5 saved models of one experiment (or both) on the 4 held-out
# synthetic days, plus baselines. No training. ~10-15 min per experiment.
#
#   bash run_stage3.sh experiment1   # 20 km, 1 h charge (abundant)
#   bash run_stage3.sh experiment2   # 40 km, 4 h charge (scarcity)
#   bash run_stage3.sh all
set -e
cd "$(dirname "$0")"

declare -A DIRS=(
  [experiment1]="experiment1_20km_1h"
  [experiment2]="experiment2_40km_4h_scarcity"
)

pick="${1:-all}"
if [ "$pick" = "all" ]; then
  targets=(experiment1 experiment2)
elif [ -n "${DIRS[$pick]}" ]; then
  targets=("$pick")
else
  echo "Usage: bash run_stage3.sh [experiment1|experiment2|all]"
  exit 1
fi

for t in "${targets[@]}"; do
  bash "stage3_synthetic/${DIRS[$t]}/run.sh"
done
