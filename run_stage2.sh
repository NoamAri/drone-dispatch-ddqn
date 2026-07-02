#!/usr/bin/env bash
# Stage 2 — dynamic hubs, real Manhattan demand.
# Evaluates the 5 saved models of one regime (or all three) on the 4 held-out
# days, plus the greedy and random baselines. No training. ~10-15 min per regime.
#
#   bash run_stage2.sh regime1     # floor=4, 20 km, 1 h charge (abundant)
#   bash run_stage2.sh regime2     # no floor, 20 km, 1 h charge (abundant)
#   bash run_stage2.sh regime3     # no floor, 40 km, 4 h charge (scarcity)
#   bash run_stage2.sh all
set -e
cd "$(dirname "$0")"

declare -A DIRS=(
  [regime1]="regime1_floor4_20km_1h"
  [regime2]="regime2_nofloor_20km_1h"
  [regime3]="regime3_nofloor_40km_4h"
)

pick="${1:-all}"
if [ "$pick" = "all" ]; then
  targets=(regime1 regime2 regime3)
elif [ -n "${DIRS[$pick]}" ]; then
  targets=("$pick")
else
  echo "Usage: bash run_stage2.sh [regime1|regime2|regime3|all]"
  exit 1
fi

for t in "${targets[@]}"; do
  bash "stage2_dynamic_hubs/${DIRS[$t]}/run.sh"
done
