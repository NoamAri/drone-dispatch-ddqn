#!/usr/bin/env bash
# Reproduce this experiment's numbers from the saved models (no training).
# Prereq: run ../../setup.sh once. Then just:  bash run.sh
set -e
cd "$(dirname "$0")"
VENV="../../venv"
[ -d "$VENV" ] && source "$VENV/bin/activate"
PYTHONPATH=".:../shared" python ../shared/eval_saved.py
