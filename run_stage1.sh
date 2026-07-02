#!/usr/bin/env bash
# Stage 1 — stationary hubs (fixed base).
# Evaluates the saved DDQN model and all baselines on the held-out test day
# (30 Jan 2024) and prints a head-to-head comparison. No training. ~2 min.
set -e
cd "$(dirname "$0")"
[ -d venv ] && source venv/bin/activate
cd stage1_fixed_base
python evaluate.py
