#!/usr/bin/env bash
# One-time setup: create a Python virtual environment and install dependencies.
# Requires Python 3.10+.
#
#   bash setup.sh
#
# After this, run any stage with the run_stage*.sh scripts (see README.md).
set -e
cd "$(dirname "$0")"

echo "Creating virtual environment in ./venv ..."
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "Setup complete. Try:"
echo "  bash run_stage1.sh"
echo "  bash run_stage2.sh regime3"
echo "  bash run_stage3.sh experiment2"
