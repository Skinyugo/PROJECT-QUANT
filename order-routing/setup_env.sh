#!/usr/bin/env bash
# One-time setup for macOS and Linux: creates .venv and installs the packages.
# Needs internet this once; everything afterwards runs offline.
set -e
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python)
"$PY" -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
if [ "$(uname)" = "Linux" ]; then
  # CPU-only PyTorch: a far smaller download than the default GPU build.
  pip install torch --index-url https://download.pytorch.org/whl/cpu || pip install torch
fi
pip install -r requirements.txt
python -m pytest -q
echo
echo "Done. In VS Code: Ctrl+Shift+P > 'Python: Select Interpreter' > choose .venv"
