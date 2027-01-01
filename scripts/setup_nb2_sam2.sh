#!/usr/bin/env bash
# Kaggle NB2 mask tracking on the default PyTorch image.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python -m pip install -q --upgrade "git+https://github.com/facebookresearch/sam2.git"
python -m pip install -q -e "${REPO_ROOT}"
echo "[NB2 Setup] SAM 2 and real2sim-ego installed."
