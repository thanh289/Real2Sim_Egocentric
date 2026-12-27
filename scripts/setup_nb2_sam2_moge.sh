#!/usr/bin/env bash
# Setup script for Kaggle Notebook 2: SAM 2.1 + MoGe-2 on Kaggle's default PyTorch 2.x image
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

pip install -q --upgrade "git+https://github.com/facebookresearch/sam2.git"
pip install -q --upgrade "git+https://github.com/microsoft/MoGe.git"
pip install -q huggingface_hub opencv-python-headless scipy pyyaml tqdm shapely trimesh
pip install -q -e "${REPO_ROOT}"

echo "[NB2 Setup] SAM 2 + MoGe-2 + real2sim-ego installed."
