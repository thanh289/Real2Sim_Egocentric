#!/usr/bin/env bash
# Setup script for Kaggle Notebook 4: 2.5D/CoACD Asset + SpaTrackerV2 + PyTorch Opt + Headless MuJoCo (EGL)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPATRACKER_DIR="${REPO_ROOT}/third_party/SpaTrackerV2"

# Install MuJoCo + CoACD + geometry + H.264 video writer without disturbing Kaggle's PyTorch/CUDA
pip install -q mujoco coacd trimesh shapely mapbox-earcut scipy pyyaml opencv-python-headless "imageio[ffmpeg]" tqdm huggingface_hub einops timm omegaconf hydra-core safetensors

mkdir -p "${REPO_ROOT}/third_party"
if [ ! -d "${SPATRACKER_DIR}" ]; then
  git clone https://github.com/henry123-boy/SpaTrackerV2.git "${SPATRACKER_DIR}" || true
fi

pip install -q --no-deps -e "${REPO_ROOT}"
echo "[NB4 Setup] MuJoCo + CoACD + SpaTrackerV2 + real2sim-ego ready (set MUJOCO_GL=egl for headless render)."
