#!/usr/bin/env bash
# Setup script for Kaggle Notebook 4: 2.5D/CoACD Asset + optional SpaTrackerV2 + PyTorch Opt + Headless MuJoCo (EGL)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPATRACKER_DIR="${REPO_ROOT}/third_party/SpaTrackerV2"

# Install MuJoCo + CoACD + geometry + H.264 video writer without disturbing Kaggle's PyTorch/CUDA
pip install -q mujoco coacd trimesh shapely mapbox-earcut scipy pyyaml opencv-python-headless "imageio[ffmpeg]" tqdm huggingface_hub einops timm omegaconf hydra-core safetensors

mkdir -p "${REPO_ROOT}/third_party"
if [ ! -d "${SPATRACKER_DIR}" ]; then
  git clone https://github.com/henry123-boy/SpaTrackerV2.git "${SPATRACKER_DIR}" || true
fi

if [ -f "${SPATRACKER_DIR}/models/SpaTrackV2/models/predictor.py" ]; then
  # Optional RGB-D tracker. Do not replace Kaggle's torch/CUDA build.
  pip install -q decord easydict einx kornia prettytable flow_vis mediapy jaxtyping || echo "[NB4] Optional tracker dependencies unavailable"
  pip install -q 'git+https://github.com/EasternJournalist/utils3d.git@d3a577acf0a9ad7e513a1416449a07b6f47d967f' || echo "[NB4] utils3d unavailable"
  pip install -q --only-binary=:all: pyceres==2.4 pycolmap==3.12.6 || echo "[NB4] Optional geometry dependencies unavailable"
  PYTHONPATH="${REPO_ROOT}/src:${SPATRACKER_DIR}:${PYTHONPATH:-}" python -c 'from real2sim_ego.utils.spa_compat import load_predictor; load_predictor()' || echo "[NB4] SpaTracker import failed, flow_moge remains available"
fi

pip install -q --no-deps -e "${REPO_ROOT}"
echo "[NB4 Setup] MuJoCo + CoACD + optional SpaTrackerV2 + real2sim-ego ready (set MUJOCO_GL=egl for headless render)."
