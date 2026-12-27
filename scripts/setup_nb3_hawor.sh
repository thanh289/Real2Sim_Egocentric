#!/usr/bin/env bash
# Setup script for Kaggle Notebook 3: HaWoR (primary 4D hand tracker) + cached CUDA wheels + WiLoR fallback
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HAWOR_DIR="${REPO_ROOT}/third_party/HaWoR"
MANO_DATASET_DIR="${MANO_DATASET_DIR:-/kaggle/input/mano-models}"
WHEEL_CACHE_IN="${WHEEL_CACHE_IN:-/kaggle/input/hawor-wheels}"
WHEEL_CACHE_OUT="/kaggle/working/hawor_built_wheels"

mkdir -p "${REPO_ROOT}/third_party"
if [ ! -d "${HAWOR_DIR}" ]; then
  git clone --recursive https://github.com/ThunderVVV/HaWoR.git "${HAWOR_DIR}"
fi

pip install -q huggingface_hub timm einops yacs scikit-image smplx chumpy opencv-python-headless scipy pyyaml tqdm shapely trimesh
# Lightweight WiLoR-mini fallback so `--backend wilor` is always available immediately
pip install -q "git+https://github.com/warmshao/WiLoR-mini.git" || true

# Install or build DROID-SLAM CUDA wheels (5 seconds if cached in /kaggle/input/hawor-wheels!)
if compgen -G "${WHEEL_CACHE_IN}/*.whl" > /dev/null; then
  echo "[NB3 Setup] Installing pre-built HaWoR CUDA wheels from ${WHEEL_CACHE_IN}..."
  pip install -q "${WHEEL_CACHE_IN}"/*.whl
else
  echo "[NB3 Setup] Building HaWoR CUDA wheels once and caching to ${WHEEL_CACHE_OUT}..."
  mkdir -p "${WHEEL_CACHE_OUT}"
  if [ -d "${HAWOR_DIR}/thirdparty/DROID-SLAM" ]; then
    pip wheel --no-build-isolation "${HAWOR_DIR}/thirdparty/DROID-SLAM" -w "${WHEEL_CACHE_OUT}" || true
  fi
  if compgen -G "${WHEEL_CACHE_OUT}/*.whl" > /dev/null; then
    pip install -q "${WHEEL_CACHE_OUT}"/*.whl
  fi
fi

# Link gated MANO pickle files from Private Kaggle Dataset
mkdir -p "${HAWOR_DIR}/_DATA/data/mano" "${HAWOR_DIR}/_DATA/data_left/mano_left"
if [ -f "${MANO_DATASET_DIR}/MANO_RIGHT.pkl" ]; then
  ln -sf "${MANO_DATASET_DIR}/MANO_RIGHT.pkl" "${HAWOR_DIR}/_DATA/data/mano/MANO_RIGHT.pkl"
fi
if [ -f "${MANO_DATASET_DIR}/MANO_LEFT.pkl" ]; then
  ln -sf "${MANO_DATASET_DIR}/MANO_LEFT.pkl" "${HAWOR_DIR}/_DATA/data_left/mano_left/MANO_LEFT.pkl"
fi

# Download HaWoR & Infiller checkpoints from Hugging Face
python - <<PY
from pathlib import Path
from huggingface_hub import snapshot_download
dst = Path("${HAWOR_DIR}") / "weights"
dst.mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id="ThunderVVV/HaWoR", local_dir=str(dst), local_dir_use_symlinks=False)
print("[NB3 Setup] HaWoR checkpoints downloaded to", dst)
PY

pip install -q -e "${REPO_ROOT}"
echo "[NB3 Setup] Ready!"
