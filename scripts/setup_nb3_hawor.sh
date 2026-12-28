#!/usr/bin/env bash
# Setup script for Kaggle Notebook 3: HaWoR (primary 4D hand tracker) + cached CUDA wheels + WiLoR fallback
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HAWOR_DIR="${REPO_ROOT}/third_party/HaWoR"
WHEEL_CACHE_IN="${WHEEL_CACHE_IN:-/kaggle/input/hawor-wheels}"
WHEEL_CACHE_OUT="/kaggle/working/hawor_built_wheels"

mkdir -p "${REPO_ROOT}/third_party"
if [ ! -d "${HAWOR_DIR}" ]; then
  git clone --recursive https://github.com/ThunderVVV/HaWoR.git "${HAWOR_DIR}"
fi

# 1. Install chumpy WITHOUT PEP 517 build isolation (fixes Python 3.12/3.13 `Failed to build chumpy`!)
pip install -q setuptools wheel
pip install -q --no-deps --no-build-isolation \
  "git+https://github.com/mattloper/chumpy@9b045ff5d6588a24a0bab52c83f032e2ba433e17" \
  || pip install -q --no-deps --no-build-isolation chumpy==0.70

# 2. Core HaWoR + WiLoR dependencies (use --no-deps on WiLoR-mini to avoid clashing with Kaggle torchvision+cu130)
pip install -q huggingface_hub timm einops yacs scikit-image smplx opencv-python-headless scipy pyyaml tqdm shapely trimesh ultralytics roma omegaconf hydra-core
pip install -q --no-deps --no-build-isolation "git+https://github.com/warmshao/WiLoR-mini.git" || true

# 3. Install or build DROID-SLAM CUDA wheels (5 seconds if cached in /kaggle/input/hawor-wheels!)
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

# 4. Auto-locate gated MANO pickle files anywhere under /kaggle/input (or MANO_DATASET_DIR)
MANO_R="${MANO_DATASET_DIR:-}/MANO_RIGHT.pkl"
MANO_L="${MANO_DATASET_DIR:-}/MANO_LEFT.pkl"
if [ ! -f "${MANO_R}" ] && [ -d /kaggle/input ]; then
  MANO_R="$(find /kaggle/input -maxdepth 5 -name 'MANO_RIGHT.pkl' 2>/dev/null | head -n 1 || true)"
fi
if [ ! -f "${MANO_L}" ] && [ -d /kaggle/input ]; then
  MANO_L="$(find /kaggle/input -maxdepth 5 -name 'MANO_LEFT.pkl' 2>/dev/null | head -n 1 || true)"
fi

mkdir -p "${HAWOR_DIR}/_DATA/data/mano" "${HAWOR_DIR}/_DATA/data_left/mano_left"
if [ -n "${MANO_R}" ] && [ -f "${MANO_R}" ]; then
  ln -sf "${MANO_R}" "${HAWOR_DIR}/_DATA/data/mano/MANO_RIGHT.pkl"
  echo "[NB3 Setup] Linked MANO_RIGHT.pkl from ${MANO_R}"
else
  echo "[NB3 Setup][WARN] MANO_RIGHT.pkl not found! Attach your mano-models Private Dataset."
fi
if [ -n "${MANO_L}" ] && [ -f "${MANO_L}" ]; then
  ln -sf "${MANO_L}" "${HAWOR_DIR}/_DATA/data_left/mano_left/MANO_LEFT.pkl"
  echo "[NB3 Setup] Linked MANO_LEFT.pkl from ${MANO_L}"
else
  echo "[NB3 Setup][WARN] MANO_LEFT.pkl not found! Attach your mano-models Private Dataset."
fi

# 5. Download HaWoR & Infiller checkpoints from Hugging Face
python - <<PY
from pathlib import Path
from huggingface_hub import snapshot_download
dst = Path("${HAWOR_DIR}") / "weights"
dst.mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id="ThunderVVV/HaWoR", local_dir=str(dst), local_dir_use_symlinks=False)
print("[NB3 Setup] HaWoR checkpoints downloaded to", dst)
PY

pip install -q --no-deps -e "${REPO_ROOT}"
echo "[NB3 Setup] Ready!"
