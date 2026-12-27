#!/usr/bin/env bash
# Setup script for Kaggle Notebook 1: Isolated Miniconda Python 3.8 env for legacy EgoHOS (mmcv-full==1.6.0)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_DIR="/tmp/miniconda_egohos"
EGOHOS_DIR="${REPO_ROOT}/third_party/EgoHOS"

if [ ! -d "${CONDA_DIR}" ]; then
  echo "[NB1 Setup] Installing isolated Miniconda into ${CONDA_DIR}..."
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-py38_23.11.0-2-Linux-x86_64.sh -O /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p "${CONDA_DIR}"
  rm -f /tmp/miniconda.sh
fi

PY="${CONDA_DIR}/bin/python"
PIP="${CONDA_DIR}/bin/pip"

"${PIP}" install -q --upgrade pip
# Prebuilt PyTorch 1.12.1 + CUDA 11.3 + prebuilt mmcv-full 1.6.0 wheel (installs in ~90s without C++ compile!)
"${PIP}" install -q torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
"${PIP}" install -q mmcv-full==1.6.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.12.0/index.html
"${PIP}" install -q opencv-python-headless scipy pyyaml tqdm shapely trimesh gdown prettytable

mkdir -p "${REPO_ROOT}/third_party"
if [ ! -d "${EGOHOS_DIR}" ]; then
  git clone --recursive https://github.com/owenzlz/EgoHOS.git "${EGOHOS_DIR}"
fi

"${PIP}" install -q -e "${EGOHOS_DIR}/mmsegmentation"
"${PIP}" install -q --no-deps -e "${REPO_ROOT}"

if [ ! -d "${EGOHOS_DIR}/mmsegmentation/work_dirs" ]; then
  echo "[NB1 Setup] Downloading EgoHOS pretrained checkpoints..."
  pushd "${EGOHOS_DIR}/mmsegmentation" >/dev/null
  "${CONDA_DIR}/bin/gdown" --fuzzy "https://drive.google.com/file/d/1DEJBeQ3cR1q7cjjzwDUIQVSoptT-y9U7/view?usp=drive_link" -O work_dirs.zip
  unzip -q work_dirs.zip && rm -f work_dirs.zip
  popd >/dev/null
fi

echo "[NB1 Setup] Ready! Run Stage 1 using: ${PY} -m real2sim_ego.stages.stage1_egohos ..."
