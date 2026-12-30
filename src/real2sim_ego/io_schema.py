"""Compressed single-file (.npz) stage I/O helpers designed for Kaggle Output Chaining.

Packing each video's intermediate tensors into a single compressed `.npz` file avoids
Kaggle's `/kaggle/working/` file-count bottleneck (>10,000 loose PNGs hangs notebook commit).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict
import numpy as np


def save_stage_npz(out_path: str | Path, arrays: Dict[str, np.ndarray], meta: Dict[str, Any] | None = None) -> Path:
    """Save numpy arrays plus a JSON-serialized metadata dict into one compressed `.npz`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = dict(arrays)
    if meta is not None:
        payload["__meta_json__"] = np.array(json.dumps(meta, ensure_ascii=False))
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=out_path.parent, suffix=".partial", delete=False) as fp:
        tmp = Path(fp.name)
    try:
        with tmp.open("wb") as fp:
            np.savez_compressed(fp, **payload)
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_path


def load_stage_npz(in_path: str | Path) -> tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Load arrays and decoded metadata dict from a stage `.npz` archive."""
    in_path = Path(in_path)
    with np.load(in_path, allow_pickle=False) as data:
        arrays: Dict[str, np.ndarray] = {}
        meta: Dict[str, Any] = {}
        for k in data.files:
            if k == "__meta_json__":
                meta = json.loads(str(data[k].item()))
            else:
                arrays[k] = data[k]
    return arrays, meta
