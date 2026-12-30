"""Stage 3 (Notebook 3): 4D Hand Motion Tracking (`HaWoR` primary, `WiLoR` fallback) + Table Alignment.

Prevents the 'Two World Coordinate Systems Clash' (`HaWoR` DROID-SLAM world vs. `MoGe-2` table world):
- Extracts temporally smooth, motion-infilled camera-space MANO hand meshes & 21 joints from HaWoR
  (passing MoGe-2's metric focal length `--img_focal` so perspective projection matches!).
- Anchors camera-space hand depth along camera rays to MoGe-2's metric depth inside the eroded SAM 2
  hand mask using a filtered rigid translation, then transforms into `T_world_from_cam[t]` so
  hands sit cleanly on the `z = 0` table plane!
"""

from __future__ import annotations

import argparse
import inspect
import subprocess
import tempfile
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple
import cv2
import numpy as np
from scipy.signal import savgol_filter
from tqdm import tqdm
from real2sim_ego.batch import run_batch, NoValidHand

# Python 3.12/3.13 + NumPy 2.x compatibility shim for legacy MANO `.pkl` files loaded via chumpy
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec  # type: ignore[attr-defined]
for _alias, _builtin in [("bool", bool), ("int", int), ("float", float), ("complex", complex), ("object", object), ("str", str)]:
    if not hasattr(np, _alias):
        setattr(np, _alias, _builtin)

from real2sim_ego.config import PipelineConfig, load_config
from real2sim_ego.io_schema import load_stage_npz, save_stage_npz
from real2sim_ego.stages.stage2_sam2_moge import unpack_bool_masks
from real2sim_ego.utils.geometry3d import transform_points
from real2sim_ego.utils.video import list_videos, read_video_frames, write_mp4


from real2sim_ego.utils.hand_depth import align_cam_hand_to_moge_table, hand_summary


_HAWOR_CAPTURED_FRAMES: list = []
_HAWOR_CAPTURED_FACES: list = []
_HAWOR_LAST_CAM_RT: list = [None, None]
_HAWOR_IMG_HW: list = [720, 960]


def run_hawor_camera_space(
    frames_rgb: np.ndarray,
    fps: float,
    focal_px: float,
    hawor_repo_dir: Path,
    tmp_video_path: Path,
    K_px_0: Optional[np.ndarray] = None,
    left_masks_2d: Optional[np.ndarray] = None,
    right_masks_2d: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Run `ThunderVVV/HaWoR` camera-space 4D hand motion directly WITHOUT `pytorch3d` or `DROID-SLAM`.

    Captures exact per-frame 3D MANO meshes + camera transform `(cam_R, cam_T)` + exact frame index
    `frame_ck[img_i]` directly from `hawor_motion_estimation`.
    """
    import os
    import types
    from argparse import Namespace
    import torch

    tmp_video_path = tmp_video_path.resolve()
    write_mp4(tmp_video_path, list(frames_rgb), fps=fps)
    hawor_repo_dir = hawor_repo_dir.resolve()
    if str(hawor_repo_dir) not in sys.path:
        sys.path.insert(0, str(hawor_repo_dir))

    # Reset module-level capture buffers before each video (since hawor_video caches its Renderer import!)
    _HAWOR_CAPTURED_FRAMES.clear()
    _HAWOR_CAPTURED_FACES.clear()
    _HAWOR_LAST_CAM_RT[0], _HAWOR_LAST_CAM_RT[1] = None, None
    _HAWOR_IMG_HW[0], _HAWOR_IMG_HW[1] = int(frames_rgb.shape[1]), int(frames_rgb.shape[2])

    # Stub `lib.vis.renderer` ONCE so PyTorch3D is never required during headless geometry extraction
    if "lib.vis.renderer" not in sys.modules:
        stub_mod = types.ModuleType("lib.vis.renderer")

        class _DummyRenderer:
            def __init__(self, *args, **kwargs):
                self.W = int(args[0]) if len(args) >= 2 and isinstance(args[0], (int, np.integer)) else int(kwargs.get("width", _HAWOR_IMG_HW[1]))
                self.H = int(args[1]) if len(args) >= 2 and isinstance(args[1], (int, np.integer)) else int(kwargs.get("height", _HAWOR_IMG_HW[0]))

            def create_camera_from_cv(self, cam_R=None, cam_T=None, *args, **kwargs):
                r_np = cam_R.detach().cpu().numpy() if hasattr(cam_R, "detach") else (np.asarray(cam_R) if cam_R is not None else None)
                t_np = cam_T.detach().cpu().numpy() if hasattr(cam_T, "detach") else (np.asarray(cam_T) if cam_T is not None else None)
                _HAWOR_LAST_CAM_RT[0] = r_np
                _HAWOR_LAST_CAM_RT[1] = t_np
                return None, None

            def render_multiple(self, verts, faces, verts_color, *args, **kwargs):
                v_np = verts.detach().cpu().numpy() if hasattr(verts, "detach") else np.asarray(verts)
                c_np = verts_color.detach().cpu().numpy() if hasattr(verts_color, "detach") else np.asarray(verts_color)
                # Normalize ANY vertex layout `(1, N, 778, 3)`, `(N, 778, 3)`, or `(1, N*778, 3)` -> `(N, 778, 3)`!
                v_hands = v_np.reshape(-1, 778, 3).astype(np.float32)
                n_h = v_hands.shape[0]
                # `verts_color` in HaWoR is per-hand RGBA `(1, N, 4)` (size 4 for 1 hand) or per-vertex `(1, N, 778, 3/4)`
                c_last = c_np.shape[-1] if c_np.ndim >= 1 and c_np.shape[-1] in (3, 4) else 3
                if n_h > 0 and c_np.size >= n_h * c_last and (c_np.size % (n_h * c_last) == 0):
                    c_hands = c_np.reshape(n_h, -1, c_last).mean(axis=1)[:, :3].astype(np.float32)
                else:
                    c_hands = np.full((n_h, 3), 0.5, dtype=np.float32)

                # Apply (cam_R, cam_T) if HaWoR passed 3x3 / 3x1 extrinsics to create_camera_from_cv
                r_np, t_np = _HAWOR_LAST_CAM_RT[0], _HAWOR_LAST_CAM_RT[1]
                if r_np is not None and t_np is not None and r_np.size >= 9 and t_np.size >= 3:
                    r_mat = r_np.reshape(-1, 3, 3)[0].astype(np.float32)
                    t_vec = t_np.reshape(-1, 3)[0].astype(np.float32)
                    v_hands = np.einsum("hij,kj->hik", v_hands, r_mat) + t_vec[None, None, :]

                # Read exact video frame index `frame_ck[img_i]` from caller `hawor_motion_estimation` locals
                exact_f_idx = len(_HAWOR_CAPTURED_FRAMES)
                caller = inspect.currentframe()
                if caller is not None and caller.f_back is not None:
                    f_loc = caller.f_back.f_locals
                    if "frame_ck" in f_loc and "img_i" in f_loc:
                        try:
                            exact_f_idx = int(f_loc["frame_ck"][f_loc["img_i"]])
                        except Exception:
                            pass

                _HAWOR_CAPTURED_FRAMES.append((exact_f_idx, v_hands, c_hands))
                if not _HAWOR_CAPTURED_FACES:
                    f_np = faces.detach().cpu().numpy() if hasattr(faces, "detach") else np.asarray(faces)
                    f_np = f_np.reshape(-1, 3)
                    _HAWOR_CAPTURED_FACES.append(f_np.astype(np.int32))
                return (
                    np.zeros((self.H, self.W, 3), dtype=np.uint8),
                    np.zeros((self.H, self.W), dtype=np.uint8),
                )

            def __getattr__(self, name):
                def _noop(*args, **kwargs):
                    return np.zeros((self.H, self.W, 3), dtype=np.uint8)
                return _noop

        stub_mod.Renderer = _DummyRenderer  # type: ignore[attr-defined]
        sys.modules["lib.vis.renderer"] = stub_mod

    # PyTorch 2.6+ defaults `weights_only=True` (and Lightning passes `weights_only=None`),
    # which rejects OmegaConf DictConfig objects inside HaWoR's official `.ckpt` files.
    orig_torch_load = torch.load

    def _trusted_torch_load(*args, **kwargs):
        if kwargs.get("weights_only") is None or kwargs.get("weights_only") is True:
            kwargs["weights_only"] = False
        return orig_torch_load(*args, **kwargs)

    torch.load = _trusted_torch_load  # type: ignore[assignment]

    orig_cwd = os.getcwd()
    seq_folder_path: Optional[Path] = None
    try:
        os.chdir(str(hawor_repo_dir))
        from scripts.scripts_test_video.detect_track_video import detect_track_video  # type: ignore
        from scripts.scripts_test_video.hawor_video import hawor_motion_estimation  # type: ignore

        ckpt = hawor_repo_dir / "weights" / "hawor" / "checkpoints" / "hawor.ckpt"
        infiller = hawor_repo_dir / "weights" / "hawor" / "checkpoints" / "infiller.pt"
        if not ckpt.exists():
            ckpts = sorted(hawor_repo_dir.rglob("hawor.ckpt"))
            if ckpts:
                ckpt = ckpts[0]
        if not infiller.exists():
            infs = sorted(hawor_repo_dir.rglob("infiller.pt"))
            if infs:
                infiller = infs[0]

        hawor_args = Namespace(
            video_path=str(tmp_video_path.resolve()),
            input_type="file",
            img_focal=float(focal_px),
            checkpoint=str(ckpt),
            infiller_weight=str(infiller),
            vis_mode="world",  # Skips PyTorch3D cam-view rendering inside hawor_motion_estimation!
        )
        start_idx, end_idx, seq_folder, _ = detect_track_video(hawor_args)
        seq_folder_path = Path(seq_folder).resolve()
        frame_chunks_all, _ = hawor_motion_estimation(hawor_args, start_idx, end_idx, seq_folder)
        hawor_n_frames = max(1, int(end_idx) - int(start_idx))
        # Primary extraction: exact 3D MANO meshes captured directly at `frame_ck[img_i]` from HaWoR!
        if _HAWOR_CAPTURED_FRAMES:
            captured = _extract_from_captured_render(
                captured_frames=list(_HAWOR_CAPTURED_FRAMES),
                captured_faces=_HAWOR_CAPTURED_FACES[0] if _HAWOR_CAPTURED_FACES else np.zeros((0, 3), dtype=np.int32),
                hawor_repo_dir=hawor_repo_dir,
                src_num_frames=hawor_n_frames,
                target_T=frames_rgb.shape[0],
                K_px_0=K_px_0,
                left_masks_2d=left_masks_2d,
                right_masks_2d=right_masks_2d,
            )

            if any(captured[side+"_valid"].any() for side in ("left","right")):
                return captured

        # Official HaWoR returns lists of frame IDs, not vertices. Native
        # camera-space JSON is the authoritative fallback for this format.
        if isinstance(frame_chunks_all, dict) and not any(
                isinstance(v, dict) for v in frame_chunks_all.values()):
            return _recover_cam_space(seq_folder_path, hawor_repo_dir, frame_chunks_all,
                                      hawor_n_frames, frames_rgb.shape[0])
        parsed = _standardize_hand_dict(
            frame_chunks_all,
            num_frames=frames_rgb.shape[0],
            src_num_frames=hawor_n_frames,
            seq_folder=seq_folder_path,
        )
        if np.any(parsed["left_valid"]) or np.any(parsed["right_valid"]):
            return parsed
        return _recover_cam_space(seq_folder_path, hawor_repo_dir, frame_chunks_all,
                                  hawor_n_frames, frames_rgb.shape[0])
    finally:
        torch.load = orig_torch_load  # type: ignore[assignment]
        os.chdir(orig_cwd)
        _HAWOR_CAPTURED_FRAMES.clear()
        _HAWOR_CAPTURED_FACES.clear()


def _recover_cam_space(seq, repo, chunks, src_frames, target_frames):
    """HaWoR stores per-hand MANO parameters in cam_space/{0,1}/first_last.json."""
    import json
    import torch

    paths = sorted((seq/"cam_space").glob("*/*.json"))
    if not paths:
        if isinstance(chunks, dict) and any(len(v) for v in chunks.values()):
            raise ValueError("HaWoR returned tracks but no MANO capture or cam_space JSON")
        raise NoValidHand(f"No HaWoR hand track or cam_space JSON ({src_frames} frames)")

    from scripts.scripts_test_video.hawor_video import (
        get_mano_faces, rotation_matrix_to_angle_axis, run_mano, run_mano_left,
    )
    out = {}
    faces = np.asarray(get_mano_faces(), dtype=np.int32)
    for idx, side, decode, model_path in (
        (0, "left", run_mano_left, "_DATA/data_left/mano_left/MANO_LEFT.pkl"),
        (1, "right", run_mano, "_DATA/data/mano/MANO_RIGHT.pkl"),
    ):
        verts = np.zeros((src_frames,778,3), np.float32)
        valid = np.zeros(src_frames, bool)
        for path in paths:
            if path.parent.name != str(idx):
                continue
            first, last = map(int, path.stem.split("_"))
            ids = np.arange(first, last+1)
            # The JSON filename only encodes the endpoints of a chunk.
            for chunk in chunks.get(idx, []) if isinstance(chunks, dict) else []:
                if len(chunk) and chunk[0] == first and chunk[-1] == last:
                    ids = np.asarray(chunk, dtype=int)
                    break
            if not len(ids) or ids.min() < 0 or ids.max() >= src_frames or (np.diff(ids) <= 0).any():
                raise ValueError(f"Invalid HaWoR frame range in {path.name}")
            raw = json.loads(path.read_text(encoding="utf8"))
            trans, root, pose, betas = [torch.as_tensor(raw["init_"+k], dtype=torch.float32)
                                        for k in ("trans","root_orient","hand_pose","betas")]
            if trans.shape != (1,len(ids),3):
                raise ValueError(f"HaWoR chunk length mismatch in {path.name}")
            with torch.no_grad():
                result = decode(trans, rotation_matrix_to_angle_axis(root),
                                rotation_matrix_to_angle_axis(pose), betas=betas)
                values = result["vertices"][0].detach().cpu().numpy()
            verts[ids] = values
            valid[ids] = np.isfinite(values).all((1,2)) & (np.ptp(values,axis=1).max(1) > 1e-5)
        verts[~valid] = 0
        v = _resample_time(verts, target_frames)
        out[side+"_verts_cam"] = v
        out[side+"_valid"] = _resample_time(valid, target_frames)
        out["faces_"+side] = faces if idx else faces[:,[0,2,1]]
        if valid.any() and not (repo/model_path).is_file():
            raise FileNotFoundError(model_path)
        out[side+"_joints_cam"] = (_mano_verts_to_21_joints(v, repo/model_path) if valid.any()
                                    else np.zeros((target_frames,21,3), np.float32))
    if not any(out[s+"_valid"].any() for s in ("left","right")):
        raise NoValidHand("No usable hand after decoding cam_space JSON")
    print(f"[HaWoR] Recovered {len(paths)} cam_space JSON chunks for {seq.name}")
    out["source"] = "cam_space_json"
    return out


def _mano_verts_to_21_joints(verts: np.ndarray, mano_pkl_path: Path) -> np.ndarray:
    """Compute exact 21 MANO joints (16 regressed skeletal joints + 5 canonical fingertips) from `(T, 778, 3)`."""
    import pickle

    # Canonical MANO fingertip vertex indices: thumb, index, middle, ring, pinky
    tip_vids = [744, 320, 443, 554, 671]
    if mano_pkl_path.exists():
        with open(mano_pkl_path, "rb") as f:
            mdata = pickle.load(f, encoding="latin1")
        J_reg = mdata["J_regressor"]
        if hasattr(J_reg, "toarray"):
            J_reg = J_reg.toarray()
        J_reg = np.asarray(J_reg, dtype=np.float32)  # (16, 778)
        j16 = np.einsum("jk,tkc->tjc", J_reg, verts)  # (T, 16, 3)
        tips = verts[:, tip_vids, :]                  # (T, 5, 3)
        # Reorder into standard 21-joint OpenPose/MANO layout so fingertips sit at indices [4, 8, 12, 16, 20]:
        # J_reg order: 0=wrist, 1-3=index, 4-6=middle, 7-9=pinky, 10-12=ring, 13-15=thumb
        j21 = np.zeros((verts.shape[0], 21, 3), dtype=np.float32)
        j21[:, 0] = j16[:, 0]           # Wrist
        j21[:, 1:4] = j16[:, 13:16]     # Thumb MCP/PIP/DIP
        j21[:, 4] = tips[:, 0]          # Thumb tip
        j21[:, 5:8] = j16[:, 1:4]       # Index MCP/PIP/DIP
        j21[:, 8] = tips[:, 1]          # Index tip
        j21[:, 9:12] = j16[:, 4:7]      # Middle MCP/PIP/DIP
        j21[:, 12] = tips[:, 2]         # Middle tip
        j21[:, 13:16] = j16[:, 10:13]   # Ring MCP/PIP/DIP
        j21[:, 16] = tips[:, 3]         # Ring tip
        j21[:, 17:20] = j16[:, 7:10]    # Pinky MCP/PIP/DIP
        j21[:, 20] = tips[:, 4]         # Pinky tip
        return j21

    # Fallback if MANO pkl is missing: wrist centroid + 5 fingertips duplicated cleanly
    j21 = np.repeat(verts.mean(axis=1, keepdims=True), 21, axis=1).astype(np.float32)
    for k, vid in zip([4, 8, 12, 16, 20], tip_vids):
        j21[:, k] = verts[:, vid]
    return j21


def _extract_from_captured_render(
    captured_frames: list[tuple[int, np.ndarray, np.ndarray]],
    captured_faces: np.ndarray,
    hawor_repo_dir: Path,
    src_num_frames: int,
    target_T: int,
    K_px_0: Optional[np.ndarray] = None,
    left_masks_2d: Optional[np.ndarray] = None,
    right_masks_2d: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Extract left/right `(T, 778, 3)` camera-space MANO meshes captured from HaWoR's render_multiple."""
    max_f = max((f_idx for f_idx, _, _ in captured_frames), default=0)
    src_T = max(int(src_num_frames), max_f + 1, 1)

    l_verts_src = np.zeros((src_T, 778, 3), dtype=np.float32)
    r_verts_src = np.zeros((src_T, 778, 3), dtype=np.float32)
    l_valid_src = np.zeros(src_T, dtype=bool)
    r_valid_src = np.zeros(src_T, dtype=bool)

    fx = float(K_px_0[0, 0]) if K_px_0 is not None else 700.0
    fy = float(K_px_0[1, 1]) if K_px_0 is not None else 700.0
    cx = float(K_px_0[0, 2]) if K_px_0 is not None else 480.0
    cy = float(K_px_0[1, 2]) if K_px_0 is not None else 360.0

    for src_f, v_hands, c_hands in captured_frames:
        if src_f < 0 or src_f >= src_T:
            continue
        # Map 30-FPS HaWoR frame index to corresponding Stage-2 mask frame index
        tgt_f = int(np.clip(round(src_f * (target_T - 1) / max(src_T - 1, 1)), 0, target_T - 1))

        for h in range(v_hands.shape[0]):
            v_h = v_hands[h]  # (778, 3) guaranteed!
            c_h = c_hands[h]  # (3,) per-hand RGB color guaranteed!
            if not np.isfinite(v_h).all() or np.linalg.norm(v_h.mean(axis=0)) < 1e-5:
                continue

            # Determine left vs right by 2D projection overlap with Stage-2 SAM2/EgoHOS left/right hand masks!
            is_right: Optional[bool] = None
            if left_masks_2d is not None and right_masks_2d is not None:
                H_m, W_m = left_masks_2d.shape[1:]
                zs = np.maximum(v_h[:, 2], 0.05)
                us = np.clip(np.rint(fx * v_h[:, 0] / zs + cx).astype(int), 0, W_m - 1)
                vs = np.clip(np.rint(fy * v_h[:, 1] / zs + cy).astype(int), 0, H_m - 1)
                l_hits = int(np.count_nonzero(left_masks_2d[tgt_f, vs, us]))
                r_hits = int(np.count_nonzero(right_masks_2d[tgt_f, vs, us]))
                if l_hits > 25 or r_hits > 25:
                    is_right = r_hits >= l_hits

            if is_right is None:
                # Fallback: HaWoR vertex color tint or egocentric X-side heuristic
                if abs(float(c_h[0] - c_h[2])) > 0.04:
                    is_right = bool(c_h[0] < c_h[2])
                else:
                    is_right = bool(float(v_h[:, 0].mean()) >= 0.0)

            if is_right and not r_valid_src[src_f]:
                r_verts_src[src_f] = v_h
                r_valid_src[src_f] = True
            elif (not is_right) and not l_valid_src[src_f]:
                l_verts_src[src_f] = v_h
                l_valid_src[src_f] = True
            elif not r_valid_src[src_f]:
                r_verts_src[src_f] = v_h
                r_valid_src[src_f] = True
            elif not l_valid_src[src_f]:
                l_verts_src[src_f] = v_h
                l_valid_src[src_f] = True

    l_verts = _resample_time(l_verts_src, target_T)
    r_verts = _resample_time(r_verts_src, target_T)
    l_valid = _resample_time(l_valid_src, target_T)
    r_valid = _resample_time(r_valid_src, target_T)

    mano_r = hawor_repo_dir / "_DATA" / "data" / "mano" / "MANO_RIGHT.pkl"
    mano_l = hawor_repo_dir / "_DATA" / "data_left" / "mano_left" / "MANO_LEFT.pkl"
    l_joints = _mano_verts_to_21_joints(l_verts, mano_l) if np.any(l_valid) else np.zeros((target_T, 21, 3), dtype=np.float32)
    r_joints = _mano_verts_to_21_joints(r_verts, mano_r) if np.any(r_valid) else np.zeros((target_T, 21, 3), dtype=np.float32)

    f_single = captured_faces[captured_faces.max(axis=-1) < 778] if captured_faces.size > 0 else np.zeros((0, 3), dtype=np.int32)
    return {
        "left_verts_cam": l_verts,
        "left_joints_cam": l_joints,
        "left_valid": l_valid,
        "right_verts_cam": r_verts,
        "right_joints_cam": r_joints,
        "right_valid": r_valid,
        "faces_right": f_single,
        "faces_left": f_single[:, [0, 2, 1]] if f_single.size > 0 else f_single,
    }


def _resample_time(arr: np.ndarray, target_T: int) -> np.ndarray:
    """Resample axis-0 from HaWoR's 30-FPS frame count cleanly to Stage 2's `target_T` frames."""
    src_T = arr.shape[0]
    if src_T == target_T:
        return arr
    idx = np.rint(np.linspace(0, src_T - 1, target_T)).astype(int)
    return arr[idx]


def _standardize_hand_dict(
    raw: object,
    num_frames: int,
    src_num_frames: Optional[int] = None,
    seq_folder: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    """Normalize HaWoR / MANO output dictionary into standard `(T, 778, 3)` & `(T, 21, 3)` arrays."""
    T = num_frames
    out = {
        "left_verts_cam": np.zeros((T, 778, 3), dtype=np.float32),
        "left_joints_cam": np.zeros((T, 21, 3), dtype=np.float32),
        "left_valid": np.zeros(T, dtype=bool),
        "right_verts_cam": np.zeros((T, 778, 3), dtype=np.float32),
        "right_joints_cam": np.zeros((T, 21, 3), dtype=np.float32),
        "right_valid": np.zeros(T, dtype=bool),
        "faces_right": np.zeros((0, 3), dtype=np.int32),
        "faces_left": np.zeros((0, 3), dtype=np.int32),
    }

    # Check if HaWoR wrote per-side `.npy`/`.npz`/`.pkl` motion files inside `seq_folder`
    if not isinstance(raw, dict):
        if seq_folder is not None:
            saved = sorted(p.relative_to(seq_folder).as_posix() for p in seq_folder.rglob("*") if p.is_file() and p.suffix in (".npy", ".npz", ".pkl", ".pt"))
            print(f"[Stage 3][HaWoR debug] frame_chunks_all type={type(raw).__name__}, saved_files={saved[:12]}")
        return out

    for side_key, prefix in [(0, "left"), (1, "right"), ("left", "left"), ("right", "right")]:
        if side_key in raw and isinstance(raw[side_key], dict):
            sub = raw[side_key]
            v = np.asarray(sub.get("verts", sub.get("vertices", [])))
            j = np.asarray(sub.get("joints", sub.get("keypoints_3d", [])))
            if v.ndim == 3 and v.shape[1] == 778:
                v_rs = _resample_time(v, T)
                out[f"{prefix}_verts_cam"] = v_rs.astype(np.float32)
                out[f"{prefix}_valid"] = np.linalg.norm(v_rs.mean(axis=1), axis=-1) > 1e-5
            if j.ndim == 3 and j.shape[1] >= 21:
                j_rs = _resample_time(j[:, :21], T)
                out[f"{prefix}_joints_cam"] = j_rs.astype(np.float32)
    if "faces" in raw:
        f_arr = np.asarray(raw["faces"], dtype=np.int32)
        out["faces_right"] = f_arr
        out["faces_left"] = f_arr[:, [0, 2, 1]]

    # Print concise schema summary if standard keys didn't match so we can map HaWoR's exact output immediately
    if not (np.any(out["left_valid"]) or np.any(out["right_valid"])):
        saved = []
        if seq_folder is not None:
            saved = sorted(
                p.relative_to(seq_folder).as_posix()
                for p in seq_folder.rglob("*")
                if p.is_file() and p.suffix in (".npy", ".npz", ".pkl", ".pt")
            )
        sample_info = {}
        for k in list(raw.keys())[:4]:
            v = raw[k]
            if isinstance(v, dict):
                sample_info[str(k)] = {
                    str(sk): (type(sv).__name__, getattr(sv, "shape", len(sv) if hasattr(sv, "__len__") else None))
                    for sk, sv in list(v.items())[:8]
                }
            elif isinstance(v, (list, tuple)) and len(v) > 0:
                first = v[0]
                if isinstance(first, dict):
                    sample_info[str(k)] = f"list[{len(v)}] of dict keys={list(first.keys())[:8]}"
                else:
                    sample_info[str(k)] = f"{type(v).__name__}[{len(v)}] of {type(first).__name__}"
            else:
                sample_info[str(k)] = (type(v).__name__, getattr(v, "shape", None))
        print(f"[Stage 3][HaWoR debug] schema={sample_info}, saved_files={saved[:12]}")
    return out


def run_wilor_fallback(
    frames_rgb: np.ndarray,
    focal_px: float,
    left_masks_2d: np.ndarray,
    right_masks_2d: np.ndarray,
    smooth_window: int,
    device: str,
) -> Dict[str, np.ndarray]:
    """Fast zero-SLAM `WiLoR` fallback (`rolpotamias/WiLoR` / `wilor_mini`) + temporal smoothing."""
    from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (  # type: ignore
        WiLoRHandPose3dEstimationPipeline,
    )
    import torch

    pipe = WiLoRHandPose3dEstimationPipeline(device=device, dtype=torch.float16)
    T, H, W, _ = frames_rgb.shape

    out = {
        "left_verts_cam": np.zeros((T, 778, 3), dtype=np.float32),
        "left_joints_cam": np.zeros((T, 21, 3), dtype=np.float32),
        "left_valid": np.zeros(T, dtype=bool),
        "right_verts_cam": np.zeros((T, 778, 3), dtype=np.float32),
        "right_joints_cam": np.zeros((T, 21, 3), dtype=np.float32),
        "right_valid": np.zeros(T, dtype=bool),
        "faces_right": np.asarray(pipe.mano.faces, dtype=np.int32) if hasattr(pipe, "mano") else np.zeros((0, 3), dtype=np.int32),
        "faces_left": np.asarray(pipe.mano.faces, dtype=np.int32)[:, [0, 2, 1]] if hasattr(pipe, "mano") else np.zeros((0, 3), dtype=np.int32),
    }

    for t in range(T):
        preds = pipe.predict(frames_rgb[t])
        for p in preds:
            is_right = bool(p.get("is_right", 1))
            prefix = "right" if is_right else "left"
            cam_t = np.asarray(p["wilor_preds"]["pred_cam_t_full"][0], dtype=np.float32)
            verts = np.asarray(p["wilor_preds"]["pred_vertices"][0], dtype=np.float32) + cam_t[None, :]
            joints = np.asarray(p["wilor_preds"]["pred_keypoints_3d"][0], dtype=np.float32) + cam_t[None, :]
            out[f"{prefix}_verts_cam"][t] = verts
            out[f"{prefix}_joints_cam"][t] = joints[:21]
            out[f"{prefix}_valid"][t] = True

    # Linearly interpolate short gaps (<= 5 frames) and apply Savitzky-Golay temporal smoothing
    for prefix in ("left", "right"):
        valid = out[f"{prefix}_valid"]
        idx = np.where(valid)[0]
        if idx.size >= 5:
            t_all = np.arange(idx[0], idx[-1] + 1)
            for key, dim2 in [(f"{prefix}_verts_cam", 778), (f"{prefix}_joints_cam", 21)]:
                arr = out[key]
                flat = arr[idx].reshape(idx.size, -1)
                interp_flat = np.vstack(
                    [np.interp(t_all, idx, flat[:, c]) for c in range(flat.shape[1])]
                ).T
                win = min(smooth_window, t_all.size if t_all.size % 2 == 1 else t_all.size - 1)
                if win >= 5:
                    interp_flat = savgol_filter(interp_flat, window_length=win, polyorder=2, axis=0)
                arr[t_all] = interp_flat.reshape(t_all.size, dim2, 3)
            valid[idx[0] : idx[-1] + 1] = True

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: 4D Hand Motion (HaWoR primary / WiLoR fallback)")
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--stage2_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--backend", type=str, default=None, choices=["hawor", "wilor"])
    parser.add_argument("--hawor_repo_dir", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    backend = args.backend or cfg.stage3_hand.backend
    hawor_dir = Path(args.hawor_repo_dir or cfg.stage3_hand.hawor_repo_dir)

    videos = list_videos(args.video_dir, num_shards=args.num_shards, shard_id=args.shard_id)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    def process(vid, row):
        s2_path = Path(args.stage2_dir) / f"{vid.stem}.npz"
        out_npz = out_root / f"{vid.stem}.npz"
        for required in (s2_path,):
            if not required.is_file():
                row.update(status="MISSING_INPUT", reason=str(required))
                return

        s2_arrays, s2_meta = load_stage_npz(s2_path)
        W = int(s2_meta["width"])
        frames_rgb, eff_fps, _ = read_video_frames(
            vid, target_fps=cfg.video.target_fps, max_long_side=cfg.video.max_long_side
        )

        left_masks = unpack_bool_masks(s2_arrays["left_masks_packed"], width=W)
        right_masks = unpack_bool_masks(s2_arrays["right_masks_packed"], width=W)
        valid_depth = unpack_bool_masks(s2_arrays["valid_depth_masks"], width=W)
        depth_maps = s2_arrays["depth_maps"].astype(np.float32)
        T_world_from_cam = s2_arrays["T_world_from_cam"].astype(np.float64)
        focal_px = float(np.median(s2_arrays["intrinsics_px"][:, 0, 0]))

        row.update(frames=len(frames_rgb), seconds=round(len(frames_rgb)/eff_fps, 3))
        if len(frames_rgb) < eff_fps:
            row["warning"] = "SHORT_CLIP"
            tqdm.write(f"[Stage 3] SHORT_CLIP {vid.name} ({len(frames_rgb)} frames)")
        if backend == "hawor":
            # Isolate HaWoR's filename-based caches, even after an interrupted run.
            with tempfile.TemporaryDirectory(prefix="nb3-hawor-") as scratch:
                tmp_mp4 = Path(scratch) / "clip.mp4"
                hand_cam = run_hawor_camera_space(
                    frames_rgb,
                    fps=eff_fps,
                    focal_px=focal_px,
                    hawor_repo_dir=hawor_dir,
                    tmp_video_path=tmp_mp4,
                    K_px_0=s2_arrays["intrinsics_px"][0],
                    left_masks_2d=left_masks,
                    right_masks_2d=right_masks,
                )
        else:
            hand_cam = run_wilor_fallback(
                frames_rgb,
                focal_px=focal_px,
                left_masks_2d=left_masks,
                right_masks_2d=right_masks,
                smooth_window=cfg.stage3_hand.smooth_window,
                device=args.device,
            )

        for side in ("left","right"):
            valid = hand_cam[side+"_valid"].astype(bool)
            for key in ("joints_cam","verts_cam"):
                values = hand_cam[side+"_"+key]
                valid &= np.isfinite(values).all((1,2))
            hand_cam[side+"_valid"] = valid
            for key in ("joints_cam","verts_cam"):
                hand_cam[side+"_"+key][~valid] = 0
        if not (hand_cam["left_valid"].any() or hand_cam["right_valid"].any()):
            raise NoValidHand("No finite 3D hand track")
        row["source"] = hand_cam.get("source", backend)
        diagnostics = {"left": {}, "right": {}}
        l_verts_w, l_joints_w = align_cam_hand_to_moge_table(
            hand_cam["left_verts_cam"],
            hand_cam["left_joints_cam"],
            hand_cam["left_valid"],
            left_masks,
            depth_maps,
            valid_depth,
            T_world_from_cam,
            intrinsics_px=s2_arrays["intrinsics_px"],
            faces=hand_cam.get("faces_left"),
            diagnostics=diagnostics["left"],
        )
        r_verts_w, r_joints_w = align_cam_hand_to_moge_table(
            hand_cam["right_verts_cam"],
            hand_cam["right_joints_cam"],
            hand_cam["right_valid"],
            right_masks,
            depth_maps,
            valid_depth,
            T_world_from_cam,
            intrinsics_px=s2_arrays["intrinsics_px"],
            faces=hand_cam.get("faces_right"),
            diagnostics=diagnostics["right"],
        )

        s3_meta = dict(s2_meta)
        s3_meta["hand_alignment"] = {}
        s3_meta["depth_columns"] = ["overlap", "arm_z_m", "mano_region_z_m", "mad_m", "shift_z_m", "shift_px"]
        for side, joints in (("left",l_joints_w), ("right",r_joints_w)):
            info = hand_summary(diagnostics[side], joints, hand_cam[f"{side}_valid"])
            s3_meta["hand_alignment"][side] = info
            tqdm.write(f"[HandDepth] {vid.stem} {side}: {info}")
        s3_meta["hand_backend"] = backend
        s3_meta["hand_source"] = row["source"]
        s3_meta["left_valid_frames"] = int(np.count_nonzero(hand_cam["left_valid"]))
        s3_meta["right_valid_frames"] = int(np.count_nonzero(hand_cam["right_valid"]))

        save_stage_npz(
            out_npz,
            arrays={
                "left_depth_stats": diagnostics["left"]["samples"],
                "right_depth_stats": diagnostics["right"]["samples"],
                "left_verts_world": l_verts_w.astype(np.float16),
                "left_joints_world": l_joints_w.astype(np.float32),
                "left_valid": hand_cam["left_valid"].astype(np.uint8),
                "right_verts_world": r_verts_w.astype(np.float16),
                "right_joints_world": r_joints_w.astype(np.float32),
                "right_valid": hand_cam["right_valid"].astype(np.uint8),
                "faces_right": hand_cam["faces_right"].astype(np.int32),
                "faces_left": hand_cam["faces_left"].astype(np.int32),
            },
            meta=s3_meta,
        )
        tqdm.write(
            f"[Stage 3] {vid.name}: aligned hands to z=0 table "
            f"(L={s3_meta['left_valid_frames']}f, R={s3_meta['right_valid_frames']}f)."
        )

    run_batch(videos, process, 3, args, out_root)


if __name__ == "__main__":
    main()
