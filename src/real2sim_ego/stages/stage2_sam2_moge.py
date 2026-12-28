"""Stage 2 (Notebook 2): SAM 2 bidirectional mask tracking + MoGe-2 Metric 3D & Table Plane (z=0).

Key design points:
1. Propagates SAM 2 BOTH forward AND backward (`reverse=True`) from Stage 1's contact frame so
   Frame 0 yields a clean, unoccluded 2D mask of the active object before any hand touches it.
2. Unloads SAM 2 (`del predictor; torch.cuda.empty_cache()`) before loading MoGe-2 so peak VRAM
   remains ~4 GB on a single Tesla T4.
3. Fits the table plane via RANSAC at Frame 0 (`z = 0`, `+Z` up) and stabilizes every subsequent
   frame `t` against the table plane, eliminating MoGe-2 single-image temporal depth flicker AND
   mild head-mounted camera tilt without heavy SLAM.
"""

from __future__ import annotations

import argparse
import gc
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Tuple
import cv2
import numpy as np
from tqdm import tqdm

from real2sim_ego.config import PipelineConfig, load_config
from real2sim_ego.io_schema import load_stage_npz, save_stage_npz
from real2sim_ego.utils.geometry3d import (
    fit_table_plane_ransac,
    stabilize_frame_to_table,
    transform_points,
)
from real2sim_ego.utils.video import dump_frames_to_jpeg_dir, list_videos, read_video_frames


def denormalize_moge_intrinsics(K_norm: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert MoGe-2 normalized `(3, 3)` intrinsics into pixel-space intrinsics `K_px`."""
    K_px = K_norm.astype(np.float64).copy()
    # If focal length is already > 10, it is already in pixels; otherwise normalized by W, H
    if K_px[0, 0] < 10.0:
        K_px[0, 0] *= float(width)
        K_px[0, 2] *= float(width)
        K_px[1, 1] *= float(height)
        K_px[1, 2] *= float(height)
    return K_px.astype(np.float32)


def run_sam2_bidirectional(
    frames_rgb: np.ndarray,
    s1_arrays: Dict[str, np.ndarray],
    s1_meta: Dict[str, object],
    model_id: str,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Track active object (`id=1`), left hand (`id=2`), right hand (`id=3`) across all frames."""
    import torch
    from sam2.sam2_video_predictor import SAM2VideoPredictor  # type: ignore

    T, H, W, _ = frames_rgb.shape
    obj_masks = np.zeros((T, H, W), dtype=bool)
    left_masks = np.zeros((T, H, W), dtype=bool)
    right_masks = np.zeros((T, H, W), dtype=bool)

    contact_t = int(s1_meta.get("contact_frame_idx", -1))
    if contact_t < 0:
        return obj_masks, left_masks, right_masks

    tmp_dir = Path(tempfile.mkdtemp(prefix="sam2_frames_"))
    try:
        dump_frames_to_jpeg_dir(frames_rgb, tmp_dir)
        dev = torch.device(device)
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(dev)
        predictor = SAM2VideoPredictor.from_pretrained(model_id, device=dev)
        predictor = predictor.to(dev).eval()

        amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
            # Pass 1: Forward propagation from prompt frames
            state_fwd = predictor.init_state(video_path=str(tmp_dir))
            _register_sam2_prompts(predictor, state_fwd, s1_arrays, s1_meta, device)
            for f_idx, obj_ids, mask_logits in predictor.propagate_in_video(
                state_fwd, start_frame_idx=0 if min(_valid_prompt_frames(s1_meta)) == 0 else contact_t, reverse=False
            ):
                _store_sam2_slice(f_idx, obj_ids, mask_logits, obj_masks, left_masks, right_masks)

            # Pass 2: Backward propagation from contact_t back to Frame 0 (clean unoccluded object!)
            if contact_t > 0:
                state_bwd = predictor.init_state(video_path=str(tmp_dir))
                _register_sam2_prompts(predictor, state_bwd, s1_arrays, s1_meta, device)
                for f_idx, obj_ids, mask_logits in predictor.propagate_in_video(
                    state_bwd, start_frame_idx=contact_t, reverse=True
                ):
                    _store_sam2_slice(f_idx, obj_ids, mask_logits, obj_masks, left_masks, right_masks)

        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return obj_masks, left_masks, right_masks


def _valid_prompt_frames(s1_meta: Dict[str, object]) -> list[int]:
    frames = [
        int(s1_meta.get("contact_frame_idx", -1)),
        int(s1_meta.get("left_init_frame_idx", -1)),
        int(s1_meta.get("right_init_frame_idx", -1)),
    ]
    valid = [f for f in frames if f >= 0]
    return valid if valid else [0]


def _register_sam2_prompts(
    predictor: object,
    state: object,
    s1_arrays: Dict[str, np.ndarray],
    s1_meta: Dict[str, object],
    device: str,
) -> None:
    import torch

    def _add_mask_or_box(frame_idx: int, obj_id: int, mask: np.ndarray, box: np.ndarray) -> None:
        if frame_idx < 0 or np.count_nonzero(mask) == 0:
            return
        if hasattr(predictor, "add_new_mask"):
            mask_t = torch.from_numpy(mask > 0).to(device=device)
            predictor.add_new_mask(state, frame_idx=frame_idx, obj_id=obj_id, mask=mask_t)
        else:
            box_t = torch.from_numpy(box.astype(np.float32)).to(device=device)
            predictor.add_new_points_or_box(state, frame_idx=frame_idx, obj_id=obj_id, box=box_t)

    _add_mask_or_box(
        int(s1_meta.get("contact_frame_idx", -1)),
        1,
        s1_arrays["contact_obj_mask"],
        s1_arrays["contact_obj_box_xyxy"],
    )
    _add_mask_or_box(
        int(s1_meta.get("left_init_frame_idx", -1)),
        2,
        s1_arrays["left_hand_mask_init"],
        s1_arrays["left_hand_box_xyxy"],
    )
    _add_mask_or_box(
        int(s1_meta.get("right_init_frame_idx", -1)),
        3,
        s1_arrays["right_hand_mask_init"],
        s1_arrays["right_hand_box_xyxy"],
    )


def _store_sam2_slice(
    f_idx: int,
    obj_ids: list[int],
    mask_logits: object,
    obj_masks: np.ndarray,
    left_masks: np.ndarray,
    right_masks: np.ndarray,
) -> None:
    for i, oid in enumerate(obj_ids):
        m = (mask_logits[i, 0] > 0.0).detach().cpu().numpy()
        if oid == 1:
            obj_masks[f_idx] = m
        elif oid == 2:
            left_masks[f_idx] = m
        elif oid == 3:
            right_masks[f_idx] = m


def load_moge2_model(model_id: str, device: str) -> object:
    import torch
    from moge.model.v2 import MoGeModel  # type: ignore

    candidates = [model_id, "Ruicheng/moge-2-vitl-normal", "microsoft/moge-2-vitl-normal"]
    last_err: Exception | None = None
    for cid in dict.fromkeys(candidates):
        try:
            model = MoGeModel.from_pretrained(cid).to(device).eval()
            if device.startswith("cuda") and torch.cuda.is_available():
                model = model.half()
            return model
        except Exception as exc:  # pragma: no cover - network/hub fallback
            last_err = exc
    raise RuntimeError(f"Failed to load MoGe-2 from {candidates}: {last_err}")


def run_moge2_and_anchor_table(
    frames_rgb: np.ndarray,
    obj_masks: np.ndarray,
    left_masks: np.ndarray,
    right_masks: np.ndarray,
    moge_model: object,
    cfg: PipelineConfig,
    device: str,
) -> Dict[str, np.ndarray]:
    """Infer MoGe-2 metric pointmaps and lock the table plane to `z = 0` across all frames."""
    import torch

    T, H, W, _ = frames_rgb.shape
    central_mask = np.zeros((H, W), dtype=bool)
    r = cfg.stage2_geometry.central_crop_ratio
    y0, y1 = int(H * (1.0 - r) * 0.5), int(H * (1.0 + r) * 0.5)
    x0, x1 = int(W * (1.0 - r) * 0.5), int(W * (1.0 + r) * 0.5)
    central_mask[y0:y1, x0:x1] = True

    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    depth_maps = np.zeros((T, H, W), dtype=np.float16)
    valid_depth_masks = np.zeros((T, H, W), dtype=bool)
    intrinsics_px = np.zeros((T, 3, 3), dtype=np.float32)
    T_world_from_cam = np.repeat(np.eye(4, dtype=np.float32)[None, ...], T, axis=0)

    obj_pts_world_0 = np.zeros((0, 3), dtype=np.float32)
    table_inliers_0 = np.zeros((H, W), dtype=bool)

    use_fp16 = device.startswith("cuda") and torch.cuda.is_available()
    tensor_dtype = torch.float16 if use_fp16 else torch.float32

    for t in range(T):
        img_t = (
            torch.from_numpy(frames_rgb[t].astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .to(device=device, dtype=tensor_dtype)
        )
        with torch.no_grad():
            out = moge_model.infer(img_t)

        pts_cam = out["points"].float().cpu().numpy()       # (H, W, 3) meters
        depth_m = out["depth"].float().cpu().numpy()        # (H, W) meters
        v_mask = out["mask"].bool().cpu().numpy()           # (H, W)
        K_norm = out["intrinsics"].float().cpu().numpy()    # (3, 3)
        nrm_cam = out["normal"].float().cpu().numpy() if "normal" in out and out["normal"] is not None else None

        fg_union = (obj_masks[t] | left_masks[t] | right_masks[t]).astype(np.uint8)
        fg_dilated = cv2.dilate(fg_union, dilate_kernel, iterations=1) > 0
        table_cand = v_mask & (~fg_dilated) & central_mask & np.isfinite(pts_cam).all(axis=-1)

        if t == 0:
            T_w_c, table_inliers_0 = fit_table_plane_ransac(
                pts_cam,
                valid_mask=table_cand,
                normals_cam=nrm_cam,
                dist_thresh=cfg.stage2_geometry.ransac_dist_thresh_m,
                num_iters=cfg.stage2_geometry.ransac_iters,
                normal_cos_thresh=cfg.stage2_geometry.normal_cos_thresh,
            )
            T_world_from_cam[0] = T_w_c.astype(np.float32)

            # Extract clean unoccluded Frame-0 object 3D point cloud in table world coords!
            obj_valid_0 = obj_masks[0] & v_mask & np.isfinite(pts_cam).all(axis=-1)
            if np.count_nonzero(obj_valid_0) > 0:
                pts_obj_cam = pts_cam[obj_valid_0]
                obj_pts_world_0 = transform_points(T_w_c, pts_obj_cam).astype(np.float32)
        else:
            # Anchor frame t's table pixels to z = 0; fallback to previous frame's transform if heavily occluded
            cand_t = table_cand & table_inliers_0
            if np.count_nonzero(cand_t) < 200:
                cand_t = table_cand
            try:
                T_w_c_t, _ = stabilize_frame_to_table(
                    pts_cam,
                    table_pixel_mask_t=cand_t,
                    dist_thresh=cfg.stage2_geometry.ransac_dist_thresh_m * 1.25,
                )
                T_world_from_cam[t] = T_w_c_t.astype(np.float32)
            except Exception:
                T_world_from_cam[t] = T_world_from_cam[t - 1]

        depth_maps[t] = np.clip(depth_m, 0.0, 20.0).astype(np.float16)
        valid_depth_masks[t] = v_mask
        intrinsics_px[t] = denormalize_moge_intrinsics(K_norm, width=W, height=H)

    return {
        "depth_maps": depth_maps,
        "valid_depth_masks": np.packbits(valid_depth_masks, axis=-1),
        "intrinsics_px": intrinsics_px,
        "T_world_from_cam": T_world_from_cam,
        "obj_pts_world_0": obj_pts_world_0,
        "table_inliers_0": table_inliers_0.astype(np.uint8),
        "obj_masks_packed": np.packbits(obj_masks, axis=-1),
        "left_masks_packed": np.packbits(left_masks, axis=-1),
        "right_masks_packed": np.packbits(right_masks, axis=-1),
    }


def unpack_bool_masks(packed: np.ndarray, width: int) -> np.ndarray:
    """Inverse of `np.packbits(masks, axis=-1)` back to `(..., H, W)` bool."""
    return np.unpackbits(packed, axis=-1)[..., :width].astype(bool)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: SAM 2 bidirectional masks + MoGe-2 Table Plane z=0")
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--stage1_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    videos = list_videos(args.video_dir, num_shards=args.num_shards, shard_id=args.shard_id)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Pass A: Run SAM 2 per video, then unload SAM 2 before loading MoGe-2 (or run per video cleanly)
    moge_model = None
    for vid in tqdm(videos, desc=f"Stage2 SAM2+MoGe2 (shard {args.shard_id})"):
        s1_path = Path(args.stage1_dir) / f"{vid.stem}.npz"
        out_npz = out_root / f"{vid.stem}.npz"
        if not s1_path.exists() or (out_npz.exists() and not args.overwrite):
            continue

        s1_arrays, s1_meta = load_stage_npz(s1_path)
        if not s1_meta.get("has_valid_contact", False):
            tqdm.write(f"[Stage 2] Skipping {vid.name} (flagged NO_CONTACT in Stage 1).")
            continue

        frames_rgb, eff_fps, _ = read_video_frames(
            vid, target_fps=cfg.video.target_fps, max_long_side=cfg.video.max_long_side
        )

        # Free MoGe-2 temporarily while running SAM 2 so single 16GB GPU never has two ViT-L loaded
        if moge_model is not None:
            import torch
            del moge_model
            moge_model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        obj_masks, left_masks, right_masks = run_sam2_bidirectional(
            frames_rgb,
            s1_arrays=s1_arrays,
            s1_meta=s1_meta,
            model_id=cfg.stage2_geometry.sam2_model_id,
            device=args.device,
        )

        # Fallback: if backward propagation lost tiny object at Frame 0, find earliest frame with >=50px
        first_valid_obj_t = 0
        if np.count_nonzero(obj_masks[0]) < 50:
            valid_ts = [t for t in range(frames_rgb.shape[0]) if np.count_nonzero(obj_masks[t]) >= 50]
            if valid_ts:
                first_valid_obj_t = valid_ts[0]
                obj_masks[0] = obj_masks[first_valid_obj_t]

        moge_model = load_moge2_model(cfg.stage2_geometry.moge_model_id, device=args.device)
        geom_arrays = run_moge2_and_anchor_table(
            frames_rgb=frames_rgb,
            obj_masks=obj_masks,
            left_masks=left_masks,
            right_masks=right_masks,
            moge_model=moge_model,
            cfg=cfg,
            device=args.device,
        )
        geom_arrays["contact_flags"] = s1_arrays["contact_flags"]

        s2_meta = dict(s1_meta)
        s2_meta["fps"] = eff_fps
        s2_meta["clean_asset_frame_idx"] = int(first_valid_obj_t)
        s2_meta["frame0_obj_point_count"] = int(geom_arrays["obj_pts_world_0"].shape[0])
        save_stage_npz(out_npz, arrays=geom_arrays, meta=s2_meta)
        tqdm.write(
            f"[Stage 2] {vid.name}: saved {s2_meta['frame0_obj_point_count']} clean frame-0 object 3D pts."
        )


if __name__ == "__main__":
    main()
