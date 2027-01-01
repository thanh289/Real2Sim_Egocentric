"""Stage 2. Optional P6.2 semantic tracking before geometry, or legacy single-object discovery."""
from __future__ import annotations

import argparse
import csv
import json
from real2sim_ego import multi_object as multi, hand_identity
from real2sim_ego.utils.ego_motion import camera_path, motion_seeds, rank_track
import gc
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple
import cv2
import numpy as np
from tqdm import tqdm
from real2sim_ego.batch import run_batch

from real2sim_ego.config import PipelineConfig, load_config
from real2sim_ego.io_schema import load_stage_npz, save_stage_npz
from real2sim_ego.utils.active_object_prompt import Frame0ObjectPrompt, discover_moved_object_prompt_frame0
from real2sim_ego.utils.geometry3d import (
    fit_table_plane_ransac,
    stabilize_frame_to_table,
    transform_points,
)
from real2sim_ego.utils.video import dump_frames_to_jpeg_dir, list_videos, read_video_frames


def denormalize_moge_intrinsics(K_norm: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert MoGe-2 normalized `(3, 3)` intrinsics into pixel-space intrinsics `K_px`."""
    K_px = K_norm.astype(np.float64).copy()
    if K_px[0, 0] < 10.0:
        K_px[0, 0] *= float(width)
        K_px[0, 2] *= float(width)
        K_px[1, 1] *= float(height)
        K_px[1, 2] *= float(height)
    return K_px.astype(np.float32)


def _free_torch_vram() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_sam2_hands_bidirectional(
    tmp_jpeg_dir: Path,
    num_frames: int,
    height: int,
    width: int,
    s1_arrays: Dict[str, np.ndarray],
    s1_meta: Dict[str, object],
    model_id: str,
    device: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Track left hand (`id=2`) and right hand (`id=3`) across all frames `0..T-1`."""
    import torch
    from sam2.sam2_video_predictor import SAM2VideoPredictor  # type: ignore

    left_masks = np.zeros((num_frames, height, width), dtype=bool)
    right_masks = np.zeros((num_frames, height, width), dtype=bool)

    l_idx = int(s1_meta.get("left_init_frame_idx", -1))
    r_idx = int(s1_meta.get("right_init_frame_idx", -1))
    has_l = l_idx >= 0 and np.count_nonzero(s1_arrays.get("left_hand_mask_init", 0)) > 0
    has_r = r_idx >= 0 and np.count_nonzero(s1_arrays.get("right_hand_mask_init", 0)) > 0
    if not has_l and not has_r:
        return left_masks, right_masks

    valid_hand_frames = ([l_idx] if has_l else []) + ([r_idx] if has_r else [])
    min_f = min(valid_hand_frames)
    max_f = max(valid_hand_frames)

    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(dev)
    predictor = SAM2VideoPredictor.from_pretrained(model_id, device=dev).to(dev).eval()

    def _register_hands(state: object) -> None:
        for f_i, oid, m_key, b_key, flag in [
            (l_idx, 2, "left_hand_mask_init", "left_hand_box_xyxy", has_l),
            (r_idx, 3, "right_hand_mask_init", "right_hand_box_xyxy", has_r),
        ]:
            if not flag:
                continue
            if hasattr(predictor, "add_new_mask"):
                mask_t = torch.from_numpy(s1_arrays[m_key] > 0).to(device=dev)
                predictor.add_new_mask(state, frame_idx=f_i, obj_id=oid, mask=mask_t)
            else:
                box_t = torch.from_numpy(s1_arrays[b_key].astype(np.float32)).to(device=dev)
                predictor.add_new_points_or_box(state, frame_idx=f_i, obj_id=oid, box=box_t)

    amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
            state_fwd = predictor.init_state(video_path=str(tmp_jpeg_dir))
            _register_hands(state_fwd)
            for f_idx, obj_ids, mask_logits in predictor.propagate_in_video(
                state_fwd, start_frame_idx=min_f, reverse=False
            ):
                for i, oid in enumerate(obj_ids):
                    m = (mask_logits[i, 0] > 0.0).detach().cpu().numpy()
                    if oid == 2:
                        left_masks[f_idx] = m
                    elif oid == 3:
                        right_masks[f_idx] = m

            if max_f > 0:
                del state_fwd
                state_bwd = predictor.init_state(video_path=str(tmp_jpeg_dir))
                _register_hands(state_bwd)
                for f_idx, obj_ids, mask_logits in predictor.propagate_in_video(
                    state_bwd, start_frame_idx=max_f, reverse=True
                ):
                    for i, oid in enumerate(obj_ids):
                        m = (mask_logits[i, 0] > 0.0).detach().cpu().numpy()
                        if oid == 2 and not np.any(left_masks[f_idx]):
                            left_masks[f_idx] = m
                        elif oid == 3 and not np.any(right_masks[f_idx]):
                            right_masks[f_idx] = m
    finally:
        del predictor
        _free_torch_vram()

    return left_masks, right_masks


def run_sam2_single_object_from_frame0(
    tmp_jpeg_dir: Path,
    num_frames: int,
    height: int,
    width: int,
    prompt: Frame0ObjectPrompt,
    model_id: str,
    device: str,
    anchor=0,
    predictor=None,
) -> np.ndarray:
    """Track from a proposal at its source frame in both temporal directions."""
    import torch
    from sam2.sam2_video_predictor import SAM2VideoPredictor  # type: ignore

    obj_masks = np.zeros((num_frames, height, width), dtype=bool)
    if prompt.pos_points_xy.shape[0] == 0:
        return obj_masks

    pts_all = np.concatenate([prompt.pos_points_xy, prompt.neg_points_xy], axis=0).astype(np.float32)
    lbl_all = np.concatenate(
        [
            np.ones((prompt.pos_points_xy.shape[0],), dtype=np.int32),
            np.zeros((prompt.neg_points_xy.shape[0],), dtype=np.int32),
        ],
        axis=0,
    )

    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(dev)
    if predictor is None:
        predictor = SAM2VideoPredictor.from_pretrained(model_id, device=dev).to(dev).eval()
    amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
            state = predictor.init_state(video_path=str(tmp_jpeg_dir))
            pts_t = torch.tensor(pts_all, dtype=torch.float32, device=dev)
            lbl_t = torch.tensor(lbl_all, dtype=torch.int32, device=dev)

            # First prompt with pure points + negative neighbor clicks so SAM 2 splits touching fruits cleanly
            _, _, init_logits = predictor.add_new_points_or_box(
                state,
                frame_idx=anchor,
                obj_id=1,
                points=pts_t,
                labels=lbl_t,
            )
            m0 = (init_logits[0, 0] > 0.0).detach().cpu().numpy()
            m0_area = int(np.count_nonzero(m0))

            if prompt.box_xyxy is not None:
                bx1, by1, bx2, by2 = prompt.box_xyxy
                box_area = max(1.0, float((bx2 - bx1) * (by2 - by1)))
                # Guardrail: if pure-point prompt leaked onto the desk (> 24k px & > 3.8x candidate box)
                # OR grabbed only a tiny inner crease (< 45 px inside a large box like an open cardboard box),
                # re-anchor with `box + points`!
                leaked_onto_table = (m0_area > 24000) and (m0_area > 3.8 * box_area)
                under_segmented_part = (m0_area < 45) or (box_area >= 1800.0 and m0_area < 0.14 * box_area)
                if leaked_onto_table or under_segmented_part:
                    predictor.reset_state(state)
                    box_t = torch.tensor(prompt.box_xyxy, dtype=torch.float32, device=dev)
                    predictor.add_new_points_or_box(
                        state,
                        frame_idx=anchor,
                        obj_id=1,
                        points=pts_t,
                        labels=lbl_t,
                        box=box_t,
                    )

            for reverse in ([False, True] if anchor else [False]):
                for f_idx, obj_ids, mask_logits in predictor.propagate_in_video(
                    state, start_frame_idx=anchor, reverse=reverse
                ):
                    for i, oid in enumerate(obj_ids):
                        if oid == 1:
                            obj_masks[f_idx] = (mask_logits[i, 0] > 0.0).detach().cpu().numpy()
    finally:
        del predictor
        _free_torch_vram()

    return obj_masks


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
        except Exception as exc:  # pragma: no cover
            last_err = exc
    raise RuntimeError(f"Failed to load MoGe-2 from {candidates}: {last_err}")


def run_moge2_table_and_elevation(
    frames_rgb: np.ndarray,
    left_masks: np.ndarray,
    right_masks: np.ndarray,
    moge_model: object,
    cfg: PipelineConfig,
    device: str,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Infer MoGe-2 metric pointmaps, lock the table plane to `z = 0` across all frames, and return
    `(geom_dict, pts_world_0 [H, W, 3], z_world_maps [T, H, W])` for 3D moved-object discovery!
    """
    import torch

    T, H, W, _ = frames_rgb.shape
    central_mask = np.zeros((H, W), dtype=bool)
    r = cfg.stage2_geometry.central_crop_ratio
    y0, y1 = int(H * (1.0 - r) * 0.5), int(H * (1.0 + r) * 0.5)
    x0, x1 = int(W * (1.0 - r) * 0.5), int(W * (1.0 + r) * 0.5)
    central_mask[y0:y1, x0:x1] = True

    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))

    depth_maps = np.zeros((T, H, W), dtype=np.float16)
    valid_depth_masks = np.zeros((T, H, W), dtype=bool)
    intrinsics_px = np.zeros((T, 3, 3), dtype=np.float32)
    T_world_from_cam = np.repeat(np.eye(4, dtype=np.float32)[None, ...], T, axis=0)
    table_inliers_0 = np.zeros((H, W), dtype=bool)

    pts_world_0 = np.zeros((H, W, 3), dtype=np.float32)
    z_world_maps = np.zeros((T, H, W), dtype=np.float32)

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

        hands_u8 = (left_masks[t] | right_masks[t]).astype(np.uint8)
        hands_dilated = cv2.dilate(hands_u8, dilate_kernel, iterations=1) > 0
        finite_m = v_mask & np.isfinite(pts_cam).all(axis=-1)
        table_cand = finite_m & (~hands_dilated) & central_mask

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
        else:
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

        # Transform valid 3D camera points into `z = 0` table world space
        R_wc = T_world_from_cam[t][:3, :3]
        p_wc = T_world_from_cam[t][:3, 3]
        pts_safe = np.nan_to_num(pts_cam, nan=0.0)
        if t == 0:
            pw0 = pts_safe @ R_wc.T + p_wc[None, None, :]
            pw0[~finite_m] = 0.0
            pts_world_0 = pw0.astype(np.float32)
            z_world_maps[0] = pts_world_0[..., 2]
        else:
            zt = (
                pts_safe[..., 0] * R_wc[2, 0]
                + pts_safe[..., 1] * R_wc[2, 1]
                + pts_safe[..., 2] * R_wc[2, 2]
                + p_wc[2]
            )
            zt[~finite_m] = 0.0
            z_world_maps[t] = zt.astype(np.float32)

        depth_maps[t] = np.clip(depth_m, 0.0, 20.0).astype(np.float16)
        valid_depth_masks[t] = finite_m
        intrinsics_px[t] = denormalize_moge_intrinsics(K_norm, width=W, height=H)

    geom = {
        "depth_maps": depth_maps,
        "valid_depth_masks_bool": valid_depth_masks,
        "intrinsics_px": intrinsics_px,
        "T_world_from_cam": T_world_from_cam,
        "table_inliers_0": table_inliers_0.astype(np.uint8),
    }
    return geom, pts_world_0, z_world_maps


def compute_instance_contact_flags(
    obj_masks: np.ndarray,
    left_masks: np.ndarray,
    right_masks: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Compute per-frame binary contact flags `(T,)` strictly between the single tracked object and hands."""
    T = obj_masks.shape[0]
    flags = np.zeros(T, dtype=np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    best_t = 0
    best_overlap = -1
    for t in range(T):
        if not np.any(obj_masks[t]):
            continue
        obj_dil = cv2.dilate(obj_masks[t].astype(np.uint8), k, iterations=1) > 0
        ov = int(np.count_nonzero(obj_dil & (left_masks[t] | right_masks[t])))
        if ov >= 12:
            flags[t] = 1
            if ov > best_overlap:
                best_overlap = ov
                best_t = t
    return flags, best_t


def unpack_bool_masks(packed: np.ndarray, width: int) -> np.ndarray:
    """Inverse of `np.packbits(masks, axis=-1)` back to `(..., H, W)` bool."""
    return np.unpackbits(packed, axis=-1)[..., :width].astype(bool)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Single-Instance SAM 2 + MoGe-2 Table Plane z=0")
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--stage1_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--semantics", type=Path, help="NB0b ZIP or directory containing semantic_report.json")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--masks_only", action="store_true",
                        help="Produce semantic audits only. Defer all depth to NB2c.")
    args = parser.parse_args()
    if args.masks_only and not args.semantics:
        parser.error("--masks_only requires --semantics")

    cfg = load_config(args.config)
    videos = list_videos(args.video_dir, num_shards=args.num_shards, shard_id=args.shard_id)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    scenes = multi.Scenes(args.semantics) if args.semantics else None
    audit = out_root/"audit"
    if scenes:
        audit.mkdir(exist_ok=True)
        manifest_path = Path(args.video_dir).parent/"targets.csv"
        with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
            manifest = {Path(r["file"]).name: r for r in csv.DictReader(stream)}
    # Prevent stale rigid outputs from being picked up after a new run returns
    # only 2D masks. Each shard owns a separate marker.
    marker = out_root/f"inputs_shard{args.shard_id}.json"
    inputs = dict(mode="6.2.1" if scenes else "baseline", stage1=str(Path(args.stage1_dir).resolve()),
                  videos=[str(v.resolve()) for v in videos], config=str(cfg),
                  results=[scenes.index.get(v.name, {}).get("result_id") for v in videos] if scenes else [])
    if args.masks_only:
        inputs["mode"] = "audit_only"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf8")) != inputs:
            raise ValueError("Stage 2 inputs changed. Choose a fresh OUT_DIR.")
    elif scenes and any((out_root/(v.stem+".npz")).exists() for v in videos):
        raise ValueError("Found older Stage 2 outputs. Choose a fresh OUT_DIR.")
    marker.write_text(json.dumps(inputs), encoding="utf8")

    def process(vid, row):
        if args.masks_only and not args.overwrite:
            previous = audit/(vid.stem+".npz")
            if previous.is_file() and all((audit/(vid.stem+ext)).exists() for ext in (".jpg",".json")):
                with np.load(previous, allow_pickle=False) as saved:
                    info = json.loads(str(saved["__meta_json__"].item()))
                if info["semantic_result_id"] == scenes.index.get(vid.name, {}).get("result_id"):
                    row.update(status="RESUMED", supported=info["supported"], primary=info["primary"])
                    return
        s1_path = Path(args.stage1_dir) / f"{vid.stem}.npz"
        out_npz = out_root / f"{vid.stem}.npz"
        for required in (s1_path,):
            if not required.is_file():
                row.update(status="MISSING_INPUT", reason=str(required))
                return

        s1_arrays, s1_meta = load_stage_npz(s1_path)
        has_any_hand = (
            int(s1_meta.get("left_init_frame_idx", -1)) >= 0
            or int(s1_meta.get("right_init_frame_idx", -1)) >= 0
        )
        if not has_any_hand and not s1_meta.get("has_valid_contact", False):
            tqdm.write(f"[Stage 2] Skipping {vid.name} (no hands detected in Stage 1).")
            row.update(status="NO_VALID_HAND", reason="No Stage 1 detection")
            return

        frames_rgb, eff_fps, indices = read_video_frames(
            vid, target_fps=cfg.video.target_fps, max_long_side=cfg.video.max_long_side
        )
        T, H, W, _ = frames_rgb.shape

        if scenes:
            if (s1_meta["video_name"] != vid.stem or not np.array_equal(indices, s1_arrays["orig_frame_indices"])
                    or (H,W) != (s1_meta["height"], s1_meta["width"])):
                raise ValueError("NB1 video dimensions or frame indices mismatch")
            if vid.name not in manifest:
                raise ValueError("Video missing from targets.csv")
            try:
                data = scenes.load(vid, manifest[vid.name])
            except FileNotFoundError as exc:
                row.update(status="MISSING_INPUT", reason=str(exc))
                return
            plans, target = multi.proposals(data, indices, (H,W))
        tmp_dir = Path(tempfile.mkdtemp(prefix="sam2_frames_"))
        try:
            dump_frames_to_jpeg_dir(frames_rgb, tmp_dir)

            # 1. Track Left & Right Hands across 0..T-1 via SAM 2, then free VRAM
            def propagate(arrays, meta):
                return run_sam2_hands_bidirectional(
                    tmp_jpeg_dir=tmp_dir, num_frames=T, height=H, width=W,
                    s1_arrays=arrays, s1_meta=meta, model_id=cfg.stage2_geometry.sam2_model_id,
                    device=args.device)

            if scenes:
                hands, hand_report = hand_identity.recover(s1_arrays, s1_meta, target, propagate)
                left_masks, right_masks = hands
                row.update(hand_attempts=len(hand_report["attempts"]), suppressed=hand_report["suppressed"])
                multi.add_contact_prompts(plans, s1_arrays, hands, indices, target, frames_rgb)
            else:
                left_masks, right_masks = propagate(s1_arrays, s1_meta)

            from sam2.sam2_video_predictor import SAM2VideoPredictor
            if scenes:
                hands = left_masks, right_masks
                if any(p["prompts"] for p in plans):
                    predictor = SAM2VideoPredictor.from_pretrained(
                        cfg.stage2_geometry.sam2_model_id, device=args.device).to(args.device).eval()
                    try:
                        tracks = multi.sam_tracks(predictor, tmp_dir, args.device, (T,H,W), plans)
                        try:
                            extra, report = multi.evaluate(plans, tracks, hands, target, indices)
                        finally:
                            tracks.close()
                    finally:
                        del predictor
                        _free_torch_vram()
                else:
                    extra, report = multi.evaluate(plans, (), hands, target, indices)
                report.update(hand_tracking=hand_report, video=vid.name, semantic_result_id=data["result_id"], action=data["scene"]["action"],
                              support_hint=data["scene"].get("support","uncertain"),
                              height=H, width=W, fps=eff_fps)
                row.update(semantic_primary=report["semantic_primary"], primary=report["primary"], supported=report["supported"],
                           tracked=len(report["instance_ids"]))
                # Preserve all 2D results independently of the legacy table/rigid pipeline.
                seeds = {k: v for k, v in s1_arrays.items() if k.startswith(("hand_seed_", "hand_sample"))}
                save_stage_npz(audit/(vid.stem+".npz"), dict(extra, **seeds,
                               left_masks_packed=np.packbits(left_masks, axis=-1),
                               right_masks_packed=np.packbits(right_masks, axis=-1)), report)
                multi.audit_image(audit/(vid.stem+".jpg"), frames_rgb, hands, extra, report)
                report["preview"] = multi.audit_video(audit/(vid.stem+".mp4"), frames_rgb, hands,
                                                       extra, report, eff_fps)
                (audit/(vid.stem+".json")).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
                if args.masks_only or not report["primary"]:
                    row["status"] = "MASKS_ONLY" if report["supported"] else "NO_SUPPORTED_TRACK"
                    return
                obj_masks = multi.unpack(extra, report, report["primary"], W)
                primary_index = report["instance_ids"].index(report["primary"])
                hand_contact = extra["instance_hand_near"][primary_index]
                camera_exclusion = obj_masks.copy()
                for key in report["supported"]:
                    if key != report["primary"]:
                        camera_exclusion |= multi.unpack(extra, report, key, W)

            # 2. Run MoGe-2 across 0..T-1 to lock z=0 table plane & obtain 3D tabletop height maps, then free VRAM
            moge_model = load_moge2_model(cfg.stage2_geometry.moge_model_id, device=args.device)
            try:
                geom, pts_world_0, z_world_maps = run_moge2_table_and_elevation(
                    frames_rgb=frames_rgb,
                    left_masks=left_masks,
                    right_masks=right_masks,
                    moge_model=moge_model,
                    cfg=cfg,
                    device=args.device,
                )
            finally:
                del moge_model
                _free_torch_vram()

            plane_poses = geom["T_world_from_cam"].copy()
            camera_path(frames_rgb, left_masks | right_masks, geom, plane_poses)
            if not scenes:
                # 3. Discover the single moved 3D tabletop object at unoccluded Frame 0!
                prompt = discover_moved_object_prompt_frame0(
                    frames_rgb=frames_rgb,
                    left_hand_masks=left_masks,
                    right_hand_masks=right_masks,
                    table_inliers_0=geom["table_inliers_0"],
                    pts_world_0=pts_world_0,
                    z_world_maps=z_world_maps,
                    fallback_contact_mask=None,
                )

                proposals = [(0, prompt)]
                for _, t, x, y, box, neg, pixels in motion_seeds(
                        frames_rgb, left_masks, right_masks, z_world_maps, geom, details=True):
                    component = np.zeros((H,W), np.uint8)
                    component[pixels] = 1
                    component = cv2.dilate(component, np.ones((3,3),np.uint8))
                    proposals.append((t, Frame0ObjectPrompt(
                        np.array([[x,y]], np.float32), np.asarray(neg, np.float32).reshape(-1,2),
                        np.array(box,np.float32), component.astype(bool), component.astype(np.float32))))
                predictor = SAM2VideoPredictor.from_pretrained(
                    cfg.stage2_geometry.sam2_model_id, device=args.device).to(args.device).eval()
                scores = []
                best = -1.
                try:
                    for anchor, candidate in proposals:
                        raw = run_sam2_single_object_from_frame0(
                            tmp_dir, T, H, W, candidate, cfg.stage2_geometry.sam2_model_id,
                            args.device, anchor, predictor)
                        masks = raw & ~(left_masks | right_masks)
                        score, touches = rank_track(masks, left_masks, right_masks, geom)
                        scores.append(round(score, 6))
                        if score > best:
                            best, obj_masks, hand_contact = score, masks, touches
                            selected = len(scores)-1
                finally:
                    del predictor
                    _free_torch_vram()
                camera_exclusion = obj_masks
            refined = dict(geom)
            camera_path(frames_rgb, left_masks | right_masks | camera_exclusion, refined, plane_poses)
            # A large occluder may leave too few static landmarks. Keep the more complete path.
            improved = np.count_nonzero(refined["camera_inliers"]) >= np.count_nonzero(geom["camera_inliers"])
            if improved and np.any(geom["camera_inliers"]):
                prev_err = np.nanmedian(geom["camera_error_px"])
                improved = np.nanmedian(refined["camera_error_px"]) <= prev_err + .5
            if improved:
                geom = refined
            ok = geom["camera_inliers"] > 0
            camera_quality = dict(method="static_pnp_v2", second_pass=bool(improved),
                success_ratio=float(ok.sum()/max(1,T-1)),
                median_error_px=float(np.median(geom["camera_error_px"][ok])) if ok.any() else None,
                median_inlier_ratio=float(np.median(geom["camera_ratio"][ok])) if ok.any() else None)
            tqdm.write(f"[Camera] {vid.stem}: {camera_quality}")
            if not scenes:
                tqdm.write(f"[P0] {vid.name} scores={scores} selected={selected} "
                           f"PnP={np.count_nonzero(geom['camera_inliers'])}/{T-1}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        valid_depth_masks: np.ndarray = geom.pop("valid_depth_masks_bool")
        first_valid_obj_t = 0
        if np.count_nonzero(obj_masks[0] & valid_depth_masks[0]) < 25:
            valid_ts = [t for t in range(T) if np.count_nonzero(obj_masks[t] & valid_depth_masks[t]) >= 25]
            if valid_ts:
                first_valid_obj_t = valid_ts[0]

        obj_valid_0 = obj_masks[0] & valid_depth_masks[0]
        if np.count_nonzero(obj_valid_0) >= 15:
            obj_pts_world_0 = pts_world_0[obj_valid_0].astype(np.float32)
        else:
            obj_pts_world_0 = np.zeros((0, 3), dtype=np.float32)

        contact_flags, instance_contact_t = compute_instance_contact_flags(obj_masks, left_masks, right_masks)

        geom_arrays = {
            "camera_inliers": geom["camera_inliers"],
            "camera_error_px": geom["camera_error_px"],
            "camera_ratio": geom["camera_ratio"],
            "hand_contact": hand_contact.astype(np.uint8),
            "depth_maps": geom["depth_maps"],
            "valid_depth_masks": np.packbits(valid_depth_masks, axis=-1),
            "intrinsics_px": geom["intrinsics_px"],
            "T_world_from_cam": geom["T_world_from_cam"],
            "obj_pts_world_0": obj_pts_world_0,
            "table_inliers_0": geom["table_inliers_0"],
            "obj_masks_packed": np.packbits(obj_masks, axis=-1),
            "left_masks_packed": np.packbits(left_masks, axis=-1),
            "right_masks_packed": np.packbits(right_masks, axis=-1),
            "contact_flags": contact_flags,
        }

        s2_meta = dict(s1_meta)
        if scenes:
            chosen = hand_report["attempts"][hand_report["selected"]]
            seeds = chosen["seeds"][::-1] if chosen["swap_suspected"] else chosen["seeds"]
            for side, seed, count in zip(hand_identity.SIDES, seeds, hand_report["final_visible"]):
                s2_meta[side+"_init_frame_idx"] = seed if count else -1
        s2_meta["camera_method"] = "static_pnp_v2"
        s2_meta["camera_quality"] = camera_quality
        if scenes:
            geom_arrays.update(extra)
            s2_meta["multi_object"] = report
        else:
            s2_meta["object_candidates"] = [
                dict(frame=int(t), xy=p.pos_points_xy.tolist(), score=score,
                     negative=p.neg_points_xy.tolist(), box=p.box_xyxy.tolist() if p.box_xyxy is not None else None)
                for (t,p), score in zip(proposals, scores)]
            s2_meta["selected_candidate"] = selected
        s2_meta["fps"] = eff_fps
        s2_meta["clean_asset_frame_idx"] = int(first_valid_obj_t)
        s2_meta["contact_frame_idx"] = int(instance_contact_t)
        s2_meta["frame0_obj_point_count"] = int(obj_pts_world_0.shape[0])
        if not scenes:
            s2_meta["frame0_prompt_pos_xy"] = prompt.pos_points_xy.round(1).tolist()
            s2_meta["frame0_prompt_neg_xy"] = prompt.neg_points_xy.round(1).tolist()
            s2_meta["frame0_prompt_peak"] = round(float(prompt.score_map_0.max()), 4)
        save_stage_npz(out_npz, arrays=geom_arrays, meta=s2_meta)
        tqdm.write(f"[Stage 2] {vid.name}: {s2_meta['frame0_obj_point_count']} frame-0 points")

    def can_resume(vid, path):
        with np.load(path, allow_pickle=False) as f:
            old = json.loads(str(f["__meta_json__"])).get("multi_object")
        if not scenes:
            return old is None
        return (old is not None and old["semantic_result_id"] == scenes.index.get(vid.name, {}).get("result_id")
                and all((audit/(vid.stem+ext)).is_file() for ext in (".json", ".jpg", ".npz")))

    run_batch(videos, process, 2, args, out_root, can_resume=can_resume)


if __name__ == "__main__":
    main()
