"""Stage 4 (Notebook 4a): Tabletop Object Asset Construction + 6DoF Tracking + PyTorch Anti-Penetration.

Combines:
1. Clean Frame-0 3D asset creation (`box`, `cylinder`, or `2.5D extruded mesh` + `CoACD`) with
   `min_collision_thickness_m >= 8mm` so thin/flat parts (lids, keyboards, brackets) never tunnel.
2. 6DoF rigid object trajectory estimation across video via optional `SpaTrackerV2` or
   pyramidal Lucas-Kanade optical flow lifted through stabilized `MoGe-2` depth (`flow_moge` default),
   solved per-frame with outlier-robust `kabsch_ransac_se3` + quaternion SLERP gap filling.
3. Fast PyTorch (~150 Adam steps, ~1-2s/clip) joint Hand-Object-Table refinement enforcing:
   - Zero table penetration (`z >= 0` for all hand joints/vertices and object bottom corners).
   - Zero hand-inside-object penetration (primitive or convex-component SDF).
   - Fingertip-to-surface contact attraction during active contact / object lift frames.
   - Second-order acceleration smoothness.
"""

from __future__ import annotations

import argparse
from real2sim_ego.utils.tracking_quality import assess, silhouette_iou, prefer_spa
from real2sim_ego.utils.hand_skin import skin_arrays
from real2sim_ego.utils.interaction import classify
from real2sim_ego.utils.transport import classify_events, hand_name, select_hands
from real2sim_ego.utils.placement import segment, settle, report
from real2sim_ego.utils.grasp import surface, stabilize, refine
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm
from real2sim_ego.batch import run_batch

from real2sim_ego.config import PipelineConfig, load_config
from real2sim_ego.io_schema import load_stage_npz, save_stage_npz
from real2sim_ego.stages.stage2_sam2_moge import unpack_bool_masks
from real2sim_ego.utils.geometry3d import (
    kabsch_ransac_se3,
    rotmat_to_quat_wxyz,
    transform_points,
)
from real2sim_ego.utils.mesh_ops import ObjectAssetSpec, build_tabletop_object_asset
from real2sim_ego.utils.video import list_videos, read_video_frames


FINGERTIP_INDICES = [4, 8, 12, 16, 20]  # MANO thumb, index, middle, ring, pinky tips


def backproject_pixels_to_world(
    uv_px: np.ndarray,
    depth_map: np.ndarray,
    valid_depth_mask: np.ndarray,
    K_px: np.ndarray,
    T_world_from_cam: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Lift `(N, 2)` pixel coordinates `(u, v)` to `z = 0` table world coordinates."""
    H, W = depth_map.shape
    u = np.rint(uv_px[:, 0]).astype(np.int32)
    v = np.rint(uv_px[:, 1]).astype(np.int32)
    in_bounds = (u >= 0) & (u < W) & (v >= 0) & (v < H)

    u_safe = np.clip(u, 0, W - 1)
    v_safe = np.clip(v, 0, H - 1)
    z = depth_map[v_safe, u_safe].astype(np.float64)
    ok = in_bounds & valid_depth_mask[v_safe, u_safe] & (z > 0.05) & np.isfinite(z)

    fx, fy = float(K_px[0, 0]), float(K_px[1, 1])
    cx, cy = float(K_px[0, 2]), float(K_px[1, 2])
    x_cam = (uv_px[:, 0] - cx) * z / max(fx, 1e-6)
    y_cam = (uv_px[:, 1] - cy) * z / max(fy, 1e-6)
    pts_cam = np.stack([x_cam, y_cam, z], axis=-1)
    pts_world = transform_points(T_world_from_cam, pts_cam)
    return pts_world, ok


def sample_seed_pixels_in_mask(
    obj_mask_0: np.ndarray,
    valid_depth_0: np.ndarray,
    max_points: int = 256,
) -> np.ndarray:
    """Uniformly sample up to `max_points` interior `(u, v)` pixels inside the clean Frame-0 object mask."""
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    inner = (cv2.erode(obj_mask_0.astype(np.uint8), erode_k, iterations=1) > 0) & valid_depth_0
    if np.count_nonzero(inner) < 16:
        inner = obj_mask_0 & valid_depth_0
    ys, xs = np.where(inner)
    if xs.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    pts_uv = np.stack([xs, ys], axis=-1).astype(np.float32)
    if pts_uv.shape[0] > max_points:
        step = np.linspace(0, pts_uv.shape[0] - 1, max_points, dtype=int)
        pts_uv = pts_uv[step]
    return pts_uv


def track_points_2d_spatracker_or_flow(
    frames_rgb: np.ndarray,
    seed_uv_0: np.ndarray,
    obj_masks: np.ndarray,
    hand_union_masks: np.ndarray,
    backend: str,
    model_id: str,
    device: str,
    diagnostics=None, rgbd=None, allow_fallback=True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Track `N` seed pixels across `T` frames, returning `(tracks_uv [T, N, 2], vis_mask [T, N])`."""
    T = frames_rgb.shape[0]
    N = seed_uv_0.shape[0]
    if diagnostics is None:
        diagnostics = {}
    diagnostics["tracker"] = "none"
    if N == 0:
        return np.zeros((T, 0, 2), dtype=np.float32), np.zeros((T, 0), dtype=bool)

    if backend == "spatracker_v2":
        try:
            from real2sim_ego.utils.spa_memory import run_profiles
            out = run_profiles(_run_spatracker_v2_2d,frames_rgb,seed_uv_0,obj_masks,
                               hand_union_masks,model_id,device,rgbd,diagnostics)
            diagnostics["tracker"] = backend
            return out
        except Exception as exc:
            if not allow_fallback:
                raise
            import traceback
            traceback.print_exc(limit=10)
            print(f"[Stage 4] SpaTrackerV2 unavailable ({type(exc).__name__}: {exc}); falling back to `flow_moge` 3D point tracker.")

    diagnostics["tracker"] = "flow_moge"
    return _run_lk_flow_tracker(frames_rgb, seed_uv_0, obj_masks, hand_union_masks)


def _run_spatracker_v2_2d(
    frames_rgb: np.ndarray,
    seed_uv_0: np.ndarray,
    obj_masks: np.ndarray,
    hand_union_masks: np.ndarray,
    model_id: str,
    device: str,
    rgbd, profile,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run `Yuxihenry/SpatialTrackerV2-Offline` on `(T, H, W, 3)` video with Frame-0 seed queries."""
    import torch

    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[3] / "third_party" / "SpaTrackerV2"
    if root.is_dir() and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from real2sim_ego.utils.spa_compat import load_predictor
    Predictor = load_predictor()

    # Upstream Predictor.to mutates the module and does not return self.
    # Its stream code uses .cuda() internally, so select the shard's GPU.
    with torch.cuda.device(device), torch.no_grad():
        model = Predictor.from_pretrained(model_id)
        from real2sim_ego.utils.spa_memory import resize_rgbd
        frames_rgb, seed_uv_0, rgbd, ratio, offset = resize_rgbd(
            frames_rgb, seed_uv_0, rgbd, profile["long_side"])
        if hasattr(model,"spatrack"):
            core = model.spatrack
            core.resolution = min(core.resolution,profile["resolution"])
            core.track_num = min(core.track_num,2*profile["queries"])
            if profile["window"] and model.S_wind>profile["window"]:
                model.S_wind = profile["window"]
                model.overlap = min(model.overlap,model.S_wind//2)
            profile.update(actual_window=model.S_wind,internal_size=core.resolution)
        model.eval()
        model.to(device)
        video = torch.from_numpy(np.ascontiguousarray(frames_rgb)).permute(0,3,1,2).float()
        queries = np.column_stack((np.zeros(len(seed_uv_0)),seed_uv_0)).astype(np.float32)
        depth, intrinsics, poses, valid = rgbd
        valid = valid & np.isfinite(depth) & (depth>0)
        if not valid.any():
            raise ValueError("No usable RGB-D measurements")
        filled = np.where(valid,depth,np.median(depth[valid])).astype(np.float32)
        precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        mixed = profile["amp"] and torch.cuda.is_available()
        profile["precision"] = str(precision) if mixed else "float32"
        with torch.autocast("cuda", dtype=precision, enabled=mixed):
            pred = model(video, queries=queries, depth=filled, intrs=intrinsics,
                         extrs=poses, unc_metric=valid, fps=1, full_point=False,
                         query_no_BA=True, fixed_cam=False, stage=1, iters_track=4,
                         support_frame=len(video)-1, replace_ratio=.2)
        tracks = pred[5][...,:2].float().cpu().numpy()
        tracks = (tracks-offset)/ratio
        scores = pred[6].reshape(len(video),len(queries)).float().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite SpaTracker visibility")
        vis = scores > .5
        if tracks.shape != (*vis.shape,2) or not np.isfinite(tracks).all():
            raise ValueError("Invalid SpaTrackerV2 tracks")

    # Reject points currently occluded by hand mask or outside dilated SAM 2 object mask
    H, W = obj_masks.shape[1:]
    for t in range(frames_rgb.shape[0]):
        u = np.clip(np.rint(tracks[t, :, 0]).astype(int), 0, W - 1)
        v = np.clip(np.rint(tracks[t, :, 1]).astype(int), 0, H - 1)
        inside = ((tracks[t,:,0]>=0) & (tracks[t,:,0]<W) &
                  (tracks[t,:,1]>=0) & (tracks[t,:,1]<H))
        vis[t] = vis[t] & inside & obj_masks[t, v, u] & (~hand_union_masks[t, v, u])
    if len(vis)>1 and not vis[1:].any():
        raise ValueError("SpaTracker returned no visible tracks")
    return tracks, vis


def _run_lk_flow_tracker(
    frames_rgb: np.ndarray,
    seed_uv_0: np.ndarray,
    obj_masks: np.ndarray,
    hand_union_masks: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Forward-backward pyramidal Lucas-Kanade tracker masked by SAM 2 object & hand masks."""
    T, H, W, _ = frames_rgb.shape
    N = seed_uv_0.shape[0]
    tracks = np.zeros((T, N, 2), dtype=np.float32)
    vis = np.zeros((T, N), dtype=bool)

    tracks[0] = seed_uv_0
    vis[0] = True
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames_rgb]
    lk_params = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    alive = np.ones(N, dtype=bool)
    for t in range(1, T):
        prev_pts = tracks[t - 1].reshape(-1, 1, 2)
        nxt_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(grays[t - 1], grays[t], prev_pts, None, **lk_params)
        bwd_pts, st_bwd, _ = cv2.calcOpticalFlowPyrLK(grays[t], grays[t - 1], nxt_pts, None, **lk_params)

        fb_err = np.linalg.norm((bwd_pts - prev_pts).reshape(-1, 2), axis=-1)
        nxt_uv = nxt_pts.reshape(-1, 2)
        u = np.clip(np.rint(nxt_uv[:, 0]).astype(int), 0, W - 1)
        v = np.clip(np.rint(nxt_uv[:, 1]).astype(int), 0, H - 1)

        good = (
            alive
            & (st_fwd.reshape(-1) == 1)
            & (st_bwd.reshape(-1) == 1)
            & (fb_err < 2.5)
            & (nxt_uv[:, 0] >= 0)
            & (nxt_uv[:, 0] < W)
            & (nxt_uv[:, 1] >= 0)
            & (nxt_uv[:, 1] < H)
        )
        tracks[t] = np.where(good[:, None], nxt_uv, tracks[t - 1])
        # A point can remain alive briefly under partial occlusion, but only counts as visible for 3D depth
        # lifting when inside SAM 2's object mask and NOT covered by a hand pixel!
        alive = good
        vis[t] = good & obj_masks[t, v, u] & (~hand_union_masks[t, v, u])

    return tracks, vis


def clean_temporal_object_masks(obj_masks: np.ndarray, anchor_t: int) -> np.ndarray:
    """Keep only the single connected component temporally consistent with `anchor_t`.

    Fixes backward-propagation mask bleed at Frame 0 (e.g. SAM 2 leaking a second disconnected island
    onto an adjacent yellow corn cob next to the green bell pepper, which previously merged both
    objects into one giant yellow rectangular block!).
    """
    T, H, W = obj_masks.shape
    cleaned = np.zeros_like(obj_masks, dtype=bool)
    anchor_t = int(np.clip(anchor_t if anchor_t >= 0 else T // 3, 0, T - 1))

    def _keep_best_cc(mask_2d: np.ndarray, ref_xy: Optional[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        u8 = mask_2d.astype(np.uint8)
        n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(u8, connectivity=8)
        if n_cc <= 1:
            return np.zeros_like(mask_2d, dtype=bool), ref_xy
        best_id = 0
        best_val = -1e9
        for cid in range(1, n_cc):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < 25:
                continue
            c_xy = centroids[cid]
            dist_pen = float(np.linalg.norm(c_xy - ref_xy)) * 4.0 if ref_xy is not None else 0.0
            val = min(float(area), 5000.0) - dist_pen * 25.0
            if val > best_val:
                best_val = val
                best_id = cid
        if best_id == 0:
            return np.zeros_like(mask_2d, dtype=bool), ref_xy
        return (labels == best_id), centroids[best_id]

    cleaned[anchor_t], ref = _keep_best_cc(obj_masks[anchor_t], None)
    cur_ref = ref
    for t in range(anchor_t + 1, T):
        cleaned[t], cur_ref = _keep_best_cc(obj_masks[t], cur_ref)
    cur_ref = ref
    for t in range(anchor_t - 1, -1, -1):
        cleaned[t], cur_ref = _keep_best_cc(obj_masks[t], cur_ref)
    return cleaned


def extract_object_rgb_color(frame_rgb_0: np.ndarray, obj_mask_0: np.ndarray) -> list[float]:
    """Extract vivid median RGB color `[r, g, b]` in `[0, 1]` from interior pixels of Frame-0 object mask."""
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    inner = cv2.erode(obj_mask_0.astype(np.uint8), erode_k, iterations=1) > 0
    if np.count_nonzero(inner) < 20:
        inner = obj_mask_0 > 0
    if np.count_nonzero(inner) == 0:
        return [0.88, 0.52, 0.20]
    pixels = frame_rgb_0[inner].astype(np.float32) / 255.0
    # Use 65th-percentile brightness pixels to avoid dark shadow underside making colors muddy
    lum = 0.299 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.114 * pixels[:, 2]
    bright = pixels[lum >= np.percentile(lum, 30)]
    med = np.median(bright if bright.shape[0] > 0 else pixels, axis=0)
    return [float(np.clip(med[0], 0.08, 0.96)), float(np.clip(med[1], 0.08, 0.96)), float(np.clip(med[2], 0.08, 0.96))]


def estimate_object_6dof_trajectory(
    asset: ObjectAssetSpec,
    tracks_uv: np.ndarray,
    vis_2d: np.ndarray,
    obj_masks: np.ndarray,
    hand_union_masks: np.ndarray,
    depth_maps: np.ndarray,
    valid_depth_masks: np.ndarray,
    intrinsics_px: np.ndarray,
    T_world_from_cam: np.ndarray,
    left_joints_world: Optional[np.ndarray] = None,
    left_valid: Optional[np.ndarray] = None,
    right_joints_world: Optional[np.ndarray] = None,
    right_valid: Optional[np.ndarray] = None,
    ransac_thresh_m: float = 0.020,
    ransac_iters: int = 250,
    hand_contact=None, diagnostics=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve `(T, 3)` object positions and `(T, 3, 3)` rotations in table world coordinates.

    Handles small objects heavily occluded during hand transport by locking a rigid grasp offset
    to the grasping hand's pinch center `(thumb_tip + index_tip)/2` whenever visible object pixels
    drop out mid-grasp, then snapping back to unoccluded 3D mask depth upon placement.
    """
    T = depth_maps.shape[0]
    pos_traj = np.repeat(asset.center_world_0[None, :], T, axis=0).astype(np.float64)
    rot_traj = np.repeat(asset.rot_world_0[None, :, :], T, axis=0).astype(np.float64)
    pose_valid = np.zeros(T, dtype=bool)
    pose_valid[0] = True
    sources = np.full(T, "interpolated", dtype="<U16")
    sources[0] = "initial"
    counts = np.zeros(T, np.int32)
    available = np.zeros(T, np.int32)
    ratio = np.full(T, np.nan, np.float32)
    rmse = np.full(T, np.nan, np.float32)
    if diagnostics is not None:
        diagnostics.update(sources=sources, inliers=counts, usable=available,
                           ratio=ratio, rmse_mm=rmse)

    if tracks_uv.shape[1] >= 3:
        pts_w_0, ok_0 = backproject_pixels_to_world(
            tracks_uv[0], depth_maps[0], valid_depth_masks[0], intrinsics_px[0], T_world_from_cam[0]
        )
        pts_local_0 = (pts_w_0 - asset.center_world_0[None, :]) @ asset.rot_world_0
    else:
        ok_0 = np.zeros(0, dtype=bool)
        pts_local_0 = np.zeros((0, 3), dtype=np.float64)

    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    grasp_side: Optional[str] = None
    grasp_offset = np.zeros(3, dtype=np.float64)

    def _pinch_center(side: str, frame_i: int) -> Optional[np.ndarray]:
        if side == "left" and left_joints_world is not None and left_valid is not None and left_valid[frame_i]:
            return 0.5 * (left_joints_world[frame_i, 4] + left_joints_world[frame_i, 8]).astype(np.float64)
        if side == "right" and right_joints_world is not None and right_valid is not None and right_valid[frame_i]:
            return 0.5 * (right_joints_world[frame_i, 4] + right_joints_world[frame_i, 8]).astype(np.float64)
        return None

    for t in range(1, T):
        # 1. Try 6DoF rigid Kabsch RANSAC on visible 3D point tracks
        solved_t = False
        if tracks_uv.shape[1] >= 3:
            pts_w_t, ok_t = backproject_pixels_to_world(
                tracks_uv[t], depth_maps[t], valid_depth_masks[t], intrinsics_px[t], T_world_from_cam[t]
            )
            usable = ok_0 & vis_2d[t] & ok_t
            available[t] = np.count_nonzero(usable)
            if available[t] >= 6:
                R_t, p_t, inliers = kabsch_ransac_se3(
                    pts_local_0[usable],
                    pts_w_t[usable],
                    inlier_thresh=ransac_thresh_m,
                    num_iters=ransac_iters,
                    rng_seed=t,
                )
                counts[t] = np.count_nonzero(inliers)
                ratio[t] = counts[t] / available[t]
                if counts[t] >= 5:
                    predicted = pts_local_0[usable][inliers] @ R_t.T + p_t
                    delta = predicted - pts_w_t[usable][inliers]
                    rmse[t] = 1000*np.sqrt(np.mean(np.sum(delta**2, axis=1)))
                    sources[t] = "kabsch"
                    rot_traj[t] = R_t
                    pos_traj[t] = p_t
                    pose_valid[t] = True
                    solved_t = True

        # 2. Unoccluded SAM-2 3D mask centroid (compensating for center-vs-top-surface height offset)
        if not solved_t:
            vis_obj = (cv2.erode(obj_masks[t].astype(np.uint8), erode_k, iterations=1) > 0) & (~hand_union_masks[t]) & valid_depth_masks[t]
            if np.count_nonzero(vis_obj) < 20:
                vis_obj = obj_masks[t] & (~hand_union_masks[t]) & valid_depth_masks[t]
            if np.count_nonzero(vis_obj) >= 25:
                ys, xs = np.where(vis_obj)
                if xs.size > 400:
                    sub = np.linspace(0, xs.size - 1, 400, dtype=int)
                    xs, ys = xs[sub], ys[sub]
                pts_w, ok_c = backproject_pixels_to_world(
                    np.stack([xs, ys], axis=-1).astype(np.float32),
                    depth_maps[t],
                    valid_depth_masks[t],
                    intrinsics_px[t],
                    T_world_from_cam[t],
                )
                if np.count_nonzero(ok_c) >= 15:
                    med_surf = np.median(pts_w[ok_c], axis=0)
                    # Surface top is roughly +0.45*hz higher than geometric body center
                    med_surf[2] = max(asset.collision_half_extents[2], med_surf[2] - 0.45 * asset.collision_half_extents[2])
                    sources[t] = "mask_centroid"
                    pos_traj[t] = med_surf
                    rot_traj[t] = rot_traj[t - 1]
                    pose_valid[t] = True
                    solved_t = True

        # Update or apply hand-grasp transport when object is hidden inside grasping fingers!
        best_hand_dist = 999.0
        nearest_side = None
        for side_idx, s_name in enumerate(("left", "right")):
            if hand_contact is not None:
                nearby = hand_contact[max(0,t-3):min(T,t+4), side_idx]
                if not nearby.any():
                    if grasp_side == s_name:
                        grasp_side = None
                    continue
            pc = _pinch_center(s_name, t - 1)
            if pc is not None:
                d = float(np.linalg.norm(pc - pos_traj[t - 1]))
                if d < best_hand_dist:
                    best_hand_dist = d
                    nearest_side = s_name

        if solved_t:
            if nearest_side is not None and best_hand_dist < 0.09:
                pc_now = _pinch_center(nearest_side, t)
                if pc_now is not None:
                    grasp_side = nearest_side
                    grasp_offset = pos_traj[t] - pc_now
            elif best_hand_dist > 0.14:
                grasp_side = None
        else:
            active_s = grasp_side or (nearest_side if best_hand_dist < 0.09 else None)
            if active_s is not None:
                pc_now = _pinch_center(active_s, t)
                pc_prev = _pinch_center(active_s, t - 1)
                if pc_now is not None:
                    if grasp_side is None and pc_prev is not None:
                        grasp_side = active_s
                        grasp_offset = pos_traj[t - 1] - pc_prev
                    sources[t] = "hand_transport"
                    pos_traj[t] = pc_now + grasp_offset
                    rot_traj[t] = rot_traj[t - 1]
                    pose_valid[t] = True

    # Smoothly interpolate any remaining dropped frames via linear translation + SLERP
    valid_idx = np.where(pose_valid)[0]
    if valid_idx.size == 1:
        pos_traj[:] = pos_traj[0]
        rot_traj[:] = rot_traj[0]
        sources[1:] = "initial_hold"
    elif valid_idx.size < T:
        all_t = np.arange(T)
        for c in range(3):
            pos_traj[:, c] = np.interp(all_t, valid_idx, pos_traj[valid_idx, c])
        clamped_t = np.clip(all_t, valid_idx[0], valid_idx[-1])
        slerp = Slerp(valid_idx, Rotation.from_matrix(rot_traj[valid_idx]))
        rot_traj = slerp(clamped_t).as_matrix()

    # A measured centroid constrains translation only. Bridge short rotation
    # dropouts between two rigid fits, never extrapolate through a long hold.
    measured = np.flatnonzero(sources == "kabsch")
    for start, stop in zip(measured[:-1], measured[1:]):
        if 1 < stop-start <= 5:
            keys = Rotation.from_matrix(rot_traj[[start,stop]])
            rot_traj[start+1:stop] = Slerp([start,stop], keys)(np.arange(start+1,stop)).as_matrix()
    return pos_traj, rot_traj, pose_valid


def optimize_hand_object_table_trajectories(
    obj_pos_init: np.ndarray,
    obj_rot: np.ndarray,
    col_half_extents: np.ndarray,
    left_joints_init: np.ndarray,
    left_verts_init: np.ndarray,
    left_valid: np.ndarray,
    right_joints_init: np.ndarray,
    right_verts_init: np.ndarray,
    right_valid: np.ndarray,
    contact_flags: np.ndarray,
    cfg: PipelineConfig,
    hand_contact=None,
    geom_kind="box",
    confidence=None,
    camera_poses=None,
    intrinsics=None,
    collision_paths=None,
    device=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run ~150 steps of PyTorch Adam (~1-2s) to eliminate table penetration (`z < 0`),
    hand-object SDF penetration, and floating grasps while smoothing accelerations.

    Returns `(delta_obj [T, 3], delta_left [T, 3], delta_right [T, 3])`.
    """
    import torch

    scfg = cfg.stage4_asset_track_opt
    T = obj_pos_init.shape[0]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    p_obj0 = torch.tensor(obj_pos_init, dtype=torch.float32, device=device)
    R_obj = torch.tensor(obj_rot, dtype=torch.float32, device=device)
    half_ext = torch.tensor(col_half_extents, dtype=torch.float32, device=device)

    lj0 = torch.tensor(left_joints_init, dtype=torch.float32, device=device)
    rj0 = torch.tensor(right_joints_init, dtype=torch.float32, device=device)
    lv_valid = torch.tensor(left_valid.astype(bool), dtype=torch.bool, device=device)
    rv_valid = torch.tensor(right_valid.astype(bool), dtype=torch.bool, device=device)

    # Subsample every 4th MANO vertex for ultra-fast vectorized collision checks + all 21 joints
    lv0 = torch.tensor(left_verts_init[:, ::4, :], dtype=torch.float32, device=device)
    rv0 = torch.tensor(right_verts_init[:, ::4, :], dtype=torch.float32, device=device)

    # Precompute 8 local corners of the object's collision box for exact bottom-on-table check
    signs = torch.tensor(
        [[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1], [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]],
        dtype=torch.float32,
        device=device,
    )
    corners_local = signs * half_ext[None, :]  # (8, 3)

    sdf = surface(geom_kind, col_half_extents, collision_paths, device)

    # Short occlusions within a grasp may hide the object mask. Never extend past release.
    import scipy.ndimage as ndi
    flags = np.repeat((contact_flags > 0)[:, None], 2, axis=1) if hand_contact is None else hand_contact > 0
    grasps = []
    for side, (j, valid) in enumerate(((lj0, lv_valid), (rj0, rv_valid))):
        raw = (j[:, FINGERTIP_INDICES] - p_obj0[:, None]) @ R_obj
        gap = sdf(raw).amin(dim=1)
        seen = flags[:, side]
        closed = ndi.binary_closing(seen, structure=np.ones(4)) | seen
        active = torch.as_tensor(closed, device=device) & valid & (gap < (.14 if hand_contact is not None else .085))
        if confidence is not None:
            # Only a supported image-space grasp can override the 14 cm fallback gate.
            active = torch.as_tensor(confidence[:,side] > 0, device=device) & valid
        if active.any():
            pair = active[1:] & active[:-1]
            weight = 1.
            if confidence is not None:
                level = torch.as_tensor(confidence[:,side],device=device)[active]
                weight = torch.where(level == 2, 1., .65)
            grasps.append((side, active, pair if pair.any() else None, weight))

    d_obj = torch.zeros((T, 3), dtype=torch.float32, device=device, requires_grad=True)
    d_left = torch.zeros((T, 3), dtype=torch.float32, device=device, requires_grad=True)
    d_right = torch.zeros((T, 3), dtype=torch.float32, device=device, requires_grad=True)

    views = []
    if camera_poses is not None:
        pose = torch.as_tensor(camera_poses, device=device, dtype=torch.float32)
        focal = torch.as_tensor(intrinsics, device=device, dtype=torch.float32).diagonal(dim1=1,dim2=2)[:,:2]
        for joints, valid, delta in ((lj0,lv_valid,d_left),(rj0,rv_valid,d_right)):
            if not valid.any():
                continue
            relative = joints[valid] - pose[valid,None,:3,3]
            ray = torch.nn.functional.normalize(relative.mean(1),dim=1)
            rotation = pose[valid,:3,:3]
            original = relative @ rotation
            views.append((delta,valid,ray,rotation,original,focal[valid]))

    opt = torch.optim.Adam([d_obj, d_left, d_right], lr=scfg.opt_lr)

    for _ in range(scfg.opt_steps):
        opt.zero_grad()
        p_obj = p_obj0 + d_obj
        lj = lj0 + d_left[:, None, :]
        rj = rj0 + d_right[:, None, :]
        lv = lv0 + d_left[:, None, :]
        rv = rv0 + d_right[:, None, :]

        # 1. Table non-penetration loss (z >= 0 for object corners, z >= 2mm for hand meshes)
        corners_w = torch.einsum("tij,kj->tki", R_obj, corners_local) + p_obj[:, None, :]
        loss_table_obj = torch.relu(-corners_w[..., 2]).pow(2).mean()

        loss_table_hand = torch.tensor(0.0, device=device)
        if lv_valid.any():
            loss_table_hand = loss_table_hand + torch.relu(0.002 - lv[lv_valid][..., 2]).pow(2).mean()
        if rv_valid.any():
            loss_table_hand = loss_table_hand + torch.relu(0.002 - rv[rv_valid][..., 2]).pow(2).mean()
        loss_table = loss_table_obj + loss_table_hand

        # 2. Hand-object collision SDF anti-penetration loss
        loss_pen = torch.tensor(0.0, device=device)
        for h_pts, h_val in [(torch.cat([lj, lv], dim=1), lv_valid), (torch.cat([rj, rv], dim=1), rv_valid)]:
            if h_val.any():
                rel = h_pts[h_val] - p_obj[h_val][:, None, :]
                local_pts = torch.einsum("tij,tkj->tki", R_obj[h_val].transpose(1, 2), rel)
                depths = torch.relu(-sdf(local_pts, True)).square()
                loss_pen = loss_pen + depths.mean() + .2 * depths.amax(1).mean()

        # Surface contact and low slip in the object frame, independently for each hand.
        loss_contact = p_obj.new_zeros(())
        for side, active, pair, weight in grasps:
            tips = (lj, rj)[side][:, FINGERTIP_INDICES]
            local = (tips - p_obj[:, None]) @ R_obj
            signed_gap = sdf(local[active]) - .0075
            closest = signed_gap.abs().topk(2, largest=False).values
            loss_contact = loss_contact + (closest.square().mean(1)*weight).mean()
            loss_contact = loss_contact + 2 * signed_gap.neg().relu().square().amax(1).mean()
            if pair is not None:
                slip = local[1:] - local[:-1]
                loss_contact = loss_contact + .6 * slip[pair].square().mean()

        # 4. Temporal acceleration smoothness + visual observation prior
        loss_smooth = torch.tensor(0.0, device=device)
        if T >= 3:
            acc_obj = p_obj[2:] - 2.0 * p_obj[1:-1] + p_obj[:-2]
            loss_smooth = loss_smooth + acc_obj.pow(2).mean()
            if lv_valid.sum() >= 3:
                acc_l = lj[:, 0][2:] - 2.0 * lj[:, 0][1:-1] + lj[:, 0][:-2]
                loss_smooth = loss_smooth + (acc_l.square().mean(1) * (lv_valid[2:] & lv_valid[1:-1] & lv_valid[:-2])).mean()
            if rv_valid.sum() >= 3:
                acc_r = rj[:, 0][2:] - 2.0 * rj[:, 0][1:-1] + rj[:, 0][:-2]
                loss_smooth = loss_smooth + (acc_r.square().mean(1) * (rv_valid[2:] & rv_valid[1:-1] & rv_valid[:-2])).mean()

        # Keep object anchored strongly to its observed 3D trajectory; pull hand fingertips onto object
        loss_prior = 8.0 * d_obj.square().mean()
        if camera_poses is None:
            loss_prior = loss_prior + d_left.square().mean() + d_right.square().mean()
        for delta, valid, ray, rotation, original, focal_px in views:
            d = delta[valid]
            along = (d*ray).sum(1,keepdim=True)*ray
            loss_prior = loss_prior + .18*along.square().mean() + 3*(d-along).square().mean()
            current = original + d[:,None,:] @ rotation
            shift = current[...,:2]/current[...,2:].clamp_min(.05) - original[...,:2]/original[...,2:].clamp_min(.05)
            # Penalize image drift in metres at the original hand depth.
            pixels = shift * focal_px[:,None]
            loss_prior = loss_prior + ((pixels / focal_px.mean(1)[:,None,None]) * original[...,2:]).square().mean()
            loss_prior = loss_prior + torch.relu(.05-current[...,2]).square().mean()

        total_loss = (
            scfg.w_table * loss_table
            + scfg.w_penetration * loss_pen
            + scfg.w_contact * loss_contact
            + scfg.w_smooth * loss_smooth
            + scfg.w_prior * loss_prior
        )
        total_loss.backward()
        opt.step()

    return (
        d_obj.detach().cpu().numpy(),
        d_left.detach().cpu().numpy(),
        d_right.detach().cpu().numpy(),
    )


def process_video_stage4(
    vid_path: Path,
    s2_path: Path,
    s3_path: Path,
    out_npz: Path,
    mesh_out_dir: Path,
    cfg: PipelineConfig,
    device: str,
) -> Dict[str, object]:
    s2_arrays, s2_meta = load_stage_npz(s2_path)
    s3_arrays, s3_meta = load_stage_npz(s3_path)
    if s2_meta.get("camera_method") != s3_meta.get("camera_method"):
        raise ValueError("Stage 2/3 camera mismatch. Rerun NB3 on the new NB2 output.")
    W = int(s2_meta["width"])
    scfg = cfg.stage4_asset_track_opt

    frames_rgb, _, _ = read_video_frames(
        vid_path, target_fps=cfg.video.target_fps, max_long_side=cfg.video.max_long_side
    )
    raw_obj_masks = unpack_bool_masks(s2_arrays["obj_masks_packed"], width=W)
    anchor_t = int(s2_meta.get("clean_asset_frame_idx", 0))
    obj_masks = clean_temporal_object_masks(raw_obj_masks, anchor_t=anchor_t)

    left_masks = unpack_bool_masks(s2_arrays["left_masks_packed"], width=W)
    right_masks = unpack_bool_masks(s2_arrays["right_masks_packed"], width=W)
    hand_union = left_masks | right_masks
    valid_depth = unpack_bool_masks(s2_arrays["valid_depth_masks"], width=W)
    depth_maps = s2_arrays["depth_maps"].astype(np.float32)
    intrinsics_px = s2_arrays["intrinsics_px"].astype(np.float64)
    T_world_from_cam = s2_arrays["T_world_from_cam"].astype(np.float64)

    # Recompute clean Frame-0 3D object point cloud from the single-component cleaned mask!
    clean_f = 0 if np.count_nonzero(obj_masks[0] & (~hand_union[0]) & valid_depth[0]) >= 25 else anchor_t
    ys0, xs0 = np.where(obj_masks[clean_f] & (~hand_union[clean_f]) & valid_depth[clean_f])
    if xs0.size >= 25:
        pts_w0, ok0 = backproject_pixels_to_world(
            np.stack([xs0, ys0], axis=-1).astype(np.float32),
            depth_maps[clean_f],
            valid_depth[clean_f],
            intrinsics_px[clean_f],
            T_world_from_cam[clean_f],
        )
        obj_pts_0 = pts_w0[ok0].astype(np.float64)
    else:
        obj_pts_0 = s2_arrays["obj_pts_world_0"].astype(np.float64)

    obj_rgb_0 = extract_object_rgb_color(frames_rgb[clean_f], obj_masks[clean_f])
    asset = build_tabletop_object_asset(
        obj_points_world=obj_pts_0,
        out_mesh_dir=mesh_out_dir,
        min_collision_thickness_m=scfg.min_collision_thickness_m,
        box_fill_ratio_thresh=scfg.box_fill_ratio_thresh,
        cylinder_circularity_thresh=scfg.cylinder_circularity_thresh,
        coacd_threshold=scfg.coacd_threshold,
        rgb_color=obj_rgb_0,
    )

    l_joints_raw = s3_arrays["left_joints_world"].astype(np.float32)
    l_verts_raw = s3_arrays["left_verts_world"].astype(np.float32)
    l_valid = s3_arrays["left_valid"].astype(bool)

    r_joints_raw = s3_arrays["right_joints_world"].astype(np.float32)
    r_verts_raw = s3_arrays["right_verts_world"].astype(np.float32)
    r_valid = s3_arrays["right_valid"].astype(bool)

    seed_uv_0 = sample_seed_pixels_in_mask(obj_masks[0], valid_depth[0], max_points=scfg.max_track_points)
    fps = float(s2_meta["fps"])
    requested = scfg.tracker_backend
    if requested not in ("flow_moge", "spatracker_v2", "auto"):
        raise ValueError(f"Unknown tracker {requested}")
    summaries = {}

    def candidate(backend, diag, **options):
        tracks_uv, vis_2d = track_points_2d_spatracker_or_flow(
            frames_rgb=frames_rgb,
            seed_uv_0=seed_uv_0,
            obj_masks=obj_masks,
            hand_union_masks=hand_union,
            backend=backend,
            model_id=scfg.spatracker_model_id, diagnostics=diag,
            rgbd=(depth_maps,intrinsics_px,T_world_from_cam,valid_depth),
            device=device, **options,
        )

        obj_pos_raw, obj_rot, pose_valid = estimate_object_6dof_trajectory(
            asset=asset,
            tracks_uv=tracks_uv,
            vis_2d=vis_2d,
            obj_masks=obj_masks,
            hand_union_masks=hand_union,
            depth_maps=depth_maps,
            valid_depth_masks=valid_depth,
            intrinsics_px=intrinsics_px,
            T_world_from_cam=T_world_from_cam,
            left_joints_world=l_joints_raw,
            left_valid=l_valid,
            right_joints_world=r_joints_raw,
            right_valid=r_valid,
            ransac_thresh_m=scfg.kabsch_ransac_thresh_m,
            ransac_iters=scfg.kabsch_ransac_iters,
            hand_contact=s2_arrays.get("hand_contact"), diagnostics=diag,
        )

        iou = silhouette_iou(obj_pos_raw, obj_rot, asset, obj_masks, hand_union,
                             intrinsics_px, T_world_from_cam)
        filtered, stats = assess(obj_pos_raw, obj_rot, diag, iou,
                                 asset.collision_half_extents, asset.geom_kind, fps)
        summaries[diag["tracker"]] = stats
        return obj_pos_raw, filtered, pose_valid, obj_rot, tracks_uv, vis_2d, diag

    result = candidate("flow_moge" if requested == "auto" else requested, {})
    reason = "configured" if result[-1]["tracker"] == requested else "fallback or no seeds"
    if requested == "auto" and len(seed_uv_0):
        trial = {}
        try:
            challenger = candidate("spatracker_v2", trial, allow_fallback=False)
            use_spa, reason = prefer_spa(summaries["flow_moge"], summaries["spatracker_v2"])
            if use_spa:
                result = challenger
        except Exception as exc:
            reason = f"SpaTracker unavailable ({type(exc).__name__}: {exc})"
        result[-1]["spa_attempts"] = trial.get("spa_attempts", [])
    obj_pos_raw, obj_rot, pose_valid, raw_rot, tracks_uv, vis_2d, diag = result
    tracking_quality = dict(version="5.0.1", candidates=summaries, reason=reason,
                            selected=diag["tracker"], requested=requested)
    tqdm.write(f"[Tracking] {vid_path.stem} {reason} "
               f"rotation repairs={np.flatnonzero(diag['rotation_repaired']).tolist()}")

    flags = s2_arrays.get("hand_contact")
    if flags is None:
        flags = np.repeat(s2_arrays["contact_flags"][:,None], 2, axis=1)
    confidence = np.column_stack([
        classify(j, valid, obj_pos_raw, obj_masks, flags[:,i].astype(bool), T_world_from_cam, intrinsics_px)
        for i,(j,valid) in enumerate(((l_joints_raw,l_valid),(r_joints_raw,r_valid)))])
    palms = np.stack([j[:,[0,5,9,13,17]].mean(1) for j in (l_joints_raw,r_joints_raw)],1)
    raw_confidence = confidence
    selected, matches = select_hands(obj_pos_raw, palms, np.column_stack([l_valid,r_valid]),
                                     raw_confidence, fps)
    confidence, states, supported, events = segment(
        obj_pos_raw, selected, palms, np.column_stack([l_valid,r_valid]),
        asset.collision_half_extents, asset.geom_kind, fps,
        np.isin(diag["sources"],["kabsch","mask_centroid"]))
    tqdm.write(f"[P5.0.1] {vid_path.stem} tracker={diag['tracker']} active_hand={hand_name(confidence)} matches={matches}")
    tqdm.write(f"[Grasp] {vid_path.stem} supported L/R={(confidence>0).sum(0).tolist()} "
               f"depth recovery={(confidence==1).sum(0).tolist()}")
    d_obj, d_left, d_right = optimize_hand_object_table_trajectories(
        confidence=confidence, camera_poses=T_world_from_cam, intrinsics=intrinsics_px,
        collision_paths=asset.collision_mesh_paths,
        obj_pos_init=obj_pos_raw,
        obj_rot=obj_rot,
        col_half_extents=asset.collision_half_extents,
        left_joints_init=l_joints_raw,
        left_verts_init=l_verts_raw,
        left_valid=l_valid,
        right_joints_init=r_joints_raw,
        right_verts_init=r_verts_raw,
        right_valid=r_valid,
        contact_flags=s2_arrays["contact_flags"],
        hand_contact=s2_arrays.get("hand_contact"),
        geom_kind=asset.geom_kind,
        device=device,
        cfg=cfg,
    )

    obj_pos_opt = obj_pos_raw + d_obj

    l_joints_opt = l_joints_raw + d_left[:, None, :]
    r_joints_opt = r_joints_raw + d_right[:, None, :]

    asset_dict = asdict(asset)
    asset_dict["center_world_0"] = asset.center_world_0.tolist()
    asset_dict["rot_world_0"] = asset.rot_world_0.tolist()
    asset_dict["visual_half_extents"] = asset.visual_half_extents.tolist()
    asset_dict["collision_half_extents"] = asset.collision_half_extents.tolist()

    obj_pos_opt, obj_rot = stabilize(obj_pos_opt, obj_rot, confidence, asset_dict, fps, legacy_rest=False)
    clearance = classify_events(obj_pos_opt, obj_rot, confidence, events, asset_dict, fps)
    for event in events:
        states[event["transport_frame"]:event["place_frame"]] = "TRANSPORT"
    settle(obj_pos_opt, obj_rot, obj_pos_raw, supported, events, asset_dict, fps)
    metrics = report(obj_pos_opt, obj_rot, obj_pos_raw, events, asset_dict, diag["sources"])
    metrics.update(active_hand=hand_name(confidence), co_motion_matches=matches,
                   lift_detected=any(e["lift_detected"] for e in events))
    tqdm.write(f"[P5.0.1] {vid_path.stem} events={events}")
    obj_quat_wxyz = rotmat_to_quat_wxyz(obj_rot)
    left_pre, right_pre = l_joints_opt, r_joints_opt
    l_joints_opt = refine(left_pre, l_valid, confidence[:,0], obj_pos_opt, obj_rot,
                          asset_dict, device, scfg.refine_steps)
    r_joints_opt = refine(right_pre, r_valid, confidence[:,1], obj_pos_opt, obj_rot,
                          asset_dict, device, scfg.refine_steps)
    from real2sim_ego.utils.release import clear_rim
    l_joints_opt = clear_rim(l_joints_opt,left_pre,l_valid,confidence[:,0],obj_pos_opt,obj_rot,asset_dict,events)
    r_joints_opt = clear_rim(r_joints_opt,right_pre,r_valid,confidence[:,1],obj_pos_opt,obj_rot,asset_dict,events)
    s4_meta = dict(s2_meta)
    s4_meta["tracking_quality"] = tracking_quality
    s4_meta["spa_attempts"] = diag.get("spa_attempts",[])
    s4_meta.update(refinement="skeleton_p50", requested_tracker=scfg.tracker_backend, tracker=diag["tracker"],
                   task="pick_and_place", events=events, placement=metrics)
    if "camera_quality" not in s4_meta and "camera_inliers" in s2_arrays:
        counts = s2_arrays["camera_inliers"][1:]
        s4_meta["camera_quality"] = dict(method=s2_meta.get("camera_method"),
            success_ratio=float(np.mean(counts > 0)) if counts.size else None,
            median_error_px=None, median_inlier_ratio=None)
    s4_meta["hand_alignment"] = s3_meta.get("hand_alignment", {})
    s4_meta["asset"] = asset_dict
    s4_meta["valid_pose_ratio"] = float(np.mean(pose_valid))

    save_stage_npz(
        out_npz,
        arrays={
            **skin_arrays(s3_arrays, "left", l_joints_opt),
            **skin_arrays(s3_arrays, "right", r_joints_opt),
            "left_joints_world_raw": l_joints_raw,
            "right_joints_world_raw": r_joints_raw,
            "left_joints_pre_refine": left_pre,
            "right_joints_pre_refine": right_pre,
            "hand_translation_delta": np.stack([d_left, d_right], axis=1),
            "obj_pos_world_raw": obj_pos_raw,
            "obj_rot_world_raw": raw_rot,
            "object_translation_delta": obj_pos_opt-obj_pos_raw,
            "grasp_confidence": confidence,
            "grasp_confidence_raw": raw_confidence,
            "task_state": states,
            "pre_settle_clearance_m": clearance,
            "tracks_uv": tracks_uv.astype(np.float32),
            "tracks_visible": vis_2d,
            "pose_usable": diag["usable"],
            "pose_inlier_ratio": diag["ratio"],
            "pose_rmse_mm": diag["rmse_mm"],
            **{"pose_"+k: diag[k] for k in ("mask_iou", "rotation_repaired", "translation_mm",
                                           "rotation_deg", "angular_speed_deg_s", "angular_accel_deg_s2")},
            "pose_source": diag["sources"],
            "pose_inliers": diag["inliers"],
            "obj_pos_world": obj_pos_opt.astype(np.float32),
            "obj_quat_wxyz": obj_quat_wxyz.astype(np.float32),
            "obj_rot_world": obj_rot.astype(np.float32),
            "pose_valid": pose_valid.astype(np.uint8),
            "left_joints_world": l_joints_opt.astype(np.float32),
            "left_valid": l_valid.astype(np.uint8),
            "right_joints_world": r_joints_opt.astype(np.float32),
            "right_valid": r_valid.astype(np.uint8),
            "contact_flags": s2_arrays["contact_flags"].astype(np.uint8),
            **({"T_world_from_cam": T_world_from_cam.astype(np.float32),
                "intrinsics_px": intrinsics_px.astype(np.float32),
                "image_hw": np.array(frames_rgb.shape[1:3]),
                "hand_contact": flags} if s2_meta.get("camera_method") else {}),
            "T_world_from_cam_0": T_world_from_cam[0].astype(np.float32),
            "clean_obj_masks_packed": np.packbits(obj_masks, axis=-1),
        },
        meta=s4_meta,
    )
    return s4_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: 2.5D/Box Asset + 6DoF Tracking + PyTorch Anti-Penetration")
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--stage2_dir", type=str, required=True)
    parser.add_argument("--stage3_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--tracker_backend",choices=["flow_moge","spatracker_v2","auto"],
                        help="Override the configured tracker for an A/B run")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.tracker_backend:
        cfg.stage4_asset_track_opt.tracker_backend = args.tracker_backend
    videos = list_videos(args.video_dir, num_shards=args.num_shards, shard_id=args.shard_id)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    def process(vid, row):
        s2_path = Path(args.stage2_dir) / f"{vid.stem}.npz"
        s3_path = Path(args.stage3_dir) / f"{vid.stem}.npz"
        out_npz = out_root / f"{vid.stem}.npz"
        for required in (s2_path, s3_path):
            if not required.is_file():
                row.update(status="MISSING_INPUT", reason=str(required))
                return

        mesh_dir = out_root / "meshes" / vid.stem
        meta = process_video_stage4(
            vid_path=vid,
            s2_path=s2_path,
            s3_path=s3_path,
            out_npz=out_npz,
            mesh_out_dir=mesh_dir,
            cfg=cfg,
            device=args.device,
        )
        tqdm.write(
            f"[Stage 4] {vid.name}: asset={meta['asset']['geom_kind']} "
            f"(valid_pose={meta['valid_pose_ratio']*100:.1f}%)."
        )

    run_batch(videos, process, 4, args, out_root)


if __name__ == "__main__":
    main()
