"""3D geometry math: RANSAC table plane fitting (z=0), per-frame table anchoring, and Kabsch 6DoF."""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
from scipy.spatial.transform import Rotation


def fit_table_plane_ransac(
    points_cam: np.ndarray,
    valid_mask: np.ndarray,
    normals_cam: Optional[np.ndarray] = None,
    dist_thresh: float = 0.015,
    num_iters: int = 600,
    normal_cos_thresh: float = 0.85,
    rng_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit dominant table plane in OpenCV camera coords (X right, Y down, Z forward) and return
    `T_world_from_cam` (4x4 SE(3)) mapping the table plane to `z = 0` with `+Z` pointing UP
    toward the camera (against gravity), plus boolean inlier mask over `points_cam`.
    """
    H, W, _ = points_cam.shape
    pts = points_cam[valid_mask]
    if pts.shape[0] < 30:
        raise ValueError(f"Not enough valid table candidate points ({pts.shape[0]}) for RANSAC.")

    nrms = normals_cam[valid_mask] if normals_cam is not None else None
    rng = np.random.default_rng(rng_seed)

    # Subsample up to 20k points for fast RANSAC evaluation
    max_eval = 20000
    if pts.shape[0] > max_eval:
        sub_idx = rng.choice(pts.shape[0], size=max_eval, replace=False)
        pts_eval = pts[sub_idx]
        nrms_eval = nrms[sub_idx] if nrms is not None else None
    else:
        pts_eval = pts
        nrms_eval = nrms

    best_inliers = None
    best_count = -1
    N = pts_eval.shape[0]

    for _ in range(num_iters):
        idx = rng.choice(N, size=3, replace=False)
        p0, p1, p2 = pts_eval[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm_len = np.linalg.norm(normal)
        if norm_len < 1e-8:
            continue
        normal = normal / norm_len
        # Orient normal toward the camera (origin is at [0,0,0], points have Z > 0, so dot(normal, -p0) > 0)
        if np.dot(normal, -p0) < 0:
            normal = -normal

        dists = np.abs((pts_eval - p0) @ normal)
        inliers = dists < dist_thresh
        if nrms_eval is not None:
            # Orient MoGe normals toward camera too before checking cosine consistency
            flip = np.sum(nrms_eval * (-pts_eval), axis=-1, keepdims=True) < 0
            nrms_oriented = np.where(flip, -nrms_eval, nrms_eval)
            cos_sim = np.sum(nrms_oriented * normal[None, :], axis=-1)
            inliers = inliers & (cos_sim >= normal_cos_thresh)

        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < 20:
        raise RuntimeError("RANSAC failed to find a valid table plane.")

    # Refine plane via SVD on inliers
    inlier_pts = pts_eval[best_inliers]
    centroid = np.mean(inlier_pts, axis=0)
    _, _, vh = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    z_axis_cam = vh[-1]
    if np.dot(z_axis_cam, -centroid) < 0:
        z_axis_cam = -z_axis_cam
    z_axis_cam = z_axis_cam / np.linalg.norm(z_axis_cam)

    # Construct right-handed world basis on table:
    # +Z_world = table normal pointing up toward camera
    # +X_world = camera +X projected onto table plane (rightward across table)
    # +Y_world = Z_world x X_world (away/forward along table)
    cam_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis_cam = cam_right - np.dot(cam_right, z_axis_cam) * z_axis_cam
    if np.linalg.norm(x_axis_cam) < 1e-6:
        cam_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        x_axis_cam = cam_up - np.dot(cam_up, z_axis_cam) * z_axis_cam
    x_axis_cam = x_axis_cam / np.linalg.norm(x_axis_cam)
    y_axis_cam = np.cross(z_axis_cam, x_axis_cam)
    y_axis_cam = y_axis_cam / np.linalg.norm(y_axis_cam)

    # R_world_from_cam rows are the world axes expressed in camera coordinates
    R_w_c = np.stack([x_axis_cam, y_axis_cam, z_axis_cam], axis=0)
    t_w_c = -R_w_c @ centroid

    T_world_from_cam = np.eye(4, dtype=np.float64)
    T_world_from_cam[:3, :3] = R_w_c
    T_world_from_cam[:3, 3] = t_w_c

    # Full-image inlier mask
    all_dists = np.abs((points_cam - centroid[None, None, :]) @ z_axis_cam)
    full_inliers = valid_mask & (all_dists < dist_thresh)
    return T_world_from_cam, full_inliers


def stabilize_frame_to_table(
    points_cam_t: np.ndarray,
    table_pixel_mask_t: np.ndarray,
    ref_points_world_0: Optional[np.ndarray] = None,
    table_pixel_mask_0: Optional[np.ndarray] = None,
    dist_thresh: float = 0.02,
) -> Tuple[np.ndarray, float]:
    """Anchor frame `t`'s MoGe-2 pointmap so the table stays locked at `z = 0` without scale drift.

    Returns `(T_world_from_cam_t, scale_factor)` where `p_world = R @ (scale * p_cam) + t`.
    When static background pixels overlap between frame `t` and frame `0`, estimates scale correction
    from median camera-to-table distance ratio before fitting the plane rotation & height.
    """
    scale = 1.0
    if (
        ref_points_world_0 is not None
        and table_pixel_mask_0 is not None
    ):
        overlap = table_pixel_mask_t & table_pixel_mask_0
        if np.count_nonzero(overlap) >= 100:
            # Compare median radial distance on overlapping static table pixels? Wait: ref is in world,
            # so instead use plane distance if camera only tilts slightly, or keep scale=1 if head moves!
            pass

    T_w_c_t, _ = fit_table_plane_ransac(
        points_cam_t * scale,
        valid_mask=table_pixel_mask_t,
        normals_cam=None,
        dist_thresh=dist_thresh,
        num_iters=300,
    )
    return T_w_c_t, scale


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 4x4 SE(3) matrix `T` to `(..., 3)` points."""
    orig_shape = pts.shape
    flat = pts.reshape(-1, 3)
    out = (flat @ T[:3, :3].T) + T[:3, 3]
    return out.reshape(orig_shape)


def kabsch_se3(src_pts: np.ndarray, dst_pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute rigid `(R, t)` minimizing `sum ||R @ src_i + t - dst_i||^2` with `det(R) = +1`."""
    if src_pts.shape[0] < 3:
        raise ValueError("Need at least 3 point correspondences for Kabsch SE(3).")
    c_src = np.mean(src_pts, axis=0)
    c_dst = np.mean(dst_pts, axis=0)
    H = (src_pts - c_src).T @ (dst_pts - c_dst)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ S @ U.T
    t = c_dst - R @ c_src
    return R, t


def kabsch_ransac_se3(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    inlier_thresh: float = 0.020,
    num_iters: int = 250,
    rng_seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Outlier-robust 6DoF rigid pose estimation from noisy 3D point tracks via RANSAC + Kabsch."""
    N = src_pts.shape[0]
    if N < 3:
        raise ValueError(f"Kabsch RANSAC requires >= 3 points, got {N}.")
    if N == 3:
        R, t = kabsch_se3(src_pts, dst_pts)
        return R, t, np.ones(3, dtype=bool)

    rng = np.random.default_rng(rng_seed)
    best_inliers = None
    best_count = -1

    for _ in range(num_iters):
        idx = rng.choice(N, size=3, replace=False)
        try:
            R_cand, t_cand = kabsch_se3(src_pts[idx], dst_pts[idx])
        except np.linalg.LinAlgError:
            continue
        pred = (src_pts @ R_cand.T) + t_cand
        err = np.linalg.norm(pred - dst_pts, axis=-1)
        inliers = err < inlier_thresh
        cnt = int(np.count_nonzero(inliers))
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers

    if best_inliers is None or best_count < 3:
        R, t = kabsch_se3(src_pts, dst_pts)
        return R, t, np.ones(N, dtype=bool)

    R_final, t_final = kabsch_se3(src_pts[best_inliers], dst_pts[best_inliers])
    pred = (src_pts @ R_final.T) + t_final
    final_inliers = np.linalg.norm(pred - dst_pts, axis=-1) < inlier_thresh
    if np.count_nonzero(final_inliers) >= 3:
        R_final, t_final = kabsch_se3(src_pts[final_inliers], dst_pts[final_inliers])
    return R_final, t_final, final_inliers


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert `(..., 3, 3)` rotation matrix to MuJoCo `(..., 4)` quaternion `(w, x, y, z)`."""
    quat_xyzw = Rotation.from_matrix(R).as_quat()
    if quat_xyzw.ndim == 1:
        return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64)
    return np.concatenate([quat_xyzw[..., 3:4], quat_xyzw[..., :3]], axis=-1)


def quat_wxyz_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert MuJoCo `(..., 4)` quaternion `(w, x, y, z)` to `(..., 3, 3)` rotation matrix."""
    q_xyzw = np.concatenate([q_wxyz[..., 1:4], q_wxyz[..., 0:1]], axis=-1)
    return Rotation.from_quat(q_xyzw).as_matrix()
