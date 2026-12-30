"""P5.0.1. Assess raw object measurements before contact/table refinement."""
from itertools import product

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def silhouette_iou(p, r, asset, masks, hands, K, poses):
    """Approximate visible silhouette at quarter resolution, excluding hand pixels."""
    h = np.asarray(asset.visual_half_extents)
    local = np.array(list(product([-1, 1], repeat=3))) * h
    if asset.geom_kind in ("ellipsoid", "cylinder"):
        theta = np.arange(32)*np.pi/16
        z = np.linspace(-1, 1, 21) if asset.geom_kind == "ellipsoid" else [-1, 1]
        local = np.array([(s*np.cos(t), s*np.sin(t), u) for u in z
                          for s in [np.sqrt(1-u*u) if len(z)>2 else 1]
                          for t in theta]) * h
    elif asset.geom_kind == "extruded_mesh" and getattr(asset, "visual_mesh_path", None):
        import trimesh
        local = np.asarray(trimesh.load(asset.visual_mesh_path, force="mesh").vertices)
    scores = np.full(len(p), np.nan, np.float32)
    for i, T in enumerate(poses):
        visible = ~hands[i, ::4, ::4].astype(bool)
        target = masks[i, ::4, ::4].astype(bool) & visible
        if target.sum() < 12:
            continue
        camera = (local @ r[i].T + p[i] - T[:3, 3]) @ T[:3, :3]
        scores[i] = 0
        if camera[:, 2].min() <= 1e-5:
            continue
        uv = camera @ K[i].T
        pixels = np.rint(uv[:, :2]/uv[:, 2:]/4).astype(np.int32)
        layer = np.zeros(target.shape, np.uint8)
        cv2.fillConvexPoly(layer, cv2.convexHull(pixels), 1)
        predicted = layer.astype(bool) & visible
        scores[i] = (predicted & target).sum() / (predicted | target).sum()
    return scores


def assess(p, r, diag, iou, half, kind, fps):
    """Score the uncorrected pose. Only replace poorly supported rotation jumps."""
    n = len(p)
    measured = diag["sources"] == "kabsch"
    ratio, rmse = diag["ratio"], diag["rmse_mm"]
    step = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1)*1000]
    omega = np.zeros((n, 3))
    if n > 1:
        omega[1:] = Rotation.from_matrix(r[1:] @ r[:-1].transpose(0,2,1)).as_rotvec(degrees=True)*fps
    speed = np.linalg.norm(omega, axis=1)
    accel = np.zeros(n)
    accel[2:] = np.linalg.norm(np.diff(omega[1:], axis=0), axis=1)*fps
    limit = max(12., 300./fps)
    weak = (diag["inliers"] < 12) | (ratio < .45) | (rmse > 15) | (iou < .3)
    box = kind in ("box", "open_box")
    fixed = r.copy()
    repaired = np.zeros(n, bool)
    last = 0
    for t in range(1, n):
        if not measured[t]:
            if repaired[t-1]:
                repaired[t] = True
                fixed[t] = r[last]
            continue
        angle = np.degrees(np.arccos(np.clip((np.trace(r[t] @ r[last].T)-1)/2, -1, 1)))
        # An isolated bad measurement can propagate into every subsequent
        # centroid frame. Require a nearby independent anchor for small objects.
        bracket = measured[t+1:t+1+max(2, round(.3*fps))].any()
        if weak[t] and angle > limit and speed[t]/fps > limit and (box or bracket):
            # Undo any intermediate SLERP samples that used this bad endpoint.
            start = last+1 if t-last <= 5 else t
            repaired[start:t+1] = True
            fixed[start:t+1] = r[last]
            continue
        if repaired[t-1] and t-last <= max(3, round(.5*fps)):
            interp = Slerp([last,t], Rotation.from_matrix(r[[last,t]]))
            fixed[last+1:t] = interp(np.arange(last+1,t)).as_matrix()
        last = t

    def median(x):
        finite = x[np.isfinite(x)]
        return float(np.median(finite)) if len(finite) else None

    overlap, support, error = map(median, (iou, ratio[measured], rmse[measured]))
    # Conservative physical check for curved shapes. A centre below the
    # plane is inconsistent even when the proxy is an imperfect fit.
    bottom = p[:,2] - (np.abs(r[:,2]) @ half if kind in ("box","open_box") else min(half))
    below = float(np.mean(bottom < -.015))
    coverage = float(measured.sum()/max(1,n-1))
    spikes = speed/fps > limit
    jumps = step > max(50., 1200./fps)
    score = (.35*(.5 if overlap is None else overlap) + .25*coverage
             + .1*(.5 if support is None else support)
             + .1*(.5 if error is None else np.exp(-error/15))
             - .65*below - 1.5*spikes.mean() - jumps.mean()
             - .1*min(1., np.percentile(accel,95)/6000))
    diag.update(mask_iou=iou, rotation_repaired=repaired, translation_mm=step,
                rotation_deg=speed/fps, angular_speed_deg_s=speed, angular_accel_deg_s2=accel)
    return fixed, dict(score=float(score), kabsch_fraction=coverage,
                       median_iou=overlap, median_inlier_ratio=support, median_rmse_mm=error,
                       below_table_fraction=below, rotation_jumps=np.flatnonzero(spikes).tolist(),
                       translation_jumps=np.flatnonzero(jumps).tolist(),
                       repaired_frames=np.flatnonzero(repaired).tolist(),
                       max_speed_deg_s=float(speed.max()), max_accel_deg_s2=float(accel.max()))


def prefer_spa(flow, spa):
    """A challenger must beat the baseline across the clip, including physical checks."""
    if spa["below_table_fraction"] > flow["below_table_fraction"] + .08:
        return False, "table penetration"
    if len(spa["rotation_jumps"]) > len(flow["rotation_jumps"]) + 1:
        return False, "rotation instability"
    if spa["kabsch_fraction"] < .5*flow["kabsch_fraction"]:
        return False, "low rigid coverage"
    if spa["score"] > flow["score"] + .03:
        return True, "higher tracking score"
    return False, "baseline within margin or better"
