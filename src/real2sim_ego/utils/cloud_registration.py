"""Conservative rigid registration of visible object surfaces, in metres."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .ego_motion import lift
from .geometry3d import kabsch_ransac_se3, kabsch_se3, transform_points


def subset(n, limit):
    return np.linspace(0, n-1, min(n, limit), dtype=int)


def pixel_subset(x, y, limit):
    """Sample by 2D cell. Fixed row-major strides can alias a surface into stripes."""
    if len(x) <= limit:
        return np.arange(len(x))
    step = np.sqrt(len(x)/limit)
    cols = int(x.max()/step)+1
    cell = (y/step).astype(int)*cols + (x/step).astype(int)
    _, ids = np.unique(cell, return_index=True)
    if len(ids) <= limit:
        return ids
    # Remove overflow without dropping every nth column.
    return ids[np.random.default_rng(0).choice(len(ids),limit,replace=False)]


def voxelize(points, rgb, size, limit):
    # Average samples inside a voxel, then bound the exported cloud.
    _, inv = np.unique(np.floor(points / size).astype(np.int32), axis=0, return_inverse=True)
    inv = inv.ravel()
    counts = np.bincount(inv)
    keep = (np.random.default_rng(0).choice(len(counts),limit,replace=False)
            if len(counts)>limit else np.arange(len(counts)))
    def mean(values):
        return np.stack([np.bincount(inv, weights=v)[keep] / counts[keep] for v in values.T], axis=1)
    return mean(points).astype(np.float32), np.rint(mean(rgb)).astype(np.uint8)


def keyframes(times, ref_t, scores, centers, poses, budget):
    """Greedy quality and diversity using sightlines, displacement and elapsed time."""
    times = np.asarray(times)
    if len(times) < 2 or budget <= 1:
        return []
    rays = centers[times] - poses[times,:3,3]
    rays /= np.maximum(1e-6, np.linalg.norm(rays,axis=1,keepdims=True))
    selected = [int(np.flatnonzero(times == ref_t)[0])]
    novelty = np.ones(len(times))
    for _ in range(min(len(times),budget)-1):
        j = selected[-1]
        angle = np.linalg.norm(rays-rays[j],axis=1)
        motion = np.linalg.norm(centers[times]-centers[times[j]],axis=1)
        dt = abs(times-times[j])/max(1,np.ptp(times))
        novelty = np.minimum(novelty, .45*np.minimum(1,angle/.18) +
                             .25*np.minimum(1,motion/.12) + .30*dt)
        utility = scores[times]*(.55+.45*novelty)
        utility[selected] = -1
        selected.append(int(utility.argmax()))
    return [int(times[j]) for j in selected[1:]]


def correspondences(a, b, via=()):
    """Maintain the same tracks through every hop, with endpoint RANSAC in 3D."""
    uv = cv2.goodFeaturesToTrack(a["gray"], 240, .006, 4, mask=a["mask"].astype(np.uint8))
    if uv is None or len(uv) < 8:
        return None
    start = p = uv[:,0]
    prev = a
    for dest in (*via,b):
        q, ok, _ = cv2.calcOpticalFlowPyrLK(prev["gray"], dest["gray"], p, None, winSize=(21,21))
        rev, back, _ = cv2.calcOpticalFlowPyrLK(dest["gray"], prev["gray"], q, None, winSize=(21,21))
        h,w = dest["mask"].shape
        valid = (ok[:,0]>0) & (back[:,0]>0) & (np.linalg.norm(rev-p, axis=1)<1.5)
        valid &= np.isfinite(q).all(1)
        x,y = np.rint(np.nan_to_num(q)).astype(int).T
        valid &= (x>=0) & (x<w) & (y>=0) & (y<h)
        valid &= dest["mask"][y.clip(0,h-1), x.clip(0,w-1)]
        if valid.sum() < 8:
            return None
        start, p, prev = start[valid], q[valid], dest
    return (lift(start, a["depth"], a["K"], a["pose"]),
            lift(p, b["depth"], b["K"], b["pose"]), p)


def _icp(src, dst, initial, tolerance):
    # Trim distant correspondences and reject updates that increase the residual.
    tree = cKDTree(dst)
    src = src[subset(len(src), 2200)]
    def distances(T):
        d, j = tree.query(transform_points(T, src))
        return d, j, np.mean(np.minimum(d, tolerance))
    best = initial
    d, j, cost = distances(best)
    for _ in range(6):
        good = d <= min(tolerance, np.quantile(d, .8))
        if good.sum() < max(12, .45*len(src)):
            break
        R, t = kabsch_se3(src[good], dst[j[good]])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        d, j, new_cost = distances(T)
        if new_cost >= cost - 1e-6:
            break
        cost, best = new_cost, T
    return best


def register(src, ref, via=()):
    """Return source-world -> reference-world transform and rejection diagnostics."""
    matches = correspondences(src, ref, via)
    if matches is None:
        return None, dict(reason="few_matches")
    p, q, uv = matches
    size = np.linalg.norm(np.ptp(ref["points"], axis=0))
    tol = float(np.clip(.07*size, .004, .022))
    R, t, _ = kabsch_ransac_se3(p, q, inlier_thresh=tol, num_iters=96)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    # Recompute inliers: the shared RANSAC helper can fall back to plain Kabsch.
    inlier = np.linalg.norm(transform_points(T, p)-q, axis=1) < tol
    stats = dict(matches=len(p), inliers=int(inlier.sum()), tolerance_m=tol)
    if inlier.sum() < max(7, .6*len(p)):
        return None, dict(stats, reason="weak_consensus")
    span = cv2.contourArea(cv2.convexHull(uv[inlier].astype(np.float32)))
    if span < .08*ref["mask"].sum():
        return None, dict(stats, reason="poor_spread")
    fit = _icp(src["points"], ref["points"], T, tol)
    # ICP alone can slide along flat or symmetric surfaces. Preserve tracked landmarks.
    def residual(pose):
        return np.linalg.norm(transform_points(pose, p[inlier])-q[inlier], axis=1)
    if np.quantile(residual(fit), .85) <= min(tol, np.quantile(residual(T), .85)+.002):
        T = fit
    xyz = transform_points(T, src["points"])
    d = cKDTree(ref["points"]).query(xyz)[0]
    cam = transform_points(np.linalg.inv(ref["pose"]), xyz)
    h, w = ref["mask"].shape
    pix = cam @ ref["K"].T
    x, y = np.rint(pix[:, :2] / pix[:, 2:].clip(.01)).astype(int).T
    valid = (cam[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    silhouette = cv2.dilate(ref["mask"].astype(np.uint8), np.ones((5, 5), np.uint8))
    valid &= silhouette[y.clip(0,h-1), x.clip(0,w-1)] > 0
    stats.update(overlap=float(np.mean(d <= tol)), silhouette=float(valid.mean()),
                 median_error_m=float(np.median(residual(T))), icp=bool(T is fit))
    if stats["overlap"] < .60 or stats["silhouette"] < .75 or stats["median_error_m"] > .75*tol:
        return None, dict(stats, reason="inconsistent_surface")
    return T, dict(stats, reason="accepted")
