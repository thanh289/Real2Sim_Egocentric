"""NB2c confidence checks in the anchor camera frame. No gravity or table prior."""
from collections import Counter

import cv2
import numpy as np

from .cloud_registration import pixel_subset, subset
from .ego_motion import lift
from .geometry3d import fit_table_plane_ransac, transform_points


def _points(mask, depth, K, pose, limit):
    y, x = np.where(mask)
    ids = pixel_subset(x, y, limit)
    return lift(np.column_stack((x[ids], y[ids])), depth, K, pose)


def _angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))))


def check_camera(geom, depth, valid, blocked, target, anchor, indices):
    """Cross-check poses on dense background samples independent of the LK features."""
    poses, K = geom["T_world_from_cam"], geom["intrinsics_px"]
    measured = geom["camera_valid"]
    n, h, w = depth.shape
    residual = np.full(n, np.nan)
    jitter = np.full(n, np.nan)
    angular = np.full(n, np.nan)
    suspect = np.zeros(n, bool)
    for t in sorted(np.flatnonzero(measured & target), key=lambda i: abs(i-anchor)):
        # Work outwards. A single bad depth map should not also convict its neighbor.
        step = int(np.sign(anchor-t))
        u = t + step
        if suspect[u]:
            u += step
        if t != anchor and measured[u] and target[u] and not suspect[u]:
            points = _points(valid[u] & ~blocked[u], depth[u], K[u], poses[u], 1800)
            cam = (points-poses[t,:3,3]) @ poses[t,:3,:3]
            uv = cam @ K[t].T
            x,y = np.rint(uv[:,:2]/uv[:,2:].clip(.01)).astype(int).T
            ok = (cam[:,2] > .1) & (x>=0) & (x<w) & (y>=0) & (y<h)
            ok &= (valid[t] & ~blocked[t])[y.clip(0,h-1),x.clip(0,w-1)]
            if ok.sum() >= max(80, .25*len(cam)):
                residual[t] = np.median(abs(depth[t,y[ok],x[ok]]/cam[ok,2] - 1))
                suspect[t] = residual[t] > .075
        if 0 < t < n-1 and (target[t-1:t+2] & measured[t-1:t+2]).all():
            a,b,c = poses[t-1:t+2].astype(float)
            jitter[t] = np.linalg.norm(b[:3,3] - .5*(a[:3,3]+c[:3,3]))
            before = a[:3,:3].T @ b[:3,:3]
            after = b[:3,:3].T @ c[:3,:3]
            angular[t] = .5*_angle(before.T @ after)
    # Sudden egomotion may be real. A sharp turn alone never invalidates a pose.
    spikes = (jitter > .035) | (angular > 6.)
    suspect |= spikes & ((residual > .04) | (geom["depth_residual"] > .045))
    suspect[anchor] = False
    geom.update(background_residual=residual, camera_jitter_m=jitter, camera_jitter_deg=angular,
                camera_suspect=suspect, fusion_valid=measured & ~suspect)
    def p90(values):
        x = values[target & np.isfinite(values)]
        return float(np.percentile(x,90)) if len(x) else None
    return dict(background_p90=p90(residual), compared_frames=int(np.isfinite(residual).sum()),
                landmark_p90=p90(geom["depth_residual"]), jitter_m_p90=p90(jitter),
                jitter_deg_p90=p90(angular), spike_frames=indices[spikes].tolist(),
                suspect_frames=indices[suspect].tolist(), usable_frames=int((geom["fusion_valid"] & target).sum()))


def _local_fit(t, mask, blocked, depth, valid, geom):
    """Fit the background in an annulus around a visible object, in camera coordinates."""
    mask = mask & valid[t]
    area = int(mask.sum())
    if area < 40:
        return None, "few_object_pixels"
    pad = int(np.clip(.24*np.sqrt(area), 8, .14*min(mask.shape)))
    kernel = np.ones((2*pad+1,)*2, np.uint8)
    near = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    near &= ~cv2.dilate(mask.astype(np.uint8), np.ones((5,5),np.uint8)).astype(bool)
    around = near & valid[t] & ~blocked[t]
    if around.sum() < max(80, .22*near.sum()):
        return None, "few_neighbors"
    K, pose = geom["intrinsics_px"][t], geom["T_world_from_cam"][t]
    bg = _points(around, depth[t], K, np.eye(4), 1800)
    z = np.median(bg[:,2])
    tol = float(np.clip(.012*z, .006, .018))
    try:
        T, inliers = fit_table_plane_ransac(bg[:,None], np.ones((len(bg),1),bool),
                                             dist_thresh=tol, num_iters=72)
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        return None, "fit_failed"
    fraction = float(inliers.mean())
    if fraction < .48 or T[2,3] < .12*z:
        return None, "weak_plane"
    footprint = bg[inliers.ravel()]
    # Reject lines or narrow depth edges mistaken for a support patch.
    spread = np.linalg.svd(footprint-footprint.mean(0), compute_uv=False)/np.sqrt(len(footprint))
    if spread[1] < tol:
        return None, "narrow_patch"
    pts = _points(mask, depth[t], K, np.eye(4), 1200)
    heights = pts @ T[2,:3] + T[2,3]
    low, high = np.percentile(heights,[5,80])
    if not (-1.5*tol <= low <= 1.8*tol and high > 2*tol and high-low > tol):
        return None, "no_contact_evidence"
    return dict(T=T @ np.linalg.inv(pose), fraction=fraction, tol=tol,
                points=transform_points(pose,footprint), t=int(t)), "candidate"


def _agrees(a, b):
    if np.dot(a["T"][2,:3], b["T"][2,:3]) < .985:
        return False
    for x,y in ((a,b),(b,a)):
        distances = x["points"] @ y["T"][2,:3] + y["T"][2,3]
        if np.median(abs(distances)) > 1.6*max(x["tol"],y["tol"]):
            return False
    return True


def support_candidates(objects, masks, scores, blocked, depth, valid, geom, target, indices):
    """Keep separate patches for different surfaces. Merge only adjacent coplanar patches."""
    groups, checks = [], {}
    for obj, track, score in zip(objects, masks, scores):
        times = np.flatnonzero(target & geom["fusion_valid"] & (score>0))
        times = times[subset(len(times),7)]
        reasons = Counter()
        fits = []
        for t in times:
            fit, why = _local_fit(t,track[t],blocked,depth,valid,geom)
            reasons[why] += 1
            if fit is not None:
                fits.append(fit)
        checks[obj["id"]] = check = dict(checked=len(times), evidence=dict(reasons))
        if len(fits)<3:
            check["reason"] = "insufficient_evidence"
            continue
        best = max(fits, key=lambda a: (sum(_agrees(a,b) for b in fits),a["fraction"]))
        consistent = [b for b in fits if _agrees(best,b)]
        if len(consistent) < max(3, .5*len(times)):
            check["reason"] = "inconsistent_plane"
            continue
        fraction = float(np.mean([b["fraction"] for b in consistent]))
        confidence = fraction*len(consistent)/len(times)
        check.update(reason="candidate", confidence=confidence,
                     frames=[int(indices[b["t"]]) for b in consistent])
        for group in groups:
            if not _agrees(group["fit"],best):
                continue
            xy = transform_points(group["fit"]["T"],best["points"])[:,:2]
            lo,hi = np.percentile(xy,[3,97],axis=0)
            if np.all(lo <= group["hi"]+.03) and np.all(hi >= group["lo"]-.03):
                group["lo"] = np.minimum(group["lo"], lo)
                group["hi"] = np.maximum(group["hi"], hi)
                group["ids"].append(obj["id"])
                group["confidence"] = min(group["confidence"],confidence)
                break
        else:
            xy = transform_points(best["T"],best["points"])[:,:2]
            lo,hi = np.percentile(xy,[3,97],axis=0)
            groups.append(dict(fit=best,lo=lo,hi=hi,ids=[obj["id"]],confidence=confidence))
    planes = []
    for g in groups:
        fit = g["fit"]
        planes.append(dict(status="candidate", near_ids=g["ids"], confidence=g["confidence"],
                           background_fraction=fit["fraction"], plane_world=fit["T"][2].tolist(),
                           T_plane_from_world=fit["T"].tolist(),
                           bounds_xy_m=[g["lo"].tolist(),g["hi"].tolist()]))
    return sorted(planes,key=lambda p:-p["confidence"]), checks
