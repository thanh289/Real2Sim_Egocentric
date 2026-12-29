"""Align visible MANO samples with metric depth without resizing the hand."""
import cv2
import numpy as np
from scipy.ndimage import median_filter

from .geometry3d import transform_points


def project(p, K):
    return p[..., :2] / p[..., 2:].clip(.01) * K.diagonal()[:2] + K[:2, 2]


def visible_depth(vertices, faces, K, shape):
    """Perspective-correct triangle z-buffer. Without topology, use visible vertex samples."""
    h, w = shape
    zbuf = np.full(shape, np.inf, np.float32)
    uv = project(vertices, K)
    x, y = np.rint(uv).astype(int).T
    keep = (vertices[:, 2] > .05) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    np.minimum.at(zbuf, (y[keep], x[keep]), vertices[keep, 2])
    if faces is None or not np.size(faces):
        return zbuf
    tri = np.asarray(faces, int).reshape(-1, 3)
    tri = tri[(tri.min(1) >= 0) & (tri.max(1) < len(vertices))]
    tri = tri[(vertices[tri, 2] > .05).all(1)]
    # Evaluate only pixels inside each triangle's screen-space bounding rectangle.
    for start in range(0, len(tri), 128):
        ids = tri[start:start+128]
        xy = uv[ids]
        lo = np.maximum(0, np.ceil(xy.min(1)).astype(int))
        hi = np.minimum([w-1,h-1], np.floor(xy.max(1)).astype(int))
        span = (hi-lo+1).clip(0)
        count = span.prod(1)
        count[count > 65536] = 0
        idx = np.repeat(np.arange(len(count)), count)
        if not len(idx):
            continue
        offset = np.arange(len(idx)) - (count.cumsum()-count)[idx]
        px = lo[idx,0] + offset % span[idx,0]
        py = lo[idx,1] + offset // span[idx,0]
        a, b, c = xy[idx].transpose(1,0,2)
        dx, dy = px-a[:,0], py-a[:,1]
        bx, by = (b-a).T
        cx, cy = (c-a).T
        det = bx*cy - by*cx
        det[np.abs(det) < 1e-7] = np.nan
        u = (dx*cy-dy*cx)/det
        v = (dy*bx-dx*by)/det
        ok = (u >= 0) & (v >= 0) & (u+v <= 1)
        za, zb, zc = vertices[ids[idx[ok]],2].T
        d = 1 / ((1-u[ok]-v[ok])/za + u[ok]/zb + v[ok]/zc)
        np.minimum.at(zbuf, (py[ok],px[ok]), d)
    return zbuf


def align_cam_hand_to_moge_table(verts_cam, joints_cam, valid_frames, hand_masks_2d,
                                depth_maps_m, valid_depth_masks, T_world_from_cam,
                                smooth_window=5, *, intrinsics_px, faces=None, diagnostics=None):
    n = len(verts_cam)
    raw = np.full(n, np.nan)
    stats = np.full((n, 6), np.nan, np.float32)
    valid = np.asarray(valid_frames, bool)
    for t in np.flatnonzero(valid):
        verts = verts_cam[t]
        z = visible_depth(verts, faces, intrinsics_px[t], hand_masks_2d.shape[1:])
        depth = depth_maps_m[t].astype(np.float32)
        region = cv2.erode(hand_masks_2d[t].astype(np.uint8), np.ones((5,5),np.uint8)) > 0
        region &= valid_depth_masks[t] & np.isfinite(depth) & (depth > .1)
        visible = np.isfinite(z)
        use = visible & region
        stats[t,0] = use.sum() / max(1, visible.sum())
        if region.any():
            stats[t,1] = np.median(depth[region])
        if use.sum() < 20 or stats[t,0] < .15:
            continue
        residual = depth[use] - z[use]
        delta = np.median(residual)
        mad = np.median(np.abs(residual - delta))
        stats[t,2:4] = np.median(depth[use]), mad
        if mad < .055 and abs(delta) < .4:
            raw[t] = delta

    good = np.flatnonzero(np.isfinite(raw))
    correction = np.zeros(n)
    if len(good):
        grid = np.arange(n)
        interp = np.interp(grid, good, raw[good])
        from scipy.ndimage import distance_transform_edt
        near = distance_transform_edt(~np.isfinite(raw))
        correction = median_filter(interp, size=smooth_window, mode="nearest") * np.clip(1-(near-3)/5, 0, 1)
    vw, jw = np.zeros_like(verts_cam), np.zeros_like(joints_cam)
    for t in np.flatnonzero(valid):
        center = np.median(verts_cam[t], axis=0)
        dz = max(correction[t], .06 - verts_cam[t,:,2].min())
        shift = center * (dz / max(.05, center[2]))
        corrected = joints_cam[t] + shift
        stats[t,4] = dz
        K = intrinsics_px[t]
        stats[t,5] = np.median(np.linalg.norm(project(corrected,K)-project(joints_cam[t],K),axis=1))
        vw[t] = transform_points(T_world_from_cam[t], verts_cam[t]+shift)
        jw[t] = transform_points(T_world_from_cam[t], corrected)
    if diagnostics is not None:
        diagnostics.update(samples=stats, observed=np.isfinite(raw))
    return vw, jw


def hand_summary(diag, joints, valid):
    stats = diag["samples"]
    def median(col, factor):
        v = stats[:,col]
        return round(float(np.nanmedian(v))*factor, 3) if np.isfinite(v).any() else None
    bone = np.linalg.norm(joints[np.asarray(valid,bool),9] - joints[np.asarray(valid,bool),0], axis=1)
    return dict(observed_frames=int(diag["observed"].sum()), scale=1.,
                median_overlap=median(0,1), median_arm_depth_mm=median(1,1000),
                median_visible_depth_mm=median(2,1000), median_depth_correction_mm=median(4,1000),
                median_projection_shift_px=median(5,1),
                wrist_middle_length_cv_pct=float(100*bone.std()/bone.mean()) if len(bone) and bone.mean() > 1e-6 else None)
