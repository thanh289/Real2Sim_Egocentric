"""P6.3.1–2. Shared camera frame and per-instance observed surfaces."""
from __future__ import annotations

import cv2
import numpy as np

from .utils.cloud_registration import register, subset, voxelize
from .utils.ego_motion import camera_path, lift
from .utils.geometry3d import fit_table_plane_ransac, transform_points


def camera_geometry(frames, blocked, depth, valid, K, anchor):
    """Run static-landmark PnP in both directions from one identity camera."""
    n = len(frames)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], n, axis=0)
    intrinsics = np.repeat(np.median(K, axis=0)[None], n, axis=0)
    geometry = dict(T_world_from_cam=poses, intrinsics_px=intrinsics,
                    depth_scale=np.full(n,np.nan), depth_residual=np.full(n,np.nan),
                    camera_inliers=np.zeros(n, np.int32), camera_ratio=np.zeros(n),
                    camera_error_px=np.full(n, np.nan))
    for order in (slice(anchor, None), slice(anchor, None, -1)):
        if len(frames[order]) < 2:
            continue
        part = dict(depth_maps=depth[order], valid_depth_masks_bool=valid[order],
                    depth_scale=np.full(len(frames[order]),np.nan),
                    depth_residual=np.full(len(frames[order]),np.nan),
                    intrinsics_px=intrinsics[order].copy(), T_world_from_cam=poses[order].copy())
        camera_path(frames[order], blocked[order], part)
        for k in geometry:
            geometry[k][order] = part[k]
    trusted = geometry["camera_inliers"] > 0
    geometry["depth_scale"][anchor] = 1.
    trusted[anchor] = True
    # A carried-forward pose is not a measurement. Exclude it from all world fusion.
    poses[~trusted] = np.nan
    geometry["camera_valid"] = trusted
    return geometry


def _clean(mask, depth):
    """Robust depth trimming, including a tolerance for thin visible parts."""
    z = depth[mask].astype(np.float32)
    if len(z) < 12:
        return np.zeros_like(mask)
    median = np.median(z)
    mad = np.median(np.abs(z-median))
    result = mask.copy()
    result[mask] = np.abs(z-median) <= max(.015, .025*median, 5*mad)
    return result


def _scores(masks, depth, valid, target):
    scores = np.zeros(masks.shape[:2], np.float32)
    for i, track in enumerate(masks):
        for t in np.flatnonzero(target):
            m = track[t]
            area = int(m.sum())
            if area < 12:
                continue
            clean = _clean(m & valid[t], depth[t])
            n = int(clean.sum())
            if n < 12 or n < .3*area:
                continue
            clipped = clean[0].any() or clean[-1].any() or clean[:, 0].any() or clean[:, -1].any()
            scores[i,t] = np.sqrt(n)*(n/area)*(.7 if clipped else 1.)
    return scores / np.maximum(1., scores.max(axis=1, keepdims=True))


def _view(t, mask, frames, depth, valid, geometry):
    clean = _clean(mask & valid[t], depth[t])
    y, x = np.where(clean)
    ids = subset(len(x), 12000)
    x, y = x[ids], y[ids]
    pose = geometry["T_world_from_cam"][t] if geometry["camera_valid"][t] else np.eye(4)
    K = geometry["intrinsics_px"][t]
    xyz = lift(np.column_stack((x, y)), depth[t], K, pose)
    return dict(t=int(t), gray=cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY),
                points=xyz, rgb=frames[t,y,x], mask=clean, depth=depth[t], pose=pose, K=K)


def _surface_candidate(anchor, blocked, valid, depth, geom, masks, target, objects):
    """A bounded plane hypothesis only. Never use it as gravity or a camera constraint."""
    if not len(objects):
        return None
    times = np.flatnonzero(target & geom["camera_valid"])
    if len(times) < 3:
        return None
    bg = valid[anchor] & ~blocked[anchor]
    y, x = np.where(bg)
    if len(x) < max(100, .18*bg.size):
        return None
    sample = subset(len(x), 4500)
    uv = np.column_stack([x[sample], y[sample]])
    points = lift(uv, depth[anchor], geom["intrinsics_px"][anchor], np.eye(4))
    try:
        T, inliers = fit_table_plane_ransac(points[:, None], np.ones((len(points), 1), bool),
                                            dist_thresh=.012, num_iters=160)
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        return None
    fraction = float(inliers.mean())
    if fraction < .42 or T[2,3] < .12:
        return None
    n, offset = T[2,:3], T[2,3]
    # Require nearby background on the plane plus an object projecting
    # above it, with a bottom edge nearby across several trusted views.
    checked = times[subset(len(times), 7)]
    supported = []
    for obj, track in zip(objects, masks):
        count = 0
        for t in checked:
            m = track[t] & valid[t]
            if m.sum() < 40:
                continue
            pad = max(7, int(.065*min(m.shape)))
            around = cv2.dilate(m.astype(np.uint8), np.ones((pad, pad), np.uint8)).astype(bool)
            around &= valid[t] & ~blocked[t]
            if around.sum() < 50:
                continue
            def heights(region):
                yy, xx = np.where(region)
                pixels = np.column_stack([xx, yy])[subset(len(xx), 1200)]
                xyz = lift(pixels, depth[t], geom["intrinsics_px"][t], geom["T_world_from_cam"][t])
                return xyz @ n + offset
            low, high = np.percentile(heights(m), [5, 80])
            if abs(low) <= .018 and high > .025 and np.mean(abs(heights(around)) < .018) >= .5:
                count += 1
        if count >= max(3, .6*len(checked)):
            supported.append(obj["id"])
    if not supported:
        return None
    footprint = transform_points(T, points[inliers.ravel()])[:, :2]
    return dict(status="candidate", background_fraction=fraction, near_ids=supported,
                plane_world=T[2].tolist(), T_plane_from_world=T.tolist(),
                bounds_xy_m=np.percentile(footprint, [3, 97], axis=0).tolist())


def reconstruct(frames, depth, valid, intrinsics, masks, excluded, meta, indices, target,
                max_views=5, support=True):
    """Build a simultaneous scene snapshot and separate object-local reference clouds."""
    n, h, w = frames.shape[:3]
    objects = meta["objects"]
    if (masks.shape != (len(objects), n, h, w) or target.shape != (n,) or not target.any()
            or depth.shape != (n,h,w) or valid.shape != depth.shape or excluded.shape != depth.shape
            or intrinsics.shape != (n,3,3) or not np.isfinite(intrinsics).all()
            or np.any(intrinsics[:, (0,1), (0,1)] <= 0)):
        raise ValueError("Invalid geometry inputs")
    # PnP may rescale depth in place. Keep the original cache immutable.
    depth = depth.copy()
    valid = valid & np.isfinite(depth) & (depth > .05) & (depth < 20.)
    blocked = excluded | masks.any(axis=0)
    # Pixels claimed by two instances have ambiguous depth ownership.
    masks = masks & (masks.sum(axis=0, dtype=np.uint16) == 1)
    scores = _scores(masks, depth, valid, target)
    coverage = (scores > 0).sum(axis=0)
    background = (valid & ~blocked).mean(axis=(1, 2))
    texture = np.zeros(n)
    for t in np.flatnonzero(target):
        gray = cv2.cvtColor(frames[t],cv2.COLOR_RGB2GRAY)
        features = cv2.goodFeaturesToTrack(gray, 160, .008, 11,
                                         mask=(valid[t] & ~blocked[t]).astype(np.uint8))
        if features is not None:
            texture[t] = len(features)/160
    rank = coverage + .65*scores.sum(axis=0)/max(1,len(objects)) + .1*background + .2*texture
    anchor = int(np.argmax(np.where(target, rank, -np.inf)))
    geom = camera_geometry(frames, blocked, depth, valid, intrinsics, anchor)
    trusted = geom["camera_valid"]
    plane = _surface_candidate(anchor, blocked, valid, depth, geom, masks, target, objects) if support else None
    obs = np.full((len(objects), n, 3), np.nan, np.float32)
    samples = np.full((len(objects), n, 512, 3), np.nan, np.float32)
    sample_rgb = np.zeros(samples.shape, np.uint8)
    sample_counts = np.zeros((len(objects), n), np.uint16)
    refs = np.full((len(objects), 4, 4), np.nan, np.float32)
    align = np.full((len(objects), n, 4, 4), np.nan, np.float32)
    cloud, colors, offsets = [], [], [0]
    summaries = []
    scene, rgb, labels = [], [], []
    def append_scene(mask, label, cap):
        y, x = np.where(mask)
        ids = subset(len(x), cap)
        x, y = x[ids], y[ids]
        xyz = lift(np.column_stack((x,y)), depth[anchor], geom["intrinsics_px"][anchor], np.eye(4))
        scene.append(xyz.astype(np.float32))
        rgb.append(frames[anchor,y,x])
        labels.append(np.full(len(x), label, np.int32))
    append_scene(valid[anchor] & ~blocked[anchor], -1, 25000)
    for i, (obj, track) in enumerate(zip(objects, masks)):
        entry = dict(obj, status="NO_DEPTH", registrations=[], fused_views=0)
        summaries.append(entry)
        if scores[i,anchor] > 0:
            append_scene(_clean(track[anchor] & valid[anchor], depth[anchor]), i, 12000)
        entry["in_snapshot"] = bool(scores[i,anchor] > 0)
        visible = np.flatnonzero(scores[i] > 0)
        if not len(visible):
            offsets.append(offsets[-1])
            continue
        registered = np.flatnonzero((scores[i] > 0) & trusted)
        eligible = registered if len(registered) else visible
        ref_t = int(eligible[scores[i,eligible].argmax()])
        ref = _view(ref_t, track[ref_t], frames, depth, valid, geom)
        center = np.median(ref["points"], axis=0)
        if trusted[ref_t]:
            refs[i] = np.eye(4)
            refs[i,:3,3] = center
            align[i,ref_t] = np.eye(4)
        # Preserve sparse instantaneous surfaces even for nonrigid objects,
        # and keep camera-only data separate from world trajectories.
        for t in visible:
            mask = _clean(track[t] & valid[t], depth[t])
            y, x = np.where(mask)
            uv = np.column_stack((x,y))[subset(len(x), samples.shape[2])]
            k = len(uv)
            pts = lift(uv, depth[t], geom["intrinsics_px"][t], np.eye(4))
            samples[i,t,:k] = pts
            sample_counts[i,t] = k
            sample_rgb[i,t,:k] = frames[t,uv[:,1],uv[:,0]]
            if trusted[t]:
                obs[i,t] = np.median(transform_points(geom["T_world_from_cam"][t],pts),axis=0)
        points, texture = [ref["points"]], [ref["rgb"]]
        if obj["physical_type"] == "rigid" and trusted[ref_t] and max_views > 1:
            # Select high-quality views across the interval, not only adjacent frames.
            others = registered[registered != ref_t]
            for chunk in np.array_split(others, max_views-1):
                if not len(chunk):
                    continue
                t = int(chunk[scores[i,chunk].argmax()])
                view = _view(t, track[t], frames, depth, valid, geom)
                T, info = register(view, ref)
                entry["registrations"].append(dict(frame=int(indices[t]), **info))
                if T is not None:
                    align[i,t] = T
                    points.append(transform_points(T, view["points"]))
                    texture.append(view["rgb"])
        # Translation-only local frame; axes match the world (or isolated camera).
        size = float(np.clip(np.median(ref["depth"][ref["mask"]])/ref["K"][0,0]*1.5, .001, .008))
        xyz, color = voxelize(np.vstack(points)-center, np.vstack(texture), size, 16000)
        cloud.append(xyz)
        colors.append(color)
        offsets.append(offsets[-1]+len(xyz))
        extent = np.ptp(np.percentile(xyz,[1,99],axis=0),axis=0)
        entry.update(status="WORLD" if trusted[ref_t] else "CAMERA_ONLY",
                     ref_depth_fraction=round(float(ref["mask"].sum()/track[ref_t].sum()),4),
                     ref_index=ref_t, ref_frame=int(indices[ref_t]), point_count=len(xyz),
                     ref_center_m=center.tolist(), observed_extent_m=extent.tolist(),
                     visible_frames=len(visible), world_frames=len(registered),
                     fused_views=len(points), voxel_m=size,
                     quality="limited" if len(xyz)<60 or not trusted[ref_t] else
                             "multi_view" if len(points)>1 else "single_view")
    errors = geom["camera_error_px"]
    report = dict(video=meta["video"], version="6.3.2", objects=summaries,
                  anchor_index=anchor, anchor_frame=int(indices[anchor]), support_plane=plane,
                  scale_range=np.nanpercentile(geom["depth_scale"],[0,100]).tolist(),
                  target_frames=int(target.sum()), trusted_frames=int((target & trusted).sum()),
                  median_reprojection_px=float(np.nanmedian(errors)) if np.isfinite(errors).any() else None,
                  world="anchor camera OpenCV XYZ right/down/forward, metres")
    arrays = dict(**geom, orig_frame_indices=indices, target_mask=target, view_scores=scores,
                  samples_cam=samples, samples_rgb=sample_rgb, sample_counts=sample_counts,
                  scene_xyz=np.vstack(scene), scene_rgb=np.vstack(rgb), scene_labels=np.concatenate(labels),
                  xyz_local=np.vstack(cloud) if cloud else np.empty((0,3),np.float32),
                  rgb=np.vstack(colors) if colors else np.empty((0,3),np.uint8),
                  offsets=np.asarray(offsets), T_world_from_local=refs,
                  T_ref_world_from_world=align, observed_centers_world=obs)
    return arrays, report
