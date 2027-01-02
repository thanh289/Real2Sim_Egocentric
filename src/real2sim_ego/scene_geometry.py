"""P6.3.6. Shared camera frame and per-instance observed surfaces."""
from __future__ import annotations

import cv2
import numpy as np

from .utils.cloud_registration import keyframes, pixel_subset, register
from .utils.cloud_quality import assess, component_labels, fuse
from .utils.track_identity import screen_track
from .utils.scene_checks import check_camera, support_candidates
from .utils.ego_motion import camera_path, lift
from .utils.geometry3d import transform_points

VERSION = "6.3.6"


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


def _scores(masks, depth, valid, target, excluded, intrinsics):
    """Estimate completeness from visible span, occlusion and local temporal agreement."""
    scores = np.zeros(masks.shape[:2], np.float32)
    attributes = np.zeros((*scores.shape,5),np.float32)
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
            x,y,w,h = cv2.boundingRect(clean.astype(np.uint8))
            clipped = x==0 or y==0 or x+w==m.shape[1] or y+h==m.shape[0]
            crop = clean[y:y+h,x:x+w].astype(np.uint8)
            _,_,stats,_ = cv2.connectedComponentsWithStats(crop)
            coherence = float(stats[1:,cv2.CC_STAT_AREA].max()/n)
            hull = np.zeros_like(crop)
            cv2.fillConvexPoly(hull,cv2.convexHull(cv2.findNonZero(crop)),1)
            hidden = np.count_nonzero(hull & ~crop & excluded[t,y:y+h,x:x+w])/max(1,int(hull.sum()))
            # The projected major axis retains evidence of a narrow extremity
            # even when two pieces are separated by a gripping hand.
            yy,xx = np.where(crop)
            ids = pixel_subset(xx,yy,512)
            xy = np.column_stack((xx[ids],yy[ids])).astype(float)
            xy -= xy.mean(0)
            axis = np.linalg.eigh(xy.T@xy)[1][:,-1]
            length = np.ptp(np.percentile(xy@axis,[1,99]))
            metres = max(1,length)*np.median(depth[t][clean])/intrinsics[t,0,0]
            attributes[i,t,:3] = [metres,hidden,coherence]
            scores[i,t] = (n**.35*(n/area)*(.65 if clipped else 1.)
                           *(.65+.35*coherence)*(1-.55*hidden))
    return scores / np.maximum(1e-6, scores.max(axis=1,keepdims=True)), attributes


def _reference_scores(scores, attributes, objects, geom):
    """Use metric spans only after drift correction, independently of anchor selection."""
    scale = np.where(np.isfinite(geom["depth_scale"]),geom["depth_scale"],1.)
    attributes[:,:,0] *= scale[None,:]
    for i in range(len(objects)):
        sampled = np.flatnonzero((scores[i]>0) & geom["fusion_valid"])
        seen = sampled if len(sampled) else np.flatnonzero(scores[i]>0)
        if not len(seen):
            continue
        spans = attributes[i,:,0]
        typical = max(1e-6,float(np.percentile(spans[seen],85)))
        rigid = objects[i]["physical_type"]=="rigid"
        for t in seen:
            # Do not reward isolated large mask leaks or penalize an entire
            # sequence of valid smaller views due to a single large outlier.
            neighbors = seen[(abs(seen-t)<=3) & (seen!=t)]
            consistency = 1.
            if len(neighbors)>=2:
                local = np.median(spans[neighbors])
                consistency = min(local,spans[t])/max(local,spans[t],1e-6)
            completeness = min(1.,spans[t]/typical)
            attributes[i,t,3:] = [completeness,consistency]
            weight = .5 if rigid else .15
            scores[i,t] *= (1-weight*(1-completeness))*(1-.35*(1-consistency))
            if rigid and attributes[i,t,2] < .90:
                scores[i,t] *= .62
    return scores / np.maximum(1e-6, scores.max(axis=1,keepdims=True))


def _view(t, mask, frames, depth, valid, geometry):
    clean = _clean(mask & valid[t], depth[t])
    y, x = np.where(clean)
    ids = pixel_subset(x, y, 12000)
    x, y = x[ids], y[ids]
    pose = geometry["T_world_from_cam"][t] if geometry["camera_valid"][t] else np.eye(4)
    K = geometry["intrinsics_px"][t]
    xyz = lift(np.column_stack((x, y)), depth[t], K, pose)
    return dict(t=int(t), gray=cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY),
                points=xyz, rgb=frames[t,y,x], mask=clean, target_mask=mask, depth=depth[t], pose=pose, K=K)


def _reference(eligible, scores, attributes, rigid, track, frames, depth, valid, geom):
    """Retry split surfaces without replacing a large partial view by a tiny crop."""
    ranked = eligible[np.argsort(-scores[eligible], kind="stable")]
    best = None
    attempts = []
    for t in ranked[:4]:
        if scores[t] < .60*scores[ranked[0]]:
            break
        view = _view(t,track[t],frames,depth,valid,geom)
        size = float(np.clip(np.median(depth[t][view["mask"]])/view["K"][0,0]*1.5, .001, .008))
        mass = np.bincount(component_labels(view["points"],size))/len(view["points"])
        split = (mass>=.05).sum()>=2 or mass.max()<.90 or attributes[t,2]<.90
        attempts.append(dict(index=int(t), largest_fraction=float(mass.max()), split=bool(split)))
        if best is None:
            best = view, size
        if not rigid:
            break
        if not split and attributes[t,0]>=.72*attributes[ranked[0],0]:
            best = view, size
            break
    return best[0], best[1], attempts


def _align(view, ref, track, frames, valid, depth, usable, indices):
    """Retry a failed long-baseline match on a short chain of trusted frames."""
    T, info = register(view,ref)
    start, stop = view["t"], ref["t"]
    step = 1 if stop > start else -1
    intermediate = np.arange(start+step, stop, step)
    if (T is None and len(intermediate) and usable[intermediate].all()
            and info["reason"] in ("few_matches","weak_consensus","poor_spread")):
        cuts = np.linspace(start, stop, min(6,abs(stop-start)+1)).round().astype(int)[1:-1]
        via = [dict(mask=_clean(track[t] & valid[t],depth[t]),
                    gray=cv2.cvtColor(frames[t],cv2.COLOR_RGB2GRAY)) for t in cuts]
        T, chained = register(view,ref,via)
        info = dict(chained, direct_reason=info["reason"], via=indices[cuts].tolist())
    return T, info


def reconstruct(frames, depth, valid, intrinsics, masks, excluded, meta, indices, target,
                max_views=5, support=True, comparisons=None):
    """Build a simultaneous scene snapshot and separate object-local reference clouds."""
    n, h, w = frames.shape[:3]
    objects = meta["objects"]
    indices = np.asarray(indices)
    if (indices.shape != (n,) or masks.shape != (len(objects), n, h, w) or target.shape != (n,) or not target.any()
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
    scores, attributes = _scores(masks, depth, valid, target, excluded, intrinsics)
    evidence = {t["source_id"]:v.get("evidence_frame") for t in meta.get("tracks",[])
                if t.get("decision")=="KEEP" and (v:=t.get("verification"))
                and v.get("verdict")=="match" and v.get("confidence") in ("medium","high")}
    identities = []
    for i, obj in enumerate(objects):
        keep, identity = screen_track(frames, masks[i], scores[i], attributes[i], indices,
                                      evidence.get(obj.get("source_id")))
        identities.append(identity)
        scores[i,~keep] = 0.
        masks[i,~keep] = False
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
    camera = check_camera(geom, depth, valid, blocked, target, anchor, indices)
    usable = geom["fusion_valid"]
    scores = _reference_scores(scores, attributes, objects, geom)
    planes, checks = support_candidates(objects, masks, scores, blocked, depth, valid,
                                         geom, target, indices) if support else ([], {})
    obs = np.full((len(objects), n, 3), np.nan, np.float32)
    samples = np.full((len(objects), n, 512, 3), np.nan, np.float32)
    sample_rgb = np.zeros(samples.shape, np.uint8)
    sample_counts = np.zeros((len(objects), n), np.uint16)
    refs = np.full((len(objects), 4, 4), np.nan, np.float32)
    ref_masks = np.zeros((len(objects), h, (w+7)//8), np.uint8)
    align = np.full((len(objects), n, 4, 4), np.nan, np.float32)
    cloud, colors, offsets = [], [], [0]
    summaries = []
    scene, rgb, labels = [], [], []
    def append_scene(mask, label, cap):
        y, x = np.where(mask)
        ids = pixel_subset(x, y, cap)
        x, y = x[ids], y[ids]
        xyz = lift(np.column_stack((x,y)), depth[anchor], geom["intrinsics_px"][anchor], np.eye(4))
        scene.append(xyz.astype(np.float32))
        rgb.append(frames[anchor,y,x])
        labels.append(np.full(len(x), label, np.int32))
    append_scene(valid[anchor] & ~blocked[anchor], -1, 25000)
    for i, (obj, track) in enumerate(zip(objects, masks)):
        entry = dict(obj, status="NO_DEPTH", registrations=[], fused_views=0, identity=identities[i],
                     geometry_grade="insufficient", quality="limited", quality_flags=["no_depth"])
        summaries.append(entry)
        if scores[i,anchor] > 0:
            append_scene(_clean(track[anchor] & valid[anchor], depth[anchor]), i, 12000)
        entry["in_snapshot"] = bool(scores[i,anchor] > 0)
        visible = np.flatnonzero(scores[i] > 0)
        if not len(visible):
            offsets.append(offsets[-1])
            continue
        registered = np.flatnonzero((scores[i] > 0) & trusted)
        candidates = registered[usable[registered]]
        eligible = candidates if len(candidates) else registered if len(registered) else visible
        ref, size, attempts = _reference(eligible, scores[i], attributes[i],
                                         obj["physical_type"]=="rigid", track, frames, depth, valid, geom)
        ref_t = ref["t"]
        ref_masks[i] = np.packbits(ref["mask"],axis=-1)
        entry["reference_attempts"] = attempts
        entry["reference"] = dict(zip(("visible_span_m","occluded_fraction","coherence",
                                       "relative_span","temporal_consistency"),
                                      attributes[i,ref_t].tolist()))
        center = np.median(ref["points"], axis=0)
        if trusted[ref_t]:
            refs[i] = np.eye(4)
            refs[i,:3,3] = center
            align[i,ref_t] = np.eye(4)
        # Preserve sparse instantaneous surfaces even for nonrigid objects,
        # and keep camera-only data separate from world trajectories.
        spans = []
        for t in visible:
            mask = _clean(track[t] & valid[t], depth[t])
            y, x = np.where(mask)
            uv = np.column_stack((x,y))[pixel_subset(x, y, samples.shape[2])]
            k = len(uv)
            pts = lift(uv, depth[t], geom["intrinsics_px"][t], np.eye(4))
            samples[i,t,:k] = pts
            sample_counts[i,t] = k
            sample_rgb[i,t,:k] = frames[t,uv[:,1],uv[:,0]]
            if usable[t]:
                # Rotation-invariant proxy for diameter of the visible part.
                delta = pts-pts.mean(axis=0)
                radius = np.linalg.norm(delta,axis=1)
                width = np.linalg.svd(delta,compute_uv=False)[1]/np.sqrt(len(pts))
                spans.append((2*np.percentile(radius,95),width))
            if trusted[t]:
                obs[i,t] = np.median(transform_points(geom["T_world_from_cam"][t],pts),axis=0)
        aligned = []
        if obj["physical_type"] == "rigid" and usable[ref_t] and max_views > 1:
            for t in keyframes(candidates,ref_t,scores[i],obs[i],geom["T_world_from_cam"],max_views):
                view = _view(t,track[t],frames,depth,valid,geom)
                T, info = _align(view,ref,track,frames,valid,depth,usable & (scores[i]>0),indices)
                info["frame"] = int(indices[t])
                entry["registrations"].append(info)
                if T is not None:
                    align[i,t] = T
                    aligned.append((t,transform_points(T,view["points"]),view["rgb"],info))
        comparison = {} if comparisons is not None else None
        xyz, color, fusion = fuse(ref,aligned,center,size,comparison)
        if comparison:
            comparisons[i] = comparison
        fusion["used_frames"] = [int(indices[t]) for t in fusion["used_frames"]]
        cloud.append(xyz)
        colors.append(color)
        offsets.append(offsets[-1]+len(xyz))
        extent = np.ptp(np.percentile(xyz,[1,99],axis=0),axis=0)
        entry.update(status="WORLD" if trusted[ref_t] else "CAMERA_ONLY",
                     ref_depth_fraction=round(float(ref["mask"].sum()/track[ref_t].sum()),4),
                     ref_index=ref_t, ref_frame=int(indices[ref_t]), point_count=len(xyz),
                     ref_center_m=center.tolist(), observed_extent_m=extent.tolist(),
                     visible_frames=len(visible), world_frames=len(registered),
                     aligned_views=1+len(aligned), fused_views=len(fusion["used_frames"]),
                     fusion=fusion, voxel_m=size)
        assess(entry,track,excluded[ref_t],usable[ref_t],spans,len(xyz),size,fusion)
    errors = geom["camera_error_px"]
    report = dict(video=meta["video"], version=VERSION, objects=summaries,
                  support_only=bool(meta.get("support_only",False)),
                  missing_boxes=meta.get("missing_boxes",[]),
                  anchor_index=anchor, anchor_frame=int(indices[anchor]), support_plane=planes[0] if planes else None,
                  support_planes=planes, support_checks=checks, camera_checks=camera,
                  scale_range=np.nanpercentile(geom["depth_scale"],[0,100]).tolist(),
                  target_frames=int(target.sum()), trusted_frames=int((target & trusted).sum()),
                  median_reprojection_px=float(np.nanmedian(errors)) if np.isfinite(errors).any() else None,
                  world="anchor camera OpenCV XYZ right/down/forward, metres")
    arrays = dict(**geom, orig_frame_indices=indices, target_mask=target, view_scores=scores,
                  samples_cam=samples, samples_rgb=sample_rgb, sample_counts=sample_counts,
                  scene_xyz=np.vstack(scene), scene_rgb=np.vstack(rgb), scene_labels=np.concatenate(labels),
                  xyz_local=np.vstack(cloud) if cloud else np.empty((0,3),np.float32),
                  rgb=np.vstack(colors) if colors else np.empty((0,3),np.uint8),
                  offsets=np.asarray(offsets), T_world_from_local=refs, ref_masks_packed=ref_masks,
                  T_ref_world_from_world=align, observed_centers_world=obs)
    return arrays, report
