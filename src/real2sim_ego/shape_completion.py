"""Rigid object completion experiments. All geometric evidence stays in NB2c local metres."""
from __future__ import annotations

from itertools import permutations, product

import cv2
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from .scene_assets import build_asset
from .scene_geometry import _clean
from .utils.cloud_registration import pixel_subset, voxelize
from .utils.ego_motion import lift
from .utils.geometry3d import transform_points


def project(xyz, local_to_cam, K, shape):
    cam = transform_points(local_to_cam, xyz)
    pix = cam @ K.T
    x,y = np.rint(pix[:,:2]/pix[:,2:].clip(.001)).astype(int).T
    h,w = shape
    inside = (cam[:,2]>.05) & (x>=0) & (x<w) & (y>=0) & (y<h)
    return x.clip(0,w-1), y.clip(0,h-1), cam[:,2], inside


def square_crop(rgb, mask, side=512):
    """Keep the full silhouette, including disconnected visible parts, and no hand RGB."""
    x,y,w,h = cv2.boundingRect(mask.astype(np.uint8))
    if not w or not h:
        raise ValueError("Empty object crop")
    scale = side*.85/max(w,h)
    M = np.array([[scale,0,side/2-scale*(x+w/2)], [0,scale,side/2-scale*(y+h/2)]])
    rgba = np.dstack((rgb*mask[...,None],mask.astype(np.uint8)*255))
    return cv2.warpAffine(rgba,M,(side,side),flags=cv2.INTER_NEAREST)


def _views(data, i, ref):
    # Alignments map world(t) to world(ref), including motion of the object.
    aligned = data["T_ref_world_from_world"][i] @ data["T_world_from_cam"]
    usable = (data["target_mask"].astype(bool) & data["fusion_valid"].astype(bool)
              & (data["view_scores"][i]>0) & np.isfinite(aligned).all(axis=(1,2)))
    if not usable[ref]:
        raise ValueError("Invalid NB2c reference pose")
    return {int(t):np.linalg.inv(aligned[t]) @ data["T_world_from_local"][i]
            for t in np.flatnonzero(usable)}


def recover(data, meta, i, frames, masks, hands, depth=None):
    """Reproject observed points under occluders. Never fill ordinary background.

    Depth, when available, must already be corrected by NB2c depth_scale.
    Without it use only the metric samples stored by NB2c, with no interpolation.
    """
    obj = meta["objects"][i]
    ref, pitch = obj["ref_index"], obj["voxel_m"]
    views = _views(data,i,ref)
    K = data["intrinsics_px"]
    a,b = data["offsets"][i:i+2]
    xyz, rgb = data["xyz_local"][a:b], data["rgb"][a:b]
    shape = hands.shape[1:]
    counts = masks.sum(axis=0,dtype=np.uint16)
    visible = masks[i] & ~hands & (counts==1)
    hidden = hands | (counts>masks[i])
    base = visible[ref]
    # Reject detached regions far beyond the observed object's scale.
    x,y,w,h = cv2.boundingRect(base.astype(np.uint8))
    if not w or not h:
        raise ValueError("No exclusive reference mask")
    radius = max(2,.25*max(w,h))
    allowed = hidden[ref] & (cv2.distanceTransform((~base).astype(np.uint8),cv2.DIST_L2,5)<=radius)
    tol = max(.004,3*pitch)
    tree = cKDTree(xyz)
    sources = []
    for t,cam in views.items():
        if t==ref or not allowed.any():
            continue
        if depth is None:
            points = data["samples_cam"][i,t,:data["sample_counts"][i,t]]
            u,v,_,ok = project(points,np.eye(4),K[t],shape)
            clean = ok & visible[t,v,u]
            pts = transform_points(np.linalg.inv(cam),points[clean])
            colors = frames[t,v[clean],u[clean]]
        else:
            clean = _clean(visible[t] & (depth[t]>.05) & (depth[t]<20),depth[t])
            v,u = np.where(clean)
            ids = pixel_subset(u,v,40000)
            pts = lift(np.column_stack((u[ids],v[ids])),depth[t],K[t],np.linalg.inv(cam))
            colors = frames[t,v[ids],u[ids]]
        if len(pts)<12:
            continue
        u,v,z,ok = project(pts,views[ref],K[ref],shape)
        # Check alignment on the portion also visible in the reference.
        overlap = ok & base[v,u]
        if overlap.sum()<max(8,.35*len(pts)):
            continue
        errors = tree.query(pts[overlap])[0]
        if np.median(errors)>tol:
            continue
        keep = ok & allowed[v,u]
        if depth is not None:
            d = depth[ref,v,u]
            keep &= (d<=.05) | (z>=d-tol)
        # Veto both empty space and incompatible visible surface depths.
        for j,other in views.items():
            if j in (ref,t) or not keep.any():
                continue
            ids = np.flatnonzero(keep)
            q,r,dz,inside = project(pts[ids],other,K[j],shape)
            seen = visible[j,r,q]
            conflict = ~seen & ~hidden[j,r,q]
            if depth is not None:
                d = depth[j,r,q]
                conflict |= (d>.05) & ((dz<d-tol) | (seen & (dz>d+tol)))
            keep[ids[inside & conflict]] = False
        if keep.any():
            sources.append((pts[keep],colors[keep],np.full(keep.sum(),t)))
    recovered = np.zeros_like(base)
    image = frames[ref].copy()
    extra, color, times = np.empty((0,3)),np.empty((0,3),np.uint8),np.empty(0,int)
    if sources:
        pts,colors,t = map(np.concatenate,zip(*sources))
        u,v,z,_ = project(pts,views[ref],K[ref],shape)
        # Z-buffer, then discard single-pixel speckle. No paint beyond observed rays.
        order = np.argsort(z,kind="stable")
        ids = order[np.unique((v*shape[1]+u)[order],return_index=True)[1]]
        hit = np.zeros_like(base,dtype=np.uint8)
        hit[v[ids],u[ids]] = 1
        nearby = cv2.boxFilter(hit,-1,(7,7),normalize=False,borderType=cv2.BORDER_CONSTANT)
        ids = ids[nearby[v[ids],u[ids]]>=3]
        extra,color,times = pts[ids],colors[ids],t[ids]
        recovered[v[ids],u[ids]] = True
        image[v[ids],u[ids]] = color
    mask = base | recovered
    result = dict(views=[int(data["orig_frame_indices"][t]) for t in views],
                  visible_px=int(base.sum()),added_px=len(extra),
                  depth_source="cache" if depth is not None else "samples_cam")
    measurement = dict(xyz=xyz,rgb=rgb,extra=extra,extra_rgb=color,mask=mask,
                       recovered=recovered,cam=views[ref],K=K[ref],hidden=hidden[ref],
                       pitch=pitch,source_frames=data["orig_frame_indices"][times])
    result["contributors"] = np.unique(measurement["source_frames"]).tolist()
    return measurement,result,square_crop(image,mask)


def observed_mesh(data, meta, i, m):
    """Re-mesh the expanded visible patch as an independent visual proposal."""
    obj = meta["objects"][i]
    more,colors = voxelize(m["extra"],m["extra_rgb"],obj["voxel_m"],12000)
    xyz = np.vstack((m["xyz"],more))
    rgb = np.vstack((m["rgb"],colors))
    patch = dict(data,offsets=[0,len(xyz)],xyz_local=xyz,rgb=rgb,
                 ref_masks_packed=np.packbits(m["mask"][None],axis=-1),
                 T_world_from_local=data["T_world_from_local"][i:i+1])
    return build_asset(patch,dict(meta,objects=[obj]),0)


def compare_surface(mesh, m):
    """Compare all candidates on identical original and newly observed points."""
    samples,_ = trimesh.sample.sample_surface(mesh,40000,seed=0)
    tree = cKDTree(samples)
    gaps = tree.query(m["xyz"])[0]
    x,y,_,inside = project(samples,m["cam"],m["K"],m["mask"].shape)
    spill = ~inside | ~(m["mask"][y,x] | m["hidden"][y,x])
    tol = 3*float(m["pitch"])
    metrics = dict(visible_coverage=float(np.mean(gaps<=tol)),
                   median_error_mm=float(1000*np.median(gaps)),outside_fraction=float(spill.mean()),
                   added_coverage=None,validation="in_sample_only")
    if len(m["extra"]):
        metrics["added_coverage"] = float(np.mean(tree.query(m["extra"])[0]<=tol))
    return metrics


def fit_proposal(mesh, measurement):
    """Estimate a positive uniform scale and a proper pose. In-sample fit only."""
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all() or mesh.area<=0:
        raise ValueError("Empty or invalid generated mesh")
    m = measurement
    points = np.vstack((m["xyz"],m["extra"]))
    # Uniformly sample surfaces so tessellation does not determine the pose.
    sample,_ = trimesh.sample.sample_surface(mesh,12000,seed=0)
    rng = np.random.default_rng(0)
    dst = points[rng.choice(len(points),min(len(points),2048),replace=False)]
    center = np.median(dst,axis=0)
    src_center = np.median(sample,axis=0)
    src = sample-src_center
    def axes(x):
        return np.linalg.svd(x,full_matrices=False)[2].T
    A,B = axes(src),axes(dst-center)
    scale = np.percentile(np.linalg.norm(dst-center,axis=1),95)/max(
        1e-8,np.percentile(np.linalg.norm(src,axis=1),95))
    if not np.isfinite(scale) or scale<=0:
        raise ValueError("Degenerate observation")
    # Try all right-handed permutations of principal directions. Align the
    # near surface along the viewing direction, not the unseen center of mass.
    tree = cKDTree(src)
    direction = m["cam"][2,:3]
    hypotheses = []
    for perm in permutations(range(3)):
        for sign in product((-1,1),repeat=3):
            R = (B[:,perm]*sign) @ A.T
            if np.linalg.det(R)<0:
                continue
            surface = src @ R.T * scale
            shift = np.percentile((dst-center)@direction,10)-np.percentile(surface@direction,10)
            offset = center+direction*shift
            for _ in range(4):
                err,index = tree.query(((dst-offset) @ R)/scale)
                keep = err<=np.quantile(err,.85)
                offset = np.mean(dst[keep]-surface[index[keep]],axis=0)
            transformed = surface+offset
            x,y,_,inside = project(transformed,m["cam"],m["K"],m["mask"].shape)
            spill = float(np.mean(~inside | ~(m["mask"][y,x] | m["hidden"][y,x])))
            gaps = tree.query(((dst-offset)@R)/scale)[0]*scale
            score = np.mean(gaps)/max(m["pitch"],.01*scale)+2*spill
            hypotheses.append((score,R,offset))
    _,R,offset = min(hypotheses,key=lambda h:h[0])
    T = np.eye(4)
    T[:3,:3] = R*scale
    T[:3,3] = offset-T[:3,:3]@src_center
    mesh.apply_transform(T)
    # Project the nearest measured color only near actual observations.
    dist,idx = cKDTree(points).query(mesh.vertices)
    supported = dist<=3*m["pitch"]
    colors = np.full((len(dist),3),[139,156,181],np.uint8)
    colors[supported] = np.vstack((m["rgb"],m["extra_rgb"]))[idx[supported]]
    mesh.visual.vertex_colors = colors
    metrics = dict(T_local_from_generated=T.tolist(),scale_m=float(scale),
                   inferred_vertices=int((~supported).sum()),vertices=len(dist),faces=len(mesh.faces),
                   watertight=bool(mesh.is_watertight),**compare_surface(mesh,m))
    return metrics,supported
