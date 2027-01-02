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
    """Resample premultiplied color to avoid bleeding occluders across edges."""
    x,y,w,h = cv2.boundingRect(mask.astype(np.uint8))
    if not w or not h:
        raise ValueError("Empty object crop")
    roi = np.s_[y:y+h,x:x+w]
    alpha = mask[roi].astype(np.float32)
    rgba = np.dstack((rgb[roi]*alpha[...,None],alpha))
    scale = side*.85/max(w,h)
    size = max(1,round(w*scale)),max(1,round(h*scale))
    if scale>1:
        # Include transparent pixels beyond the tight bounding rectangle.
        M = np.array([[scale,0,(side-1-scale*(w-1))/2],[0,scale,(side-1-scale*(h-1))/2]])
        size = (side,side)
        tile = cv2.warpAffine(rgba,M,size,flags=cv2.INTER_LINEAR)
    else:
        tile = cv2.resize(rgba,size,interpolation=cv2.INTER_AREA)
    tile[:,:,:3] /= np.maximum(tile[:,:,3:],1e-6)
    tile[:,:,3] *= 255
    result = np.zeros((side,side,4),np.uint8)
    left,top = (side-size[0])//2,(side-size[1])//2
    result[top:top+size[1],left:left+size[0]] = np.clip(tile.round(),0,255).astype(np.uint8)
    return result


def _crop_quality(image, mask, hidden):
    x,y,w,h = cv2.boundingRect(mask.astype(np.uint8))
    if not w or not h:
        return 0.
    roi = np.s_[y:y+h,x:x+w]
    region = mask[roi].astype(np.uint8)
    hull = np.zeros_like(region)
    cv2.fillConvexPoly(hull,cv2.convexHull(cv2.findNonZero(region)),1)
    occluded = (hull & hidden[roi]).sum()/max(hull.sum(),1)
    _,_,stats,_ = cv2.connectedComponentsWithStats(region)
    coherence = stats[1:,cv2.CC_STAT_AREA].max()/region.sum()
    interior = cv2.erode(region,np.ones((3,3),np.uint8)).astype(bool)
    gray = cv2.cvtColor(image[roi],cv2.COLOR_RGB2GRAY)
    sharp = np.abs(cv2.Laplacian(gray,cv2.CV_32F))[interior]
    detail = min(1.,sharp.mean()/25.) if len(sharp) else 0.
    clipped = x==0 or y==0 or x+w==mask.shape[1] or y+h==mask.shape[0]
    return float(np.sqrt(region.sum())*(.6+.4*coherence)*(1-.65*occluded)
                 *(.8+.2*detail)*(.70 if clipped else 1.))


def native_crops(video, jobs):
    """Decode only requested original RGB frames, at most one full frame in memory."""
    if not jobs:
        return
    cap = cv2.VideoCapture(str(video))
    try:
        for n in range(max(jobs)+1):
            if not cap.grab():
                break
            if n not in jobs:
                continue
            ok,frame = cap.retrieve()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            h,w = rgb.shape[:2]
            for path,mask,item,recovered,colors in jobs[n]:
                if h<=mask.shape[0] or w<=mask.shape[1]:
                    continue
                alpha = cv2.resize(mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)
                if len(colors):
                    # Never copy reference-hand pixels into reprojected regions.
                    fill = cv2.resize(recovered.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)
                    source = np.zeros((*recovered.shape,3),np.uint8)
                    source[recovered] = colors
                    image = rgb.copy()
                    other = cv2.resize(source,(w,h),interpolation=cv2.INTER_NEAREST)
                    image[fill>0] = other[fill>0]
                else:
                    image = rgb
                crop = square_crop(image,alpha)
                if cv2.imwrite(str(path),cv2.cvtColor(crop,cv2.COLOR_RGBA2BGRA)):
                    item["crop_source"] = "native_composite" if len(colors) else "native_rgb"
                    item["crop_resolution"] = [w,h]
    finally:
        cap.release()


def _views(data, i, ref):
    # Alignments map world(t) to world(ref), including motion of the object.
    aligned = data["T_ref_world_from_world"][i] @ data["T_world_from_cam"]
    usable = (data["target_mask"].astype(bool) & data["fusion_valid"].astype(bool)
              & (data["view_scores"][i]>0) & np.isfinite(aligned).all(axis=(1,2)))
    if not usable[ref]:
        raise ValueError("Invalid NB2c reference pose")
    return {int(t):np.linalg.inv(aligned[t]) @ data["T_world_from_local"][i]
            for t in np.flatnonzero(usable)}


def recover(data, meta, i, frames, masks, hands, depth=None, native_jobs=None, crop_path=None):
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
    # Choose only among registered views. Cap the effect of apparent area
    # changes with the track consistency scores already computed by NB2c.
    scores = {t:_crop_quality(image if t==ref else frames[t],
                              mask if t==ref else visible[t],hidden[t])
              *(.5+.5*float(data["view_scores"][i,t])) for t in views}
    best = max(scores,key=scores.get)
    if scores[ref]>=.95*scores[best]:
        best = ref
    crop_mask = mask if best==ref else visible[best]
    composite = best==ref and len(extra)>0
    result = dict(views=[int(data["orig_frame_indices"][t]) for t in views],
                  crop_frame=int(data["orig_frame_indices"][best]),crop_pixels=int(crop_mask.sum()),
                  crop_source="reprojected" if composite else "sampled_rgb",
                  crop_resolution=list(shape[::-1]),
                  visible_px=int(base.sum()),added_px=len(extra),
                  depth_source="cache" if depth is not None else "samples_cam")
    measurement = dict(xyz=xyz,rgb=rgb,extra=extra,extra_rgb=color,mask=mask,
                       recovered=recovered,cam=views[ref],K=K[ref],hidden=hidden[ref],
                       pitch=pitch,source_frames=data["orig_frame_indices"][times])
    result["contributors"] = np.unique(measurement["source_frames"]).tolist()
    if native_jobs is not None:
        native_jobs.setdefault(result["crop_frame"],[]).append(
            (crop_path,crop_mask.copy(),recovered,image[recovered] if composite else []))
    return measurement,result,square_crop(image if composite else frames[best],crop_mask)


def observed_mesh(data, meta, i, m):
    """Re-mesh the expanded visible patch as an independent visual proposal."""
    obj = meta["objects"][i]
    more,colors = voxelize(m["extra"],m["extra_rgb"],obj["voxel_m"],12000)
    xyz = np.vstack((m["xyz"],more))
    rgb = np.vstack((m["rgb"],colors))
    patch = dict(data,offsets=[0,len(xyz)],xyz_local=xyz,rgb=rgb,
                 ref_masks_packed=np.packbits(m["mask"][None],axis=-1),
                 T_world_from_local=data["T_world_from_local"][i:i+1])
    mesh,info = build_asset(patch,dict(meta,objects=[obj]),0)
    # A closed shell retains only the largest component. Compare with a
    # full visual surface so measured islands can survive without bridges.
    if info["kind"]=="rigid_shell" and len(m["extra"]):
        fit = compare_surface(mesh,m)
        if fit["added_coverage"]<.95:
            alt,other = build_asset(patch,dict(meta,objects=[dict(obj,geometry_grade="proxy_only")]),0)
            if alt is not None and other["kind"]=="surface_proxy":
                score = compare_surface(alt,m)
                if (score["added_coverage"]>fit["added_coverage"]+.03
                        and score["visible_coverage"]>=fit["visible_coverage"]-.02):
                    other["retained_islands"] = True
                    return alt,other
    return mesh,info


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


def _similarity(src,dst,initial_scale):
    """Least-squares similarity with a positive bounded scale and no reflection."""
    a,b = src.mean(0),dst.mean(0)
    X,Y = src-a,dst-b
    U,s,Vt = np.linalg.svd(X.T@Y)
    sign = np.ones(3)
    if np.linalg.det(Vt.T@U.T)<0:
        sign[-1] = -1
    R = (Vt.T*sign)@U.T
    scale = np.clip((s@sign)/max(1e-12,np.sum(X*X)),.7*initial_scale,1.45*initial_scale)
    return R,scale,b-scale*(R@a)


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
    # Penalize a generated front surface that occludes measured points.
    px,py,pz,valid = project(dst,m["cam"],m["K"],m["mask"].shape)
    measured = np.full(m["mask"].shape,np.inf)
    np.minimum.at(measured,(py[valid],px[valid]),pz[valid])
    measured = cv2.erode(measured,np.ones((3,3),np.uint8))
    unit = max(float(m["pitch"]),.01*np.linalg.norm(np.ptp(dst,axis=0)))
    def cost(R,s,offset):
        x,y,z,inside = project(src@R.T*s+offset,m["cam"],m["K"],m["mask"].shape)
        spill = np.mean(~inside | ~(m["mask"][y,x] | m["hidden"][y,x]))
        obs = measured[y,x]
        front = np.mean(inside & np.isfinite(obs) & (z<obs-3*unit))
        gaps = tree.query(((dst-offset)@R)/s)[0]*s
        return float(np.minimum(gaps/unit,8.).mean()+2*spill+3*front)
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
            hypotheses.append((cost(R,scale,offset),R,scale,offset))
    hypotheses.sort(key=lambda h:h[0])
    initial = hypotheses[0][0]
    # Refine several orientations. Keep the original pose if all updates regress.
    for _,R,s,offset in hypotheses[:4]:
        for step in range(12):
            err,index = tree.query(((dst-offset)@R)/s)
            keep = err<=np.quantile(err,.85)
            R,s,offset = _similarity(src[index[keep]],dst[keep],scale)
            if step%3==2:
                hypotheses.append((cost(R,s,offset),R,s,offset))
    best,R,scale,offset = min(hypotheses,key=lambda h:h[0])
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
                   initial_cost=initial,refined_cost=best,
                   inferred_vertices=int((~supported).sum()),vertices=len(dist),faces=len(mesh.faces),
                   watertight=bool(mesh.is_watertight),**compare_surface(mesh,m))
    return metrics,supported
