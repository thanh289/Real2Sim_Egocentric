"""Frame-disjoint object reconstruction, depth rendering and visual selection."""
from __future__ import annotations

import cv2
import numpy as np
import trimesh

from .scene_geometry import reconstruct, _view
from .shape_completion import _views
from .utils.cloud_registration import register


def rebuild(row, frames, masks, hands, excluded, raw, idx, target, budget):
    """Split before scoring, camera estimation, fusion or reference choice."""
    times = np.flatnonzero(target)
    if len(times)<5 or raw is None:
        return None
    count = min(4,max(2,len(times)//5))
    held = times[np.linspace(1,len(times)-2,count).round().astype(int)]
    train = np.flatnonzero(~np.isin(np.arange(len(idx)),held))
    d,K = raw
    rgb,instances = frames[train], masks[:,train]
    depth = d[train]
    data,meta = reconstruct(rgb,depth,depth>.05,K[train],instances,excluded[train],
                            row,idx[train],target[train],max_views=budget,support=False)
    meta.update(width=row["width"],height=row["height"])
    depth *= data["depth_scale"][:,None,None]
    depth[~np.isfinite(depth)] = 0
    return dict(data=data,meta=meta,frames=rgb,masks=instances,hands=hands[train],
                depth=depth,train=train,held=held)


def local_bridge(data, meta, split, i):
    """Map split-local metres to the published local frame for export only."""
    a,b = data,split["data"]
    first = _views(a,i,meta["objects"][i]["ref_index"])
    second = _views(b,i,split["meta"]["objects"][i]["ref_index"])
    bridges = []
    for t,cam in second.items():
        u = split["train"][t]
        if u not in first:
            continue
        ratio = a["depth_scale"][u]/b["depth_scale"][t]
        if not .90<=ratio<=1.10:
            continue
        bridges.append(np.linalg.inv(first[u]) @ np.diag([ratio,ratio,ratio,1.]) @ cam)
    if not bridges:
        return None
    # Reject inconsistent pose transfers even if the view scores look good.
    T = bridges[0]
    for other in bridges[1:]:
        if (np.linalg.norm(other[:3,3]-T[:3,3])>max(.01,4*meta["objects"][i]["voxel_m"])
                or np.linalg.norm(other[:3,:3]-T[:3,:3])>.25):
            return None
    return T


def _camera_view(rgb, mask, depth, K):
    geom = dict(camera_valid=[True],T_world_from_cam=[np.eye(4)],intrinsics_px=[K])
    return _view(0,mask,rgb[None],depth[None],(depth>.05)[None],geom)


def validation_views(split, frames, masks, hands, raw, idx, i):
    """Estimate one common test pose from RGB-D correspondences, never per mesh."""
    data = split["data"]
    obj = split["meta"]["objects"][i]
    t = obj["ref_index"]
    track = split["masks"][:,t]
    clean = track[i] & (track.sum(0)==1) & ~split["hands"][t]
    ref = _camera_view(split["frames"][t],clean,split["depth"][t],data["intrinsics_px"][t])
    cam = np.linalg.inv(data["T_world_from_cam"][t]) @ data["T_world_from_local"][i]
    depth,intrinsics = raw
    records,usable = [],[]
    for u in split["held"]:
        info = dict(frame=int(idx[u]),reason="insufficient_depth")
        records.append(info)
        hidden = hands[u] | (masks[:,u].sum(0)>masks[i,u])
        visible = masks[i,u] & ~hidden
        src = _camera_view(frames[u],visible,depth[u],intrinsics[u])
        if len(src["points"])<48 or src["mask"].sum()<.5*visible.sum():
            continue
        T,stats = register(src,ref)
        info.update(stats)
        if T is None:
            continue
        usable.append(dict(cam=np.linalg.inv(T)@cam,K=intrinsics[u],mask=visible,hidden=hidden,
                           depth=np.where(src["mask"],depth[u],0),frame=idx[u]))
    arrays = {k:np.stack([v[k] for v in usable]) for k in usable[0]} if usable else {}
    return records,arrays


def raster_depth(mesh,cam,K,shape):
    """Two-sided perspective z-buffer on CPU, in bounded batches of triangle boxes."""
    h,w = shape
    p = np.asarray(mesh.vertices)@cam[:3,:3].T+cam[:3,3]
    z = p[:,2]
    uv = (p@K.T)[:,:2]/z[:,None].clip(.001)
    out = np.full(h*w,np.inf)
    # Clamp the workspace even for large generated meshes or a near-plane outlier.
    for start in range(0,len(mesh.faces),32768):
        faces = mesh.faces[start:start+32768]
        faces = faces[(z[faces]>.05).all(1)]
        tri = uv[faces]
        lo = np.ceil(tri.min(1)).clip([0,0],[w,h]).astype(int)
        hi = np.floor(tri.max(1)).clip([-1,-1],[w-1,h-1]).astype(int)
        dims = (hi-lo+1).clip(0)
        ends = np.cumsum(dims[:,0]*dims[:,1])
        if not len(ends):
            continue
        for begin in range(0,ends[-1],150000):
            index = np.arange(begin,min(begin+150000,ends[-1]))
            j = np.searchsorted(ends,index,side="right")
            pos = index-ends[j]+dims[j,0]*dims[j,1]
            x = lo[j,0]+pos%dims[j,0]
            y = lo[j,1]+pos//dims[j,0]
            a,b,c = tri[j].transpose(1,0,2)
            dx,dy = x-a[:,0],y-a[:,1]
            u,v = b-a,c-a
            det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
            det[np.abs(det)<1e-10] = np.nan
            s = (dx*v[:,1]-dy*v[:,0])/det
            t = (dy*u[:,0]-dx*u[:,1])/det
            hit = (s>=-1e-6)&(t>=-1e-6)&(s+t<=1.000001)
            za,zb,zc = z[faces[j[hit]]].T
            depth = 1/((1-s[hit]-t[hit])/za+s[hit]/zb+t[hit]/zc)
            np.minimum.at(out,y[hit]*w+x[hit],depth)
    return out.reshape(shape)


def _overlay(visible,predicted,observed,rendered,tol):
    """Use identical bounds derived from the target for every candidate."""
    x,y,w,h = cv2.boundingRect(visible.astype(np.uint8))
    scale = 190/max(w,h)
    transform = np.array([[scale,0,120-scale*(x+w/2)],[0,scale,104-scale*(y+h/2)]])
    rgb = np.full((*visible.shape,3),(16,23,34),np.uint8)
    rgb[visible] = (251,166,65)
    rgb[predicted] = (236,79,113)
    match = predicted & visible
    rgb[match] = (149,161,177)
    rgb[match & (observed>.05)] = (140,122,251)
    rgb[match & (observed>.05) & (np.abs(rendered-observed)<=tol)] = (64,220,160)
    return cv2.warpAffine(rgb,transform,(240,208),flags=cv2.INTER_NEAREST,borderValue=(16,23,34))


def evaluate(mesh,views,pitch,preview=None):
    result = []
    for j,f in enumerate(views["frame"]):
        visible = views["mask"][j]
        observed = views["depth"][j].astype(float)
        rendered = raster_depth(mesh,views["cam"][j],views["K"][j],visible.shape)
        predicted = np.isfinite(rendered) & ~views["hidden"][j]
        iou = (predicted & visible).sum()/max(1,(predicted | visible).sum())
        valid = visible & (observed>.05)
        tol = max(3*pitch,.004)
        if j==0 and preview is not None:
            preview.append(_overlay(visible,predicted,observed,rendered,tol))
        # Missing rays count as a full error, even when the remaining rays fit.
        residual = rendered[valid]-observed[valid]
        depth_fit = 1-np.minimum(np.abs(residual)/(2*tol),1).mean()
        front = np.mean(residual < -tol)
        result.append(dict(frame=int(f),iou=float(iou),depth_fit=float(depth_fit),
                           front_conflict=float(front),score=float(.45*iou+.55*depth_fit)))
    return result


def choose(scores, fits):
    """Promote only consistent gains over the split NB2d control."""
    reference = scores["control"]
    current = fits["control"]
    decision = "NB2d"
    reasons = {}
    best = 0.
    for name,rows in scores.items():
        if name=="control":
            continue
        fit = fits[name]
        flags = reasons[name] = []
        if len(reference)<2 or [v["frame"] for v in reference]!=[v["frame"] for v in rows]:
            flags.append("insufficient_validation")
            continue
        gains = np.array([a["score"]-b["score"] for a,b in zip(rows,reference)])
        if gains.mean()<.01 or gains.min()<-.02 or (gains>0).sum()<=len(gains)//2:
            flags.append("no_consistent_gain")
        if any(a["front_conflict"]>b["front_conflict"]+.02 or a["iou"]<b["iou"]-.03
               or a["depth_fit"]<b["depth_fit"]-.03 for a,b in zip(rows,reference)):
            flags.append("view_regression")
        if (fit["visible_coverage"]<max(.75,current["visible_coverage"]-.04)
                or fit["outside_fraction"]>current["outside_fraction"]+.03
                or (current["added_coverage"] is not None and
                    fit["added_coverage"]<current["added_coverage"]-.05)):
            flags.append("observed_regression")
        if not flags and gains.mean()>best:
            decision,best = name,float(gains.mean())
    return decision,reasons
