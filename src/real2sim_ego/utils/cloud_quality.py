"""Object-local surface cleanup, multi-view validation and quality flags."""
import cv2
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .cloud_registration import subset, voxelize
from .geometry3d import transform_points


def density_filter(points, pitch):
    """Conservative 5-neighbor test. Never strip the smaller side of a split by size."""
    if len(points)<15:
        return np.ones(len(points),bool)
    distances = cKDTree(points).query(points,k=6)[0][:,-1]
    typical = np.median(distances)
    mad = np.median(abs(distances-typical))
    return distances < max(3.5*typical, typical+6*mad, 4*pitch)


def component_labels(points, pitch):
    # Bound graph density even around very dense patches by grouping occupied cells.
    if len(points)<2:
        return np.zeros(len(points), dtype=int)
    gaps = cKDTree(points).query(points,k=2)[0][:,1]
    step = max(2.5*pitch, 2.5*np.median(gaps))
    cells, inv = np.unique(np.floor(points/step).astype(int),axis=0,return_inverse=True)
    tree = cKDTree(cells)
    graph = tree.sparse_distance_matrix(tree,1.74,output_type="coo_matrix")
    _, labels = connected_components(graph,directed=False)
    return labels[inv.ravel()]


def _components(points, pitch):
    mass = np.bincount(component_labels(points,pitch))/len(points)
    return int((mass>=.05).sum()), float(mass.max())


def fragmented(metrics):
    """Do not hide a sizeable second piece behind a dominant component."""
    return metrics["components"] >= 2 or metrics["largest_fraction"] < .90


def _project(points, ref):
    cam = transform_points(np.linalg.inv(ref["pose"]),points)
    uv = cam @ ref["K"].T
    x,y = np.rint(uv[:,:2]/uv[:,2:].clip(.01)).astype(int).T
    h,w = ref["mask"].shape
    inside = (cam[:,2]>.01) & (x>=0) & (x<w) & (y>=0) & (y<h)
    return x.clip(0,w-1), y.clip(0,h-1), cam[:,2], inside


def _metrics(points, ref, pitch):
    x,y,z,visible = _project(points,ref)
    mask = ref["target_mask"]
    hit = np.zeros_like(mask,dtype=np.uint8)
    hit[y[visible],x[visible]] = 1
    # Allow for sparse sampling when a large object reaches the point budget.
    r = int(np.clip(np.ceil(1.35*np.sqrt(mask.sum()/len(points))),1,6))
    window = np.ones((2*r+1,2*r+1),np.uint8)
    covered = cv2.dilate(hit,window)
    nearby = cv2.dilate(mask.astype(np.uint8),window)
    overlap = visible & ref["mask"][y,x]
    components, largest = _components(points, pitch)
    error = abs(z[overlap]-ref["depth"][y[overlap],x[overlap]])
    return dict(components=components, largest_fraction=largest,
                coverage=float(covered[mask].mean()),
                precision=float(np.mean(visible & (nearby[y,x]>0))),
                depth_p90_m=float(np.percentile(error,90)) if len(error) else None)


def _validation(ref_points, single, extras, size):
    """Leave out one observation at a time. Penalize added surface far from that view too."""
    if len(extras)<2:
        return None
    baseline = cKDTree(single)
    trials = []
    for i in subset(len(extras),4):
        train = np.vstack([ref_points]+[x for j,x in enumerate(extras) if j!=i])
        xyz,_ = voxelize(train,np.zeros_like(train),size,16000)
        test = extras[i][subset(len(extras[i]),1800)]
        observed = cKDTree(extras[i])
        def loss(tree):
            # Symmetric truncated distances reduce the advantage of merely adding more points.
            sample = tree.data[subset(len(tree.data),1800)]
            into = np.minimum(tree.query(test)[0],5*size).mean()
            back = np.minimum(observed.query(sample)[0],5*size).mean()
            return .5*(into+back)
        trials.append([loss(baseline),loss(cKDTree(xyz))])
    before, after = np.mean(trials,axis=0)
    return dict(single_m=float(before), fused_m=float(after), trials=len(trials),
                improved=sum(int(b<a) for a,b in trials),
                relative_gain=float((before-after)/max(before,1e-8)))


def _decision(single, merged, validation, size, density_gain):
    """Depth can disagree with a noisy reference only with independent corroboration."""
    gain = validation["relative_gain"] if validation else 0.
    consistent = validation and 2*validation["improved"]>=validation["trials"]
    # Never relax the silhouette, connectedness or absolute depth safety limits.
    allowance = float(np.clip((gain-.05)/.25,0,1)) if consistent else 0.
    limit = min(.018, (single["depth_p90_m"] or 0)+max(.006,2*size)+allowance*min(.006,2*size))
    reasons = []
    if merged["precision"] < max(.90,single["precision"]-.025):
        reasons.append("silhouette_leak")
    if merged["coverage"] < single["coverage"]-.025:
        reasons.append("lost_coverage")
    if (merged["largest_fraction"] < single["largest_fraction"]-.07 or
            ("components" in merged and fragmented(merged) and not fragmented(single))):
        reasons.append("fragmentation")
    if merged["depth_p90_m"] is None or merged["depth_p90_m"] > limit:
        reasons.append("depth_disagreement")
    if validation and validation["fused_m"] > validation["single_m"]*1.08+.1*size:
        reasons.append("held_out_regression")
    benefit = (merged["coverage"] > single["coverage"]+.02
               or merged["largest_fraction"] > single["largest_fraction"]+.05
               or (consistent and gain>.03))
    if not validation and density_gain>1.1 and (merged["depth_p90_m"] or 0)<1.5*size:
        benefit = True
    decision = "regression" if reasons else ("fused" if benefit else "no_gain")
    return decision, reasons, float(limit)


def fuse(ref, aligned, center, size, comparison=None):
    """Prefer all useful views. On failure, prune the riskiest view and validate again."""
    base = ref["points"]
    keep = density_filter(base,size)
    source = base[keep]-center
    colors = ref["rgb"][keep]
    single, rgb = voxelize(source,colors,size,16000)
    baseline = _metrics(single+center,ref,size)
    report = dict(single=baseline, removed_fraction=float(1-keep.mean()),
                  decision="single_view", used_frames=[ref["t"]], attempts=[])
    if not aligned:
        return single,rgb,report
    tree = cKDTree(base[keep])
    pool = []
    for t,points,color,info in aligned:
        x,y,z,inside = _project(points,ref)
        d = tree.query(points)[0]
        tolerance = max(2.5*size, .6*info["tolerance_m"])
        seen = ref["mask"][y,x]
        delta = abs(z-ref["depth"][y,x])
        good = inside & (d<=tolerance) & (~seen | (delta<=tolerance)) & density_filter(points,size)
        info["retained_fraction"] = float(good.mean())
        if good.sum() < max(12,.4*len(points)):
            info["fusion"] = "sparse_support"
            continue
        if np.quantile(d[good],.9)<.05*size:
            info["fusion"] = "redundant"
            continue
        overlap = good & seen
        dz = float(np.quantile(delta[overlap],.9)) if overlap.any() else tolerance
        risk = (dz/tolerance + 2*(1-float(seen[good].mean())) +
                (1-info["retained_fraction"]) + info.get("median_error_m",0)/tolerance)
        info.update(depth_p90_m=dz, fusion_risk=float(risk))
        pool.append((t,points[good]-center,color[good],info))
    if not pool:
        report["decision"] = "no_useful_views"
        return single,rgb,report

    # Bound CPU cost on Kaggle even when MAX_VIEWS is large.
    for attempt in range(min(4,len(pool))):
        extras = [v[1] for v in pool]
        xyz, color = voxelize(np.vstack([source]+extras),
                              np.vstack([colors]+[v[2] for v in pool]),size,16000)
        retain = density_filter(xyz,size)
        xyz,color = xyz[retain],color[retain]
        merged = _metrics(xyz+center,ref,size)
        validation = _validation(source,single,extras,size)
        decision, reasons, limit = _decision(baseline,merged,validation,size,len(xyz)/len(single))
        report["attempts"].append(dict(frames=[v[3].get("frame",v[0]) for v in pool],
                                       decision=decision, reasons=reasons, depth_limit_m=limit,
                                       validation=validation, metrics=merged))
        # Compare against the retained candidate, or show the original rejection.
        if attempt==0 or decision=="fused":
            report.update(candidate=merged,validation=validation,decision=decision,
                          reasons=reasons,depth_limit_m=limit)
            if comparison is not None:
                comparison.update(single=(single,rgb),candidate=(xyz,color))
        if decision=="fused":
            report["used_frames"].extend(v[0] for v in pool)
            for v in pool:
                v[3]["fusion"] = "fused"
            return xyz,color,report
        if len(pool)==1 or attempt==3:
            break
        worst = max(range(len(pool)),key=lambda j:pool[j][3]["fusion_risk"])
        dropped = pool.pop(worst)
        dropped[3]["fusion"] = "pruned"
    for v in pool:
        v[3]["fusion"] = decision
    return single,rgb,report


def assess(entry, track, excluded, trusted, spans, npoints, size, report):
    """Keep localization distinct from whether the visible geometry is useful."""
    flags = []
    m = report["candidate"] if report["decision"]=="fused" else report["single"]
    ref = track[entry["ref_index"]]
    area = int(ref.sum())
    _,_,stats,_ = cv2.connectedComponentsWithStats(ref.astype(np.uint8))
    largest = float(stats[1:,cv2.CC_STAT_AREA].max()/area)
    clipped = bool(ref[0].any() or ref[-1].any() or ref[:,0].any() or ref[:,-1].any())
    # A hand or unresolved moving region inside the hull can hide geometry.
    # This is only an upper-bound proxy for concave or hollow objects.
    hull = np.zeros_like(ref,dtype=np.uint8)
    xy = cv2.findNonZero(ref.astype(np.uint8))
    cv2.fillConvexPoly(hull,cv2.convexHull(xy),1)
    hidden = float(np.count_nonzero(hull & ~ref & excluded)/max(1,hull.sum()))
    variation = width_variation = None
    rigid = entry["physical_type"]=="rigid"
    if rigid and len(spans)>=4:
        lo,hi = np.percentile(spans,[10,90],axis=0)
        variation, width_variation = ((hi-lo)/np.maximum([size,3*size],np.median(spans,axis=0))).tolist()
        if variation>.4 or width_variation>.55:
            flags.append("unstable_visible_size")
    if not trusted:
        flags.append("unreliable_pose")
    if npoints<60:
        flags.append("few_points")
    if fragmented(m) or largest<.90:
        flags.append("fragmented")
    if entry.get("identity", {}).get("ambiguous"):
        flags.append("identity_uncertain")
    if m["coverage"]<.78 or m["precision"]<.90:
        flags.append("weak_silhouette")
    if report["removed_fraction"]>.1 or entry["ref_depth_fraction"]<.65:
        flags.append("sparse_depth")
    if clipped:
        flags.append("truncated")
    if hidden>.32:
        flags.append("possible_occlusion")
    if rigid and entry["registrations"] and not any(
            r["reason"]=="accepted" for r in entry["registrations"]):
        flags.append("unverified_alignment")
    if rigid and (m["depth_p90_m"] is None or m["depth_p90_m"]>max(.01,3*size)):
        flags.append("depth_scatter")
    entry.update(quality_flags=flags, surface=dict(**m, mask_largest_fraction=largest,
                 blocked_hull_fraction=hidden, span_variation=variation,
                 width_variation=width_variation), quality="limited" if flags else
                 "multi_view" if entry["fused_views"]>1 else "single_view")

    # A route is a downstream suggestion for observed geometry, not a completed asset.
    if not trusted or npoints<60 or m["coverage"]<.45 or m["largest_fraction"]<.45:
        entry["geometry_grade"] = "insufficient"
    elif flags or not rigid:
        entry["geometry_grade"] = "proxy_only"
    else:
        entry["geometry_grade"] = "mesh_candidate"
