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


def _components(points, pitch):
    # Bound graph density even around very dense patches by grouping occupied cells.
    if len(points)<2:
        return 1, 1.
    gaps = cKDTree(points).query(points,k=2)[0][:,1]
    step = max(2.5*pitch, 2.5*np.median(gaps))
    cells, counts = np.unique(np.floor(points/step).astype(int),axis=0,return_counts=True)
    tree = cKDTree(cells)
    graph = tree.sparse_distance_matrix(tree,1.74,output_type="coo_matrix")
    _, labels = connected_components(graph,directed=False)
    mass = np.bincount(labels,weights=counts)/len(points)
    return int((mass>=.05).sum()), float(mass.max())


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


def _validation(ref_cloud, extras, size):
    """Leave out up to two aligned observations when comparing surface distances."""
    if len(extras)<2:
        return None
    baseline = cKDTree(ref_cloud)
    trials = []
    for i in subset(len(extras),2):
        train = [ref_cloud]+[x for j,x in enumerate(extras) if j!=i]
        test = extras[i][subset(len(extras[i]),1800)]
        # Voxel average the other views before measuring the held-out residual.
        train = np.vstack(train)
        xyz,_ = voxelize(train,np.zeros_like(train),size,16000)
        def loss(tree):
            return float(np.minimum(tree.query(test)[0],5*size).mean())
        trials.append([loss(baseline),loss(cKDTree(xyz))])
    before, after = np.mean(trials,axis=0)
    return dict(single_m=float(before), fused_m=float(after), trials=len(trials))


def fuse(ref, aligned, center, size):
    """Filter inconsistent points and compare the result to the single-view baseline."""
    base = ref["points"]
    keep = density_filter(base,size)
    single, rgb = voxelize(base[keep]-center,ref["rgb"][keep],size,16000)
    baseline = _metrics(single+center,ref,size)
    report = dict(single=baseline, removed_fraction=float(1-keep.mean()),
                  decision="single_view", used_frames=[ref["t"]])
    if not aligned:
        return single,rgb,report
    tree = cKDTree(base[keep])
    xyzs, colors, used = [], [], []
    for t,points,color,info in aligned:
        x,y,z,inside = _project(points,ref)
        d = tree.query(points)[0]
        # The registration tolerance applies to object motion. Use a tighter
        # distance for adding individual samples to a surface.
        tolerance = max(2.5*size, .6*info["tolerance_m"])
        seen = ref["mask"][y,x]
        same_depth = abs(z-ref["depth"][y,x]) <= tolerance
        good = inside & (d<=tolerance) & (~seen | same_depth) & density_filter(points,size)
        info["retained_fraction"] = float(good.mean())
        if good.sum() < max(12,.4*len(points)):
            info["fusion"] = "sparse_support"
            continue
        if np.quantile(d[good],.9)<.05*size:
            info["fusion"] = "redundant"
            continue
        xyzs.append(points[good]-center)
        colors.append(color[good])
        used.append(t)
    if not used:
        report["decision"] = "no_useful_views"
        return single,rgb,report
    xyz, color = voxelize(np.vstack([base[keep]-center]+xyzs),
                          np.vstack([ref["rgb"][keep]]+colors),size,16000)
    retain = density_filter(xyz,size)
    xyz,color = xyz[retain],color[retain]
    merged = _metrics(xyz+center,ref,size)
    validation = _validation(single,xyzs,size)
    report.update(candidate=merged,validation=validation)
    worse = (merged["precision"] < baseline["precision"]-.025
             or merged["coverage"] < baseline["coverage"]-.025
             or merged["largest_fraction"] < baseline["largest_fraction"]-.07
             or merged["depth_p90_m"] is None
             or merged["depth_p90_m"] > (baseline["depth_p90_m"] or 0)+max(.006,2*size))
    gain = (merged["coverage"] > baseline["coverage"]+.02
            or merged["largest_fraction"] > baseline["largest_fraction"]+.05)
    if validation:
        worse |= validation["fused_m"] > validation["single_m"]*1.08+.1*size
        gain |= validation["fused_m"] < .97*validation["single_m"]
    # With only two views, retain denser sampling only near the observed depth.
    elif len(xyz) > 1.10*len(single) and (merged["depth_p90_m"] or 0) < 1.5*size:
        gain = True
    report["decision"] = "regression" if worse else ("fused" if gain else "no_gain")
    for _,_,_,info in aligned:
        info.setdefault("fusion",report["decision"])
    if report["decision"] != "fused":
        return single,rgb,report
    report["used_frames"].extend(used)
    return xyz,color,report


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
    if m["largest_fraction"]<.8 or largest<.8 or m["components"]>=3:
        flags.append("fragmented")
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
