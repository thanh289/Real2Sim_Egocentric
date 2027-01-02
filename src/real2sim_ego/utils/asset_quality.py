"""Perceptual checks on the measured patch and a separate collision preflight."""
import cv2
import numpy as np

from .geometry3d import transform_points
from .surface_repair import boundary_edges


def mask_voids(mask):
    """Label only enclosed background regions. Ignore border-connected background."""
    _, labels = cv2.connectedComponents((~mask).astype(np.uint8), connectivity=4)
    border = np.concatenate((labels[0], labels[-1], labels[:,0], labels[:,-1]))
    lookup = np.ones(labels.max()+1, bool)
    lookup[border] = False
    lookup[0] = False
    return np.where(lookup[labels], labels, 0), int(lookup.sum())


def _loops(mesh):
    """Each manifold boundary has exactly one directed successor per vertex."""
    edges, multiplicity = boundary_edges(mesh)
    nxt = dict(edges.tolist())
    if (multiplicity>2 or not len(edges) or len(nxt)!=len(edges)
            or set(nxt)!=set(edges[:,1])):
        return None
    loops = []
    while nxt:
        v = next(iter(nxt))
        loop = []
        while v in nxt:
            loop.append(v)
            v = nxt.pop(v)
        if len(loop)<3 or v!=loop[0]:
            return None
        loops.append(loop)
    return loops


def opening_metrics(mesh, camera, K, voids, mask_area):
    """Measure the front *before* extrusion. Areas are image-plane estimates.

    A corresponding mask void must be in the right location. Each void may
    explain at most one loop. An opening in a mask may itself be occlusion.
    """
    loops = _loops(mesh)
    if loops is None:
        return dict(measurable=False)
    cam = transform_points(camera, mesh.vertices)
    projected = cam @ K.T
    uv = projected[:,:2]/projected[:,2:]
    scale = 1000 / np.sqrt(K[0,0]*K[1,1])
    void_size = np.bincount(voids.ravel())
    matched, extra = set(), []
    outer = 0
    for ids in loops:
        poly = uv[ids]
        area = cv2.contourArea(poly.astype(np.float32), oriented=True)
        if area<=0:  # Delaunay front has clockwise exterior in image coordinates.
            outer += 1
            continue
        lo = np.maximum(0,np.floor(poly.min(0)).astype(int))
        hi = np.ceil(poly.max(0)).astype(int)+1
        x,y = lo
        roi = voids[y:hi[1],x:hi[0]]
        if roi.any():
            filled = np.zeros(roi.shape,np.uint8)
            cv2.fillPoly(filled,[np.rint((poly-lo)*16).astype(np.int32)],1,shift=4)
            labels,counts = np.unique(roi[(filled>0)&(roi>0)],return_counts=True)
            if len(labels):
                j = int(counts.argmax())
                label = labels[j]
                # Allow up to one pixel of discretization around tiny voids.
                if (label not in matched and counts[j]>=.5*void_size[label]
                        and counts[j]>=.35*area):
                    matched.add(label)
                    continue
        mm_per_pixel = scale*np.median(cam[ids,2])
        extra.append((area,float(area*mm_per_pixel**2)))
    if outer!=1:
        return dict(measurable=False)
    total = sum(p for p,_ in extra)
    largest = max((p for p,_ in extra),default=0.)
    mm2 = max((a for _,a in extra),default=0.)
    return dict(measurable=True,matched=len(matched),extra=len(extra),
                total_px2=total,largest_px2=largest,
                total_fraction=total/max(1,mask_area),largest_fraction=largest/max(1,mask_area),
                total_mm2=sum(a for _,a in extra),largest_mm2=mm2,
                largest_equivalent_diameter_mm=float(2*np.sqrt(mm2/np.pi)))


def continuity_loss(reference, candidate):
    """Compare the same connected patch metrics, not total coverage of all pieces."""
    return max(0.,reference["main_area_fraction"]-candidate["main_area_fraction"],
               reference["cloud_coverage"]-candidate["cloud_coverage"],
               reference["main_fit"]["mask_coverage"]-candidate["main_fit"]["mask_coverage"])


def select_geometry(shells, proxies, attempts):
    """Prefer a comparable connected surface. An unsafe control is never eligible."""
    control = next((a for a in attempts if a["method"]=="baseline"),None)
    surfaces = [c for c in shells+proxies if c[3]!="primitive_proxy"]
    if control is None and surfaces:
        control = max(surfaces,key=lambda c:c[2]["cloud_coverage"])[2]
    if control:
        for a in attempts:
            if "main_fit" in a:
                a["continuity_loss"] = continuity_loss(control,a)
    stable = [c for c in surfaces if c[2]["continuity_loss"]<=.08]
    if stable:
        # A strong safe alternative also protects against a weak baseline.
        best = max(stable,key=lambda c:c[2]["cloud_coverage"])[2]
        stable = [c for c in stable if continuity_loss(best,c[2])<=.08]
        return max(stable,key=lambda c:(c[3]=="rigid_shell",c[0]))
    if surfaces:
        # When all repairs regress, compare near alternatives across all
        # three metrics. A high area ratio can also mean lost fragments.
        least = min(c[2]["continuity_loss"] for c in surfaces)
        shortlist = [c for c in shells+proxies if c[2].get("continuity_loss",0.)<=least+.08]
        def rank(candidate):
            score, _, rec, kind = candidate
            if kind=="primitive_proxy":
                return score
            return (score - .4*rec["continuity_loss"]
                    - .3*max(0.,control["cloud_coverage"]-rec["cloud_coverage"])
                    - .3*max(0.,control["main_fit"]["mask_coverage"]-rec["main_fit"]["mask_coverage"]))
        return max(shortlist,key=rank)
    return max(proxies,key=lambda c:c[0])


def unavailable():
    return dict(visual_quality="unavailable",collision_quality="unavailable",
                visual_flags=[],collision_flags=["no_asset"],simulation_ready=False)


def assess_asset(info, selected, mesh):
    """Only pre-screen for later collision construction. Do not certify contacts."""
    visual, collision = [], []
    kind = info["kind"]
    fit = selected["main_fit"] if kind=="rigid_shell" else selected["surface_fit"]
    if fit["coverage"]<.80 or fit.get("mask_coverage",1.)<.65:
        visual.append("low_coverage")
    if selected.get("main_area_fraction",1.)<.8:
        visual.append("fragmented_surface")
    if selected.get("continuity_loss",0.)>.08:
        visual.append("continuity_regression")
    if "identity_uncertain" in info.get("quality_flags",[]):
        visual.append("identity_uncertain")
    if kind=="surface_proxy":
        collision.append("observed_surface_only")
    if info["physical_type"]!="rigid":
        collision.append("nonrigid_or_unknown")
    if kind=="primitive_proxy":
        collision.append("approximate_shape")
    if not mesh.is_volume:
        collision.append("not_closed_volume")
    openings = selected.get("topology",{}).get("openings")
    if openings:
        info["openings"] = openings
        if not openings["measurable"]:
            visual.append("ambiguous_boundary")
        elif openings["extra"]:
            collision.append("unmatched_openings")
            if openings["largest_fraction"]>.005 or openings["total_fraction"]>.015:
                visual.append("large_unmatched_openings")
        if openings.get("matched"):
            collision.append("verify_intended_openings")
        if openings.get("matched",0)<info.get("mask_holes",0):
            collision.append("unrepresented_mask_voids")
    if kind=="rigid_shell":
        if fit["coverage"]<.95 or fit["mask_coverage"]<.85 or fit["unsupported_area"]>.01:
            collision.append("weak_shell_support")
        if info.get("quality_flags"):
            collision.append("upstream_quality_flags")
    if visual:
        collision.append("visual_review")
    info.update(visual_quality="review" if visual else "usable",visual_flags=visual,
                collision_quality="blocked" if collision else "candidate",collision_flags=collision,
                simulation_ready=False)
