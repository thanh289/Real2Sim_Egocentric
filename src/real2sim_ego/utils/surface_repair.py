"""Repair an observed depth surface without closing across its silhouette."""
import cv2
import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree
import trimesh

from .geometry3d import transform_points


def _mesh(vertices, colors, faces):
    used, inverse = np.unique(faces, return_inverse=True)
    return trimesh.Trimesh(vertices=vertices[used], faces=inverse.reshape(-1, 3),
                           vertex_colors=colors[used], process=False)


def boundary_edges(mesh):
    edges = mesh.edges
    _, idx, counts = np.unique(np.sort(edges, axis=1), axis=0,
                               return_index=True, return_counts=True)
    return edges[idx[counts == 1]], int(counts.max())


def trim_pinches(mesh):
    """Bevel only the corners where separate boundary arcs touch.

    Duplicating a vertex at the same position would leave coincident side
    walls after extrusion. Cut a small triangle from each incident corner,
    sharing the cut along each directed edge with the adjacent triangle.
    """
    boundary, multiplicity = boundary_edges(mesh)
    if not len(boundary) or multiplicity > 2:
        return mesh, 0
    pinched = np.bincount(boundary.ravel(), minlength=len(mesh.vertices)) > 2
    if not pinched.any():
        return mesh, 0
    touched = pinched[mesh.faces].any(axis=1)
    vertices = mesh.vertices.tolist()
    colors = mesh.visual.vertex_colors.tolist()
    cuts, added = {}, []

    def corner(a, b):
        if (a, b) not in cuts:
            cuts[a, b] = len(vertices)
            vertices.append(.88*mesh.vertices[a] + .12*mesh.vertices[b])
            colors.append(colors[a])
        return cuts[a, b]

    for face in mesh.faces[touched]:
        polygon = []
        for j, v in enumerate(face):
            if pinched[v]:
                polygon.extend([corner(v, face[j-1]), corner(v, face[(j+1) % 3])])
            else:
                polygon.append(v)
        for j in range(1, len(polygon)-1):
            added.append([polygon[0], polygon[j], polygon[j+1]])
    repaired = _mesh(np.asarray(vertices), np.asarray(colors, np.uint8),
                     np.vstack([mesh.faces[~touched], added]))
    return repaired, int(pinched.sum())


def _small_gaps(keep, allowed, adjacent):
    """Restore only tiny enclosed groups of rejected Delaunay triangles.

    Neighbors across a mask gap, component boundary or untrusted depth
    step veto the entire patch. Never extend the outer contour.
    """
    pending = set(np.flatnonzero(allowed & ~keep).tolist())
    repaired = keep.copy()
    while pending:
        start = pending.pop()
        stack, group, enclosed = [start], [start], True
        while stack:
            for t in adjacent[stack.pop()]:
                if t < 0 or not (keep[t] or allowed[t]):
                    enclosed = False
                elif t in pending:
                    pending.remove(t)
                    group.append(t)
                    stack.append(t)
        if enclosed and len(group) <= 6:
            repaired[group] = True
    return repaired


def _inside(mask, uv, faces, eligible):
    """Test the full projected footprint near mask boundaries, including holes."""
    # A triangle whose bounding box contains no invalid pixels is safe.
    tri = uv[faces]
    lo = np.rint(tri.min(1)).astype(int)
    hi = np.rint(tri.max(1)).astype(int)+1
    integral = cv2.integral((~mask).astype(np.uint8))
    x,y = lo.T
    u,v = hi.T
    outside = integral[v,u]-integral[v,x]-integral[y,u]+integral[y,x]
    result = eligible.copy()
    for j in np.flatnonzero(eligible & (outside>0)):
        # Pixel cells crossed by a triangle edge can be close to the boundary.
        # Sample at sub-pixel intervals and reject holes in its interior.
        poly = tri[j]
        edges = np.roll(poly, -1, axis=0)-poly
        steps = int(np.ceil(np.max(abs(edges))*2))
        samples = poly[None] + (np.arange(steps)/max(steps,1))[:,None,None]*edges
        sx,sy = np.rint(samples.reshape(-1,2)).astype(int).T
        if not mask[sy,sx].all():
            result[j] = False
            continue
        missing = np.argwhere(~mask[y[j]:v[j], x[j]:u[j]])[:,::-1] + lo[j]
        delta = missing[:,None]-poly
        cross = edges[:,0]*delta[:,:,1]-edges[:,1]*delta[:,:,0]
        if (cross.max(1)<=0).any():  # clockwise
            result[j] = False
    return result


def split_regions(points, labels, camera, K, mask):
    """Do not let a coarse voxel merge separate visible parts of a narrow object."""
    count, regions = cv2.connectedComponents(mask.astype(np.uint8))
    if count <= 2:
        return labels
    projected = transform_points(camera,points) @ K.T
    x,y = np.rint(projected[:,:2]/projected[:,2:].clip(.001)).astype(int).T
    h,w = mask.shape
    inside = (x>=0) & (x<w) & (y>=0) & (y<h)
    parts = np.zeros(len(points),dtype=int)
    parts[inside] = regions[y[inside],x[inside]]
    # Out-of-mask samples are excluded from the primitive fit by the caller.
    ids = np.unique(np.column_stack([labels,parts]),axis=0,return_inverse=True)[1].ravel()
    return np.where(parts>0,ids,-1)


def surfaces(points, colors, labels, pitch, camera, K, mask, rigid):
    """Generate comparable alternatives on one shared reference projection."""
    cam = transform_points(camera, points)
    projected = cam @ K.T
    uv = projected[:,:2]/projected[:,2:].clip(.001)
    x,y = np.rint(uv).astype(int).T
    h,w = mask.shape
    ok = (cam[:,2]>.01) & (x>=0) & (y>=0) & (x<w) & (y<h)
    ids = np.flatnonzero(ok)
    ids = ids[mask[y[ids],x[ids]]]
    ids = ids[np.argsort(cam[ids,2])]
    ids = ids[np.unique(y[ids]*w+x[ids], return_index=True)[1]]
    if len(ids)<3:
        return
    try:
        triangulation = Delaunay(uv[ids])
    except QhullError:
        return
    # Keep the Delaunay row order for neighborhood queries.
    faces = ids[triangulation.simplices[:,::-1]]
    other = np.roll(faces,1,axis=1)
    step_px = max(1., np.sqrt(mask.sum()/len(ids)))
    step_m = max(pitch, step_px*np.median(cam[ids,2])/min(K[0,0],K[1,1]))
    tri = uv[faces]
    edge = tri-uv[other]
    lengths = np.linalg.norm(edge,axis=2)
    chords = np.linalg.norm(points[faces]-points[other],axis=2)
    regions = cv2.connectedComponents(mask.astype(np.uint8))[1]
    same = ((np.ptp(labels[faces],axis=1)==0) & (np.ptp(regions[y[faces],x[faces]],axis=1)==0))
    strict = same & (lengths.max(1)<3.25*step_px) & (chords.max(1)<4.5*step_m)
    # Preserve the previous construction as an actual control for diagnostics.
    for samples in (tri-edge*.25, tri-edge*.5, tri-edge*.75, tri.mean(1,keepdims=True)):
        sx,sy = np.rint(samples).astype(int).transpose(2,0,1)
        strict &= mask[sy,sx].all(axis=1)

    # Local pixel spacing and depth gradients measured on the same component.
    dist, neighbors = cKDTree(uv[ids]).query(uv[ids], k=min(9,len(ids)))
    near = ids[neighbors[:,1:]]
    dist = dist[:,1:]
    valid = ((labels[near]==labels[ids,None]) &
             (regions[y[near],x[near]]==regions[y[ids],x[ids]][:,None]) &
             (dist<=4*step_px))
    z = cam[:,2]
    slope = np.zeros(len(points))
    slope[ids] = np.median(np.where(valid,abs(z[near]-z[ids,None])/dist.clip(.5),0.),axis=1)
    spacing = np.full(len(points),step_px)
    spacing[ids] = np.clip(np.median(dist,axis=1)/1.35,.8*step_px,1.8*step_px)
    limit_px = 3.45*np.maximum(spacing[faces],spacing[other])
    limit_z = np.minimum(7*step_m, 2.5*step_m +
                         2.25*lengths*np.minimum(slope[faces],slope[other]))
    safe = _inside(mask, uv, faces, same & (lengths<=1.22*limit_px).all(1))

    def proposal(depth):
        dz = abs(depth[faces]-depth[other])
        good = safe & (lengths<=limit_px).all(1) & (dz<=limit_z).all(1)
        repairable = safe & (dz<=np.minimum(1.25*limit_z,7*step_m)).all(1)
        keep = _small_gaps(good,repairable,triangulation.neighbors)
        return keep, int(np.sum(keep & ~good))

    if strict.any():
        unsafe = ~safe | (abs(z[faces]-z[other])>1.25*limit_z).any(1)
        original = _mesh(points,colors,faces[strict])
        yield "baseline", original, 0, int(np.sum(strict & unsafe))
    adaptive, filled = proposal(z)
    if strict.any() and not np.array_equal(strict,adaptive):
        limited = strict & ~unsafe
        if limited.any() and not np.array_equal(limited,adaptive):
            yield "conservative", _mesh(points,colors,faces[limited]), 0, 0
            # Reuse only independently supported triangles on the same
            # Delaunay tessellation. No cross-component or cross-mask joins.
            union = limited | adaptive
            if (limited & ~adaptive).any() and (adaptive & ~limited).any():
                yield "continuity", _mesh(points,colors,faces[union]), filled, 0
    if adaptive.any():
        yield "adaptive", _mesh(points,colors,faces[adaptive]), filled, 0
    if not rigid:
        return
    # Regularize depth along each ray, never smooth across a large jump.
    dz = z[near]-z[ids,None]
    weights = valid * (abs(dz)<3*step_m) * np.exp(-.5*((dist/spacing[ids,None])**2 +
                                                      (dz/(1.6*step_m))**2))
    shift = np.clip((weights*dz).sum(1)/(1+weights.sum(1)),-.8*pitch,.8*pitch)
    # Isolated returns on a smooth patch can survive a bilateral filter. Only
    # pull one toward the neighborhood if most adjacent rays agree on one
    # side, with a bounded displacement. Leave depth cliffs and thin edges alone.
    median = np.median(dz,axis=1)
    consensus = valid & (np.abs(dz-median[:,None])<2*step_m)
    spike = ((consensus.sum(1)>=6) & (abs(median)>2*pitch)
             & (abs(median)<6*pitch) & ((dz*median[:,None]>0).sum(1)>=7))
    shift[spike] = np.clip(median[spike],-1.6*pitch,1.6*pitch)
    if np.max(abs(shift)) < .01*pitch:
        return
    filtered = cam.copy()
    filtered[ids] *= (1+shift/z[ids])[:,None]
    xyz = transform_points(np.linalg.inv(camera),filtered)
    keep, filled = proposal(filtered[:,2])
    if keep.any():
        yield "regularized", _mesh(xyz,colors,faces[keep]), filled, 0
