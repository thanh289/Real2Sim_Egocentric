"""P6.4. Metric, reference-local meshes and proxies from NB2c observations."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from .utils.asset_quality import (assess_asset, mask_voids, opening_metrics,
                                  select_geometry, unavailable)
from .utils.cloud_quality import component_labels
from .utils.geometry3d import transform_points
from .utils.surface_repair import boundary_edges, split_regions, surfaces, trim_pinches

VERSION = "6.4.4.1"


def _main_patch(mesh):
    """Separate by face adjacency, including regions that meet only at a vertex."""
    groups = trimesh.graph.connected_components(mesh.face_adjacency,
                                                nodes=np.arange(len(mesh.faces)), engine="scipy")
    weights = np.asarray([mesh.area_faces[g].sum() for g in groups])
    best = int(weights.argmax())
    return mesh.submesh([groups[best]], append=True, repair=False), float(weights[best]/mesh.area)


def _backing(front, camera, pitch):
    """Close the observed patch with a thin synthetic back along the same rays.

    The positive offset preserves an observed cavity. A cap across the rim or a
    convex hull would fill it. This estimates neither true walls nor contents.
    """
    boundary, multiplicity = boundary_edges(front)
    if not len(boundary) or multiplicity>2 or np.bincount(boundary.ravel()).max()>2:
        return None, "nonmanifold_boundary"
    n = len(front.vertices)
    a,b = boundary.T
    thickness = float(np.clip(pitch, .0005, .004))
    cam = transform_points(camera, front.vertices)
    back = cam*(1.+thickness/cam[:,2:])
    vertices = np.vstack([front.vertices,transform_points(np.linalg.inv(camera),back)])
    faces = np.vstack([front.faces,front.faces[:,::-1]+n,
                       np.column_stack([b,a,a+n]),np.column_stack([b,a+n,b+n])])
    shell = trimesh.Trimesh(vertices=vertices,faces=faces,process=False,
                            vertex_colors=np.tile(front.visual.vertex_colors,(2,1)))
    if not shell.is_volume or shell.area_faces.min()<=0:
        return None, "invalid_shell"
    return shell, None


def _shaft(local, pitch):
    """A short stack of elliptical rings follows changing tool width and center."""
    x = local[:,0]
    lo,hi = np.percentile(x,[1,99])
    count = int(np.clip((hi-lo)/(3*pitch),3,24))
    bins = np.clip(((x-lo)*count/(hi-lo)).astype(int),0,count-1)
    if np.min(np.bincount(bins,minlength=count))<2:
        return None
    centers, radii = [], []
    for j in range(count):
        a,b = np.percentile(local[bins==j,1:],[5,95],axis=0)
        centers.append((a+b)/2)
        radii.append(np.maximum((b-a)/2,.5*pitch))
    angles = np.arange(12)*(2*np.pi/12)
    unit = np.column_stack([np.cos(angles),np.sin(angles)])
    yz = np.array(centers)[:,None]+unit*np.array(radii)[:,None]
    vertices = np.column_stack([np.repeat(np.linspace(lo,hi,count),12),yz.reshape(-1,2)])
    vertices = np.vstack([vertices,[lo,*centers[0]],[hi,*centers[-1]]])
    a = np.arange((count-1)*12)
    b = a+1-12*(a%12==11)
    start,end = 12*count,12*count+1
    faces = np.vstack([np.column_stack([a,b,a+12]),np.column_stack([b,b+12,a+12]),
                       [[start,j,i] for i,j in zip(a[:12],b[:12])],
                       [[end,i+12,j+12] for i,j in zip(a[-12:],b[-12:])]])
    return trimesh.Trimesh(vertices=vertices,faces=faces,process=False)


def _primitives(points, colors, labels, pitch, slender_only=False):
    """Fit each substantial component separately. Never span a hidden gap."""
    parts, kinds = [], []
    for k,count in enumerate(np.bincount(labels)):
        if count<max(8,.05*len(points)):
            continue
        cloud = points[labels==k]
        origin = np.median(cloud,axis=0)
        axes = np.linalg.svd(cloud-origin,full_matrices=False)[2].T
        axes[:,2] = np.cross(axes[:,0],axes[:,1])
        local = (cloud-origin)@axes
        lo,hi = np.percentile(local,[1,99],axis=0)
        span = np.maximum(hi-lo, pitch)
        slender = span[0]>=4*max(span[1:])
        if slender_only and not slender:
            return None, []
        # A single wide gap along the axis is not evidence for a solid shaft.
        if slender and np.diff(np.sort(local[:,0])).max()>4*pitch:
            continue
        part = _shaft(local,pitch) if slender and len(local)>=48 and np.ptp(local[:,1:])>pitch else None
        center = origin+axes@((hi+lo)/2)
        if part is not None:
            center = origin
            kinds.append("tapered_shaft")
        elif slender:
            part = trimesh.creation.cylinder(radius=.5*max(span[1:]),height=span[0],sections=16)
            part.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
            kinds.append("cylinder")
        else:
            part = trimesh.creation.box(extents=span)
            kinds.append("box")
        pose = np.eye(4)
        pose[:3,:3] = axes
        pose[:3,3] = center
        part.apply_transform(pose)
        part.visual.vertex_colors = np.tile(np.median(colors[labels==k],axis=0).astype(np.uint8),
                                             (len(part.vertices),1))
        parts.append(part)
    return (trimesh.util.concatenate(parts) if parts else None), kinds


def build_asset(data, meta, i, comparison=None):
    """Return a colored local mesh and auditable routing decision for one instance."""
    obj = meta["objects"][i]
    a,b = data["offsets"][i:i+2]
    points, rgb = data["xyz_local"][a:b], data["rgb"][a:b]
    info = dict(id=obj["id"],name=obj.get("name",obj["id"]), physical_type=obj["physical_type"],
                reconstruction_role=obj.get("reconstruction_role","active"),
                geometry_grade=obj["geometry_grade"],quality_flags=obj["quality_flags"],
                ref_frame=obj.get("ref_frame"),kind="skipped",reasons=[],**unavailable())
    if obj["geometry_grade"]=="insufficient" or obj["status"]!="WORLD":
        info["reasons"].append("insufficient_geometry_or_pose")
        return None,info
    t = obj["ref_index"]
    pose = data["T_world_from_local"][i]
    camera = np.linalg.inv(data["T_world_from_cam"][t]) @ pose
    if (len(points)<3 or not np.isfinite(points).all() or not np.isfinite(camera).all()
            or not data["fusion_valid"][t]):
        info["reasons"].append("invalid_observation")
        return None,info
    info["T_world_from_local"] = pose.tolist()
    pitch = obj["voxel_m"]
    labels = component_labels(points,pitch)
    mask = np.unpackbits(data["ref_masks_packed"][i],count=meta["width"],axis=-1).astype(bool)
    return _select(points, rgb, labels, pitch, camera, data["intrinsics_px"][t], mask, info, comparison)


def _fit(mesh, points, tree, pitch, primitive=False):
    """Two directions penalize both dropped observations and unsupported faces."""
    if primitive:
        # A cylinder only has vertices at its ends. Compare uniform surface
        # samples so the result is independent of the number of rings.
        sample, _ = trimesh.sample.sample_surface(mesh,min(16000,max(1024,4*len(points))),seed=0)
        weights = np.ones(len(sample))
        vertices = sample
    else:
        sample,weights,vertices = mesh.triangles_center,mesh.area_faces,mesh.vertices
    gaps = cKDTree(vertices).query(points)[0]
    dev = tree.query(sample)[0]
    error = .5*(np.minimum(gaps,5*pitch).mean() +
                np.average(np.minimum(dev,5*pitch),weights=weights))
    return dict(coverage=float((gaps<2.5*pitch).mean()),
                deviation_m=float(error),unsupported_area=float(
                    weights[dev>3*pitch].sum()/weights.sum()))


def _footprint(mesh, camera, K, mask):
    # Projected Delaunay triangles have disjoint interiors even after ray
    # smoothing and corner trimming. Sparse regions count by area, not density.
    homogeneous = transform_points(camera,mesh.vertices) @ K.T
    uv = homogeneous[:,:2]/homogeneous[:,2:]
    a,b,c = uv[mesh.faces].transpose(1,0,2)
    u,v = b-a,c-a
    area = .5*np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0]).sum()
    return float(min(1.,area/max(1,mask.sum())))


def _rank(fit, fraction, pitch, boundary_ratio):
    return float(fit["coverage"] - .18*fit["deviation_m"]/pitch -
                 .4*fit["unsupported_area"] - .15*(1-fraction) - .1*boundary_ratio -
                 .35*(1-fit.get("mask_coverage",1.)))


def _topology(mesh, mask_holes, openings):
    # A connected orientable patch projected without folds has Euler number
    # 1 - holes. Extruding a spurious hole creates a watertight tunnel.
    holes = max(0,1-int(mesh.euler_number))
    extra = openings.get("extra", max(0,holes-mask_holes))
    adjacent = mesh.face_adjacency
    if len(adjacent):
        a,b = mesh.face_normals[adjacent].transpose(1,0,2)
        roughness = float(np.mean(1-np.clip(np.sum(a*b,axis=1),-1.,1.)))
    else:
        roughness = 0.
    # Bounded penalties. Preserve supported folds and openings even if the
    # object is far from planar or has many real holes.
    if openings["measurable"]:
        # Keep distinguishing large defects past the review thresholds.
        total = openings["total_fraction"]/.015
        largest = openings["largest_fraction"]/.005
        extent = .65*total/(1+total) + .35*largest/(1+largest)
        penalty = .08*extra/(extra+2.) + .20*extent + .08*roughness
    else:
        penalty = .28 + .08*roughness
    return dict(holes=holes,excess_holes=extra,normal_variation=roughness,penalty=penalty,
                openings=openings)


def _select(points, rgb, labels, pitch, camera, K, mask, info, comparison):
    rigid = info["physical_type"]=="rigid"
    eligible = rigid and info["geometry_grade"]=="mesh_candidate"
    tree = cKDTree(points)
    voids,mask_holes = mask_voids(mask)
    mask_area = int(mask.sum())
    info["mask_holes"] = mask_holes
    attempts = info["attempts"] = []
    shells, proxies = [], []
    for name, raw, filled, unsafe in surfaces(points,rgb,labels,pitch,camera,K,mask,rigid):
        if name=="baseline":
            if comparison is not None:
                comparison["baseline"] = raw
            front, cuts = raw, 0
        else:
            front, cuts = trim_pinches(raw)
        main, fraction = _main_patch(front)
        fit = _fit(front,points,tree,pitch)
        fit["mask_coverage"] = _footprint(front,camera,K,mask)
        main_fit = _fit(main,points,tree,pitch) if len(main.faces)!=len(front.faces) else fit
        if main_fit is not fit:
            main_fit["mask_coverage"] = _footprint(main,camera,K,mask)
        boundary, _ = boundary_edges(front)
        ratio = len(boundary)/len(front.faces)
        topology = _topology(main,mask_holes,opening_metrics(main,camera,K,voids,mask_area))
        record = dict(method=name, observed_faces=len(front.faces), main_area_fraction=fraction,
                      cloud_coverage=main_fit["coverage"],proxy_coverage=fit["coverage"],
                      boundary_edges=len(boundary),trimmed_vertices=cuts,restored_faces=filled,
                      unsafe_faces=unsafe, surface_fit=fit, main_fit=main_fit,topology=topology)
        attempts.append(record)
        if not unsafe and len(front.faces)>=8 and fit["coverage"]>=.50:
            score = _rank(fit,fraction,pitch,ratio) - topology["penalty"]
            record["proxy_score"] = score
            proxies.append((score,front,record,"surface_proxy"))
        if not eligible:
            record["reason"] = "limited_or_nonrigid"
        elif fraction<.95 or main_fit["coverage"]<.92 or len(main.faces)<32:
            record["reason"] = "incomplete_mesh"
        else:
            shell, reason = _backing(main,camera,pitch)
            if shell is None:
                record["reason"] = reason
            elif unsafe:
                record["reason"] = "unsupported_edges"
            elif main_fit["mask_coverage"]<.65:
                record["reason"] = "missing_silhouette"
            elif main_fit["unsupported_area"]>.025 or main_fit["deviation_m"]>pitch:
                record["reason"] = "weak_depth_support"
            else:
                score = _rank(main_fit,fraction,pitch,ratio) - topology["penalty"]
                record.update(shell_score=score,front_vertices=len(main.vertices))
                shells.append((score,shell,record,"rigid_shell"))
        if name=="baseline":
            info["baseline_result"] = (record.get("reason") if record.get("reason") in
                ("nonmanifold_boundary","invalid_shell","incomplete_mesh","limited_or_nonrigid")
                else "rigid_shell")

    # Test simplified geometry only where a surface is missing or unreliable.
    # Keep the original identity and never promote a proxy to a measured shell.
    if rigid and not shells:
        best = max(proxies,key=lambda c:c[0]) if proxies else None
        if best is None or best[2]["proxy_coverage"]<.92 or best[2]["main_area_fraction"]<.90:
            segments = split_regions(points,labels,camera,K,mask)
            visible = segments>=0
            primitive,parts = _primitives(points[visible],rgb[visible],segments[visible],pitch,
                                          slender_only=bool(proxies))
            if primitive is not None:
                fit = _fit(primitive,points,tree,pitch,primitive=True)
                score = _rank(fit,1.,pitch,0.)
                record = dict(method="primitives",parts=parts,surface_fit=fit,proxy_score=score)
                attempts.append(record)
                if primitive.is_volume and fit["coverage"]>=.50 and fit["unsupported_area"]<=.1:
                    proxies.append((score,primitive,record,"primitive_proxy"))
                else:
                    record["reason"] = "weak_primitive_support"
    if not shells and not proxies:
        info["reasons"] += ["sparse_triangles" if attempts else "no_supported_triangles","no_safe_proxy"]
        return None,info
    _,mesh,chosen,kind = select_geometry(shells,proxies,attempts)
    info.update(kind=kind,selected=chosen["method"],vertices=len(mesh.vertices),
                faces=len(mesh.faces),watertight=bool(mesh.is_watertight),extent_m=mesh.extents.tolist())
    for key in ("main_area_fraction","cloud_coverage","observed_faces","front_vertices","parts"):
        if key in chosen:
            info[key] = chosen[key]
    if kind=="rigid_shell":
        info["synthetic_backing_m"] = float(np.clip(pitch,.0005,.004))
        if chosen["topology"]["excess_holes"]:
            info["reasons"].append("check_extra_openings")
    else:
        info["proxy_coverage"] = chosen["surface_fit"]["coverage"]
        info["reasons"].append(chosen.get("reason","approximate_geometry"))
    assess_asset(info,chosen,mesh)
    return mesh,info
