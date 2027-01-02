"""P6.4. Metric, reference-local meshes and proxies from NB2c observations."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree
import trimesh

from .utils.cloud_quality import component_labels
from .utils.geometry3d import transform_points

VERSION = "6.4.2"


def _surface(points, colors, labels, pitch, camera, K, mask):
    """Triangulate in the reference image. Keep depth relief and real holes."""
    cam = transform_points(camera, points)
    projected = cam @ K.T
    uv = projected[:,:2]/projected[:,2:].clip(.001)
    x,y = np.rint(uv).astype(int).T
    h,w = mask.shape
    ok = (cam[:,2]>.01) & (x>=0) & (y>=0) & (x<w) & (y<h)
    ids = np.flatnonzero(ok)
    ids = ids[mask[y[ids],x[ids]]]
    # Use the frontmost sample per pixel, as in a depth buffer.
    ids = ids[np.argsort(cam[ids,2])]
    ids = ids[np.unique(y[ids]*w+x[ids], return_index=True)[1]]
    if len(ids)<3:
        return None
    try:
        faces = ids[Delaunay(uv[ids]).simplices]
    except QhullError:
        return None
    # Delaunay is CCW in x-right, y-down, so reverse the front toward the camera.
    faces = faces[:,::-1]
    step_px = max(1., np.sqrt(mask.sum()/len(ids)))
    step_m = max(pitch, step_px*np.median(cam[ids,2])/min(K[0,0],K[1,1]))
    tri = uv[faces]
    edge = tri - np.roll(tri,1,axis=1)
    lengths = np.linalg.norm(edge,axis=2)
    chords = np.linalg.norm(points[faces]-points[np.roll(faces,1,axis=1)],axis=2)
    keep = ((lengths.max(1)<3.25*step_px) & (chords.max(1)<4.5*step_m)
            & (np.ptp(labels[faces],axis=1)==0))
    # A constrained edge must stay inside the same measured silhouette.
    regions = cv2.connectedComponents(mask.astype(np.uint8))[1]
    keep &= np.ptp(regions[y[faces],x[faces]],axis=1)==0
    for samples in (tri-edge*.25, tri-edge*.5, tri-edge*.75, tri.mean(1,keepdims=True)):
        sx,sy = np.rint(samples).astype(int).transpose(2,0,1)
        keep &= mask[sy,sx].all(axis=1)
    faces = faces[keep]
    if not len(faces):
        return None
    ids, inverse = np.unique(faces,return_inverse=True)
    return trimesh.Trimesh(vertices=points[ids],faces=inverse.reshape(-1,3),
                           vertex_colors=colors[ids],process=False)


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
    edges = front.edges
    _, idx, counts = np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    boundary = edges[idx[counts==1]]
    if not len(boundary) or counts.max()>2 or np.bincount(boundary.ravel()).max()>2:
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


def _primitives(points, colors, labels, pitch):
    """Fit each substantial component separately. Never span a hidden gap."""
    parts, kinds = [], []
    for k,count in enumerate(np.bincount(labels)):
        if count<max(8,.05*len(points)):
            continue
        cloud = points[labels==k]
        origin = np.median(cloud,axis=0)
        axes = np.linalg.svd(cloud-origin,full_matrices=False)[2].T
        axes[:,2] = np.cross(axes[:,0],axes[:,1])
        lo,hi = np.percentile((cloud-origin)@axes,[1,99],axis=0)
        span = np.maximum(hi-lo, pitch)
        if span[0]>=4*max(span[1:]):
            part = trimesh.creation.cylinder(radius=.5*max(span[1:]),height=span[0],sections=16)
            part.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
            kinds.append("cylinder")
        else:
            part = trimesh.creation.box(extents=span)
            kinds.append("box")
        pose = np.eye(4)
        pose[:3,:3] = axes
        pose[:3,3] = origin+axes@((hi+lo)/2)
        part.apply_transform(pose)
        part.visual.vertex_colors = np.tile(np.median(colors[labels==k],axis=0).astype(np.uint8),
                                             (len(part.vertices),1))
        parts.append(part)
    return (trimesh.util.concatenate(parts) if parts else None), kinds


def build_asset(data, meta, i):
    """Return a colored local mesh and auditable routing decision for one instance."""
    obj = meta["objects"][i]
    a,b = data["offsets"][i:i+2]
    points, rgb = data["xyz_local"][a:b], data["rgb"][a:b]
    info = dict(id=obj["id"],name=obj.get("name",obj["id"]), physical_type=obj["physical_type"],
                reconstruction_role=obj.get("reconstruction_role","active"),
                geometry_grade=obj["geometry_grade"],quality_flags=obj["quality_flags"],
                ref_frame=obj.get("ref_frame"),kind="skipped",reasons=[])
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
    front = _surface(points,rgb,labels,pitch,camera,data["intrinsics_px"][t],mask)
    rigid = obj["physical_type"]=="rigid"
    mesh = None
    if front is not None:
        main, fraction = _main_patch(front)
        # Compare back to all measured points, including any dropped components.
        gaps = cKDTree(main.vertices).query(points)[0]
        coverage = float(np.mean(gaps<2.5*pitch))
        info.update(main_area_fraction=fraction,cloud_coverage=coverage,
                    observed_faces=len(front.faces))
        if rigid and obj["geometry_grade"]=="mesh_candidate":
            if fraction<.95 or coverage<.92 or len(main.faces)<32:
                info["reasons"].append("incomplete_mesh")
            else:
                mesh, reason = _backing(main,camera,pitch)
                if mesh is not None:
                    info.update(kind="rigid_shell",front_vertices=len(main.vertices),
                                synthetic_backing_m=float(np.clip(pitch,.0005,.004)))
                else:
                    info["reasons"].append(reason)
        else:
            info["reasons"].append("limited_or_nonrigid")
        if mesh is None:
            # A few isolated triangles do not represent the observed surface.
            # Test spatial support instead of vertex count, since several views
            # may project to the same pixel.
            support = cKDTree(front.vertices).query(points)[0]
            info["proxy_coverage"] = float(np.mean(support<2.5*pitch))
            if len(front.faces)>=8 and info["proxy_coverage"]>=.50:
                mesh = front
                info["kind"] = "surface_proxy"
            else:
                info["reasons"].append("sparse_triangles")
    else:
        info["reasons"].append("no_supported_triangles")
    if mesh is None and rigid:
        mesh, parts = _primitives(points,rgb,labels,pitch)
        if mesh is not None:
            info.update(kind="primitive_proxy",parts=parts)
    if mesh is None:
        info["reasons"].append("no_safe_proxy")
        return None,info
    info.update(vertices=len(mesh.vertices),faces=len(mesh.faces),
                watertight=bool(mesh.is_watertight),extent_m=mesh.extents.tolist())
    return mesh,info
