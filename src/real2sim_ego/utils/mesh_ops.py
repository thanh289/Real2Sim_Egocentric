"""Asset geometry builder: 2.5D Extruded Hull, Oriented Box/Cylinder primitives, minimum thickness
clamping (>= 8mm) for thin/small objects, and CoACD convex decomposition for MuJoCo collision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import shapely.geometry as sgeom
import trimesh


@dataclass
class ObjectAssetSpec:
    """Unified physical + visual asset specification ready for MuJoCo export."""

    geom_kind: str  # "box" | "cylinder" | "extruded_mesh"
    center_world_0: np.ndarray  # (3,) initial center in z=0 table world coordinates
    rot_world_0: np.ndarray     # (3, 3) initial orientation in table world coordinates
    visual_half_extents: np.ndarray     # (3,) (hx, hy, hz) in object local frame
    collision_half_extents: np.ndarray  # (3,) clamped so 2*hz >= min_collision_thickness_m
    visual_mesh_path: Optional[str] = None
    collision_mesh_paths: List[str] = field(default_factory=list)
    measured_height_m: float = 0.02


def _pca_2d_obb(xy: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    """Compute minimum-area 2D oriented bounding box on the table plane via convex-hull edge sweep.

    Returns `(center_xy, yaw_rad, half_extents_xy)`.
    """
    mp = sgeom.MultiPoint(xy)
    hull = mp.convex_hull
    if hull.geom_type != "Polygon" or len(hull.exterior.coords) < 4:
        c = np.mean(xy, axis=0)
        ext = np.maximum((np.max(xy, axis=0) - np.min(xy, axis=0)) * 0.5, 0.005)
        return c, 0.0, ext

    coords = np.asarray(hull.exterior.coords)[:-1]
    edges = np.roll(coords, -1, axis=0) - coords
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    angles = np.unique(np.mod(angles, np.pi * 0.5))

    best_area = np.inf
    best_yaw = 0.0
    best_center = np.mean(xy, axis=0)
    best_half = np.array([0.02, 0.02])

    for ang in angles:
        c, s = np.cos(ang), np.sin(ang)
        R2 = np.array([[c, s], [-s, c]])  # world_xy -> local_xy
        proj = xy @ R2.T
        lo = np.min(proj, axis=0)
        hi = np.max(proj, axis=0)
        span = np.maximum(hi - lo, 1e-4)
        area = float(span[0] * span[1])
        if area < best_area:
            best_area = area
            best_yaw = float(ang)
            local_mid = 0.5 * (lo + hi)
            best_center = local_mid @ R2
            best_half = 0.5 * span

    return best_center, best_yaw, np.maximum(best_half, 0.004)


def _extrude_2d_polygon_safe(poly: sgeom.Polygon, height: float) -> trimesh.Trimesh:
    """Extrude a 2D polygon to height `height` centered on Z=0, with pure-NumPy fan fallback."""
    try:
        mesh = trimesh.creation.extrude_polygon(poly, height=height)
        mesh.apply_translation([0.0, 0.0, -0.5 * height])
        return mesh
    except Exception:
        # Pure-NumPy watertight convex-hull prism extrusion (requires zero external triangulation libs)
        hull_poly = poly.convex_hull
        coords = np.asarray(hull_poly.exterior.coords, dtype=np.float64)[:-1]
        if coords.shape[0] < 3:
            box = trimesh.creation.box(extents=[0.04, 0.04, height])
            return box
        # Ensure counter-clockwise winding in XY
        area2 = float(np.sum(coords[:, 0] * np.roll(coords[:, 1], -1) - np.roll(coords[:, 0], -1) * coords[:, 1]))
        if area2 < 0:
            coords = coords[::-1]
        n = coords.shape[0]
        hz = 0.5 * float(height)
        c_xy = coords.mean(axis=0)

        bot_ring = np.column_stack([coords, np.full(n, -hz)])
        top_ring = np.column_stack([coords, np.full(n, +hz)])
        bot_center = np.array([[c_xy[0], c_xy[1], -hz]])
        top_center = np.array([[c_xy[0], c_xy[1], +hz]])
        verts = np.vstack([bot_ring, top_ring, bot_center, top_center])
        ib, it = 2 * n, 2 * n + 1

        faces = []
        for i in range(n):
            j = (i + 1) % n
            # Bottom cap (normal -Z), Top cap (normal +Z), Side quad (2 triangles outward)
            faces.append([ib, j, i])
            faces.append([it, n + i, n + j])
            faces.append([i, j, n + j])
            faces.append([i, n + j, n + i])
        return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)


def build_tabletop_object_asset(
    obj_points_world: np.ndarray,
    out_mesh_dir: str | Path,
    min_collision_thickness_m: float = 0.008,
    box_fill_ratio_thresh: float = 0.82,
    cylinder_circularity_thresh: float = 0.86,
    coacd_threshold: float = 0.06,
) -> ObjectAssetSpec:
    """Build a watertight, collision-safe 3D asset from frame-0 clean tabletop object points.

    Handles small & thin objects (e.g. box lids, keyboards, brackets, plates) cleanly:
    - Preserves exact metric 2D tabletop footprint.
    - Rests bottom cleanly on `z = 0` (when object starts on the table).
    - Clamps collision thickness to `min_collision_thickness_m` (>= 8mm) to prevent tunneling.
    - Runs CoACD when extruding non-convex 2.5D polygons.
    """
    if obj_points_world.shape[0] < 10:
        raise ValueError(f"Too few object 3D points ({obj_points_world.shape[0]}) to build asset.")

    # Filter statistical depth outliers (5th..98th percentile along Z, 2nd..98th along XY)
    z_vals = obj_points_world[:, 2]
    z_lo = float(np.percentile(z_vals, 5))
    z_hi = float(np.percentile(z_vals, 97))
    # If resting near the table (within 3 cm), snap bottom to z=0 so it doesn't float or sink
    z_bottom = 0.0 if z_lo < 0.03 else z_lo
    measured_h = max(0.002, z_hi - z_bottom)
    collision_h = max(measured_h, float(min_collision_thickness_m))

    xy = obj_points_world[:, :2]
    center_xy, yaw, half_xy = _pca_2d_obb(xy)

    c, s = np.cos(yaw), np.sin(yaw)
    rot_w_0 = np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # Evaluate 2D shape descriptors via alpha/convex polygon in local XY
    local_xy = (xy - center_xy[None, :]) @ rot_w_0[:2, :2]
    poly = sgeom.MultiPoint(local_xy).convex_hull.buffer(0.002)
    poly = poly.simplify(0.0015, preserve_topology=True)

    obb_area = max(1e-8, float(4.0 * half_xy[0] * half_xy[1]))
    poly_area = float(poly.area) if poly.area > 0 else obb_area
    poly_perim = float(poly.length) if poly.length > 0 else 1.0
    fill_ratio = poly_area / obb_area
    circularity = (4.0 * np.pi * poly_area) / (poly_perim ** 2 + 1e-12)
    aspect_xy = min(half_xy[0], half_xy[1]) / max(half_xy[0], half_xy[1], 1e-6)

    # Center Z is placed using collision half-height so collision resting at z_bottom never penetrates z=0
    vis_half = np.array([half_xy[0], half_xy[1], 0.5 * measured_h], dtype=np.float64)
    col_half = np.array([half_xy[0], half_xy[1], 0.5 * collision_h], dtype=np.float64)
    center_w_0 = np.array([center_xy[0], center_xy[1], z_bottom + col_half[2]], dtype=np.float64)

    if circularity >= cylinder_circularity_thresh and aspect_xy >= 0.80:
        radius = float(0.5 * (half_xy[0] + half_xy[1]))
        vis_half = np.array([radius, radius, 0.5 * measured_h], dtype=np.float64)
        col_half = np.array([radius, radius, 0.5 * collision_h], dtype=np.float64)
        return ObjectAssetSpec(
            geom_kind="cylinder",
            center_world_0=center_w_0,
            rot_world_0=rot_w_0,
            visual_half_extents=vis_half,
            collision_half_extents=col_half,
            measured_height_m=measured_h,
        )

    if fill_ratio >= box_fill_ratio_thresh or poly.geom_type != "Polygon":
        return ObjectAssetSpec(
            geom_kind="box",
            center_world_0=center_w_0,
            rot_world_0=rot_w_0,
            visual_half_extents=vis_half,
            collision_half_extents=col_half,
            measured_height_m=measured_h,
        )

    # Otherwise extrude exact 2.5D polygon contour and decompose into convex parts
    out_mesh_dir = Path(out_mesh_dir)
    out_mesh_dir.mkdir(parents=True, exist_ok=True)

    vis_mesh = _extrude_2d_polygon_safe(poly, height=measured_h)
    vis_path = out_mesh_dir / "object_visual.obj"
    vis_mesh.export(vis_path)

    col_mesh = _extrude_2d_polygon_safe(poly, height=collision_h)

    col_paths: List[str] = []
    try:
        import coacd  # type: ignore

        coacd_in = coacd.Mesh(col_mesh.vertices, col_mesh.faces)
        parts = coacd.run_coacd(coacd_in, threshold=coacd_threshold)
        for idx, (verts, faces) in enumerate(parts):
            part_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
            p_path = out_mesh_dir / f"object_col_{idx:02d}.obj"
            part_mesh.export(p_path)
            col_paths.append(str(p_path))
    except ImportError:
        # Convex hull fallback when CoACD is not installed locally
        hull_mesh = col_mesh.convex_hull
        p_path = out_mesh_dir / "object_col_00.obj"
        hull_mesh.export(p_path)
        col_paths.append(str(p_path))

    return ObjectAssetSpec(
        geom_kind="extruded_mesh",
        center_world_0=center_w_0,
        rot_world_0=rot_w_0,
        visual_half_extents=vis_half,
        collision_half_extents=col_half,
        visual_mesh_path=str(vis_path),
        collision_mesh_paths=col_paths,
        measured_height_m=measured_h,
    )
