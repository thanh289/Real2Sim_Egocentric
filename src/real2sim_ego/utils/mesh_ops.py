"""Asset geometry builder: 3D Volumetric Hull / Ellipsoid / Box / 2.5D Extrusion, minimum collision
thickness clamping (>= 8mm) for thin/small objects, true RGB color, and CoACD convex decomposition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import numpy as np
import shapely.geometry as sgeom
import trimesh


@dataclass
class ObjectAssetSpec:
    """Unified physical + visual asset specification ready for MuJoCo export."""

    geom_kind: str  # "box" | "ellipsoid" | "cylinder" | "extruded_mesh"
    center_world_0: np.ndarray          # (3,) initial center in z=0 table world coordinates
    rot_world_0: np.ndarray             # (3, 3) initial orientation in table world coordinates
    visual_half_extents: np.ndarray     # (3,) (hx, hy, hz) in object local frame
    collision_half_extents: np.ndarray  # (3,) clamped so 2*hz >= min_collision_thickness_m
    rgba: List[float] = field(default_factory=lambda: [0.88, 0.52, 0.20, 1.0])
    visual_mesh_path: Optional[str] = None
    collision_mesh_paths: List[str] = field(default_factory=list)
    measured_height_m: float = 0.02


def _pca_2d_obb(xy: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    """Compute minimum-area 2D oriented bounding box on the table plane via convex-hull edge sweep."""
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
        R2 = np.array([[c, s], [-s, c]])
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
        hull_poly = poly.convex_hull
        coords = np.asarray(hull_poly.exterior.coords, dtype=np.float64)[:-1]
        if coords.shape[0] < 3:
            return trimesh.creation.box(extents=[0.04, 0.04, height])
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
            faces.append([ib, j, i])
            faces.append([it, n + i, n + j])
            faces.append([i, j, n + j])
            faces.append([i, n + j, n + i])
        return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)


def _build_3d_domed_hull_mesh(local_xyz_top: np.ndarray, height: float) -> trimesh.Trimesh:
    """Build a watertight 3D convex mesh wrapping visible upper 3D surface points + table footprint."""
    hz = 0.5 * float(height)
    # Shift Z from [0..height] into centered [-hz..+hz] local frame
    top_pts = local_xyz_top.copy()
    top_pts[:, 2] = np.clip(top_pts[:, 2] - hz, -hz, hz)
    # Add shrunk bottom footprint ring at z = -hz so object rests flat & stable on table without pancake look
    base_ring = top_pts[:, :3].copy()
    base_ring[:, :2] *= 0.78
    base_ring[:, 2] = -hz
    cloud = np.vstack([top_pts, base_ring])
    if cloud.shape[0] > 600:
        idx = np.linspace(0, cloud.shape[0] - 1, 600, dtype=int)
        cloud = cloud[idx]
    return trimesh.PointCloud(cloud).convex_hull


def build_tabletop_object_asset(
    obj_points_world: np.ndarray,
    out_mesh_dir: str | Path,
    min_collision_thickness_m: float = 0.008,
    box_fill_ratio_thresh: float = 0.82,
    cylinder_circularity_thresh: float = 0.84,
    coacd_threshold: float = 0.06,
    rgb_color: Optional[Sequence[float]] = None,
) -> ObjectAssetSpec:
    """Build a watertight, collision-safe 3D asset from Frame-0 clean tabletop object points.

    Key geometric guarantees:
    - Fixes top-down self-occlusion (`z_bottom = 0.0` for any tabletop object not suspended > 14 cm)
      so round/tall objects keep their full height above the table instead of becoming floating discs.
    - Uses `ellipsoid` for plump round fruits/objects (oranges, bell peppers), `box` for boxes/lids,
      and 3D domed hull / 2.5D extrusion for irregular shapes (starfruit, brackets, L-fittings).
    - Preserves real RGB color from the video frame.
    """
    if obj_points_world.shape[0] < 10:
        raise ValueError(f"Too few object 3D points ({obj_points_world.shape[0]}) to build asset.")

    rgba = (
        [float(rgb_color[0]), float(rgb_color[1]), float(rgb_color[2]), 1.0]
        if rgb_color is not None and len(rgb_color) >= 3
        else [0.88, 0.52, 0.20, 1.0]
    )

    # Filter depth outliers: trim outer 4% XY silhouette bleed before measuring height!
    xy_raw = obj_points_world[:, :2]
    med_xy = np.median(xy_raw, axis=0)
    rad = np.linalg.norm(xy_raw - med_xy[None, :], axis=-1)
    core_mask = rad <= np.percentile(rad, 96)
    core_pts = obj_points_world[core_mask] if np.count_nonzero(core_mask) >= 10 else obj_points_world

    z_vals = core_pts[:, 2]
    z_lo = float(np.percentile(z_vals, 5))
    z_hi = float(np.percentile(z_vals, 96))
    # Any tabletop object not held high in mid-air (> 14 cm) at unoccluded Frame 0 rests on `z = 0`!
    # (Previously `< 0.03` chopped off the self-occluded bottom half of 7-10 cm round fruits/boxes!)
    z_bottom = 0.0 if z_lo < 0.14 else z_lo
    measured_h = max(0.002, z_hi - z_bottom)

    xy = core_pts[:, :2]
    center_xy, yaw, half_xy = _pca_2d_obb(xy)

    c, s = np.cos(yaw), np.sin(yaw)
    rot_w_0 = np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    local_xy = (xy - center_xy[None, :]) @ rot_w_0[:2, :2]
    hull = sgeom.MultiPoint(local_xy).convex_hull
    poly = hull.buffer(0.0015)
    poly = poly.simplify(0.0012, preserve_topology=True)

    obb_area = max(1e-8, float(4.0 * half_xy[0] * half_xy[1]))
    poly_area = float(poly.area) if poly.area > 0 else obb_area
    poly_perim = float(poly.length) if poly.length > 0 else 1.0
    fill_ratio = hull.area / obb_area
    circularity = (4.0 * np.pi * poly_area) / (poly_perim ** 2 + 1e-12)
    aspect_xy = min(half_xy[0], half_xy[1]) / max(half_xy[0], half_xy[1], 1e-6)
    min_width_xy = float(2.0 * min(half_xy[0], half_xy[1]))

    # Round 3D objects (oranges, apples, bell peppers): if not genuinely paper-thin (< 1.5 cm),
    # compensate for monocular top-down depth flattening and model as a smooth 3D ellipsoid!
    # Sample the boundary by arc length, not by convex-hull vertex density.
    perimeter = poly.exterior if poly.geom_type == "Polygon" else None
    ellipse_error = np.inf
    if perimeter is not None:
        boundary = np.array([perimeter.interpolate(i/64, normalized=True).coords[0] for i in range(64)])
        ellipse_error = np.percentile(abs(np.linalg.norm(boundary / (half_xy + .0015), axis=1) - 1), 90)
    # Broad, hollow footprints with straight rims are poorly modelled as round fruit.
    inner = np.max(abs(local_xy / half_xy), axis=1) < .45
    rim = np.max(abs(local_xy / half_xy), axis=1) > .72
    hollow = (inner.sum() >= 12 and rim.sum() >= 12 and
              np.percentile(z_vals[rim],85) - np.median(z_vals[inner]) > .32*measured_h)
    # Use the unpadded hull. Padding small rounded fruit biases the box test.
    rectangular = fill_ratio >= max(.90, box_fill_ratio_thresh) and ellipse_error > .10
    open_container = min_width_xy > .13 and hollow and fill_ratio >= .67 and measured_h > .035
    box_like = rectangular or open_container
    if (not box_like and ellipse_error < .135 and circularity >= cylinder_circularity_thresh
            and aspect_xy >= .78 and measured_h >= max(.015,.52*min_width_xy)):
        measured_h = max(measured_h, 0.75 * min_width_xy)
        collision_h = max(measured_h, float(min_collision_thickness_m))
        vis_half = np.array([half_xy[0], half_xy[1], 0.5 * measured_h], dtype=np.float64)
        col_half = np.array([half_xy[0], half_xy[1], 0.5 * collision_h], dtype=np.float64)
        # Near-spherical fits have an ill-conditioned shortest axis. Preserve
        # volume and avoid inventing large spins to align a few mm of noise.
        if col_half.max() <= 1.12*col_half.min():
            col_half[:] = np.cbrt(np.prod(col_half))
            vis_half[:] = col_half
            measured_h = float(2*col_half[2])
        center_w_0 = np.array([center_xy[0], center_xy[1], z_bottom + col_half[2]], dtype=np.float64)
        return ObjectAssetSpec(
            geom_kind="ellipsoid",
            center_world_0=center_w_0,
            rot_world_0=rot_w_0,
            visual_half_extents=vis_half,
            collision_half_extents=col_half,
            rgba=rgba,
            measured_height_m=measured_h,
        )

    collision_h = max(measured_h, float(min_collision_thickness_m))
    vis_half = np.array([half_xy[0], half_xy[1], 0.5 * measured_h], dtype=np.float64)
    col_half = np.array([half_xy[0], half_xy[1], 0.5 * collision_h], dtype=np.float64)
    center_w_0 = np.array([center_xy[0], center_xy[1], z_bottom + col_half[2]], dtype=np.float64)

    # Thin circular discs (< 1.5 cm, e.g. round lid, coaster) -> cylinder
    if measured_h < .015 and not box_like and circularity >= cylinder_circularity_thresh and aspect_xy >= 0.78:
        radius = float(0.5 * (half_xy[0] + half_xy[1]))
        vis_half = np.array([radius, radius, 0.5 * measured_h], dtype=np.float64)
        col_half = np.array([radius, radius, 0.5 * collision_h], dtype=np.float64)
        return ObjectAssetSpec(
            geom_kind="cylinder",
            center_world_0=center_w_0,
            rot_world_0=rot_w_0,
            visual_half_extents=vis_half,
            collision_half_extents=col_half,
            rgba=rgba,
            measured_height_m=measured_h,
        )

    # Rectangular objects (cardboard box, keyboard, block, thin square lid) -> analytic box
    if box_like or poly.geom_type != "Polygon":
        return ObjectAssetSpec(
            geom_kind="open_box" if open_container else "box",
            center_world_0=center_w_0,
            rot_world_0=rot_w_0,
            visual_half_extents=vis_half,
            collision_half_extents=col_half,
            rgba=rgba,
            measured_height_m=measured_h,
        )

    # Irregular shapes (starfruit, L-fittings, tools): 3D domed hull if thick (>= 2cm), else 2.5D extrusion
    out_mesh_dir = Path(out_mesh_dir)
    out_mesh_dir.mkdir(parents=True, exist_ok=True)

    if measured_h >= 0.020 and core_pts.shape[0] >= 30:
        local_z = np.clip(core_pts[:, 2] - z_bottom, 0.0, measured_h)
        local_xyz = np.column_stack([local_xy, local_z])
        vis_mesh = _build_3d_domed_hull_mesh(local_xyz, height=measured_h)
        col_mesh = vis_mesh.copy()
    else:
        vis_mesh = _extrude_2d_polygon_safe(poly, height=measured_h)
        col_mesh = _extrude_2d_polygon_safe(poly, height=collision_h)

    vis_path = out_mesh_dir / "object_visual.obj"
    vis_mesh.export(vis_path)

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
    except Exception:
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
        rgba=rgba,
        visual_mesh_path=str(vis_path),
        collision_mesh_paths=col_paths,
        measured_height_m=measured_h,
    )
