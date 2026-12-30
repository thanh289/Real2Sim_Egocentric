"""Stage 5 (Notebook 4b + Local Viewer): Auto-Filter + MuJoCo MJCF (.xml) Export + Side-by-Side Preview.

Features:
1. Automated Sanity Gate (`evaluate_auto_filter`): separates clean clips (`accepted`) from noisy edge
   cases (`_rejected/`, still saving previews in `_rejected/` so every clip can be visually audited).
2. Physics-valid MuJoCo MJCF `scene.xml` + `trajectory.npz`:
   - `z = 0` tabletop plane.
   - `active_object` supporting `ellipsoid`, `box`, `cylinder`, and `extruded_mesh` (+ CoACD) with
     true RGB color sampled from the video.
   - Full articulated 5-finger MANO hand skeletons: 21 joint spheres + 23 dynamic bone capsules per hand!
3. Synchronized 2x2 preview: RGB, ego camera, front and right grasp close-ups.
   encoded in browser-ready H.264, plus local interactive desktop 3D viewer (`--view_scene`).
"""

from __future__ import annotations

import argparse
import tempfile
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from tqdm import tqdm
from real2sim_ego.batch import run_batch

from real2sim_ego.utils.hand_skin import visual_model, update_surface
from real2sim_ego.config import PipelineConfig, load_config
from real2sim_ego.io_schema import load_stage_npz, save_stage_npz
from real2sim_ego.stages.stage2_sam2_moge import unpack_bool_masks
from real2sim_ego.utils.video import read_video_frames, write_mp4


# 20 finger phalanges + 3 palm web bars = 23 bone capsules forming a crystal-clear 3D hand!
from real2sim_ego.utils.grasp import BONES as MANO_BONE_PAIRS, PALM, walls
FINGERTIP_SET = {4, 8, 12, 16, 20}


def _quat_align_z_to_vec(vec: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return `(quat_wxyz, half_length)` aligning a MuJoCo local-Z capsule along 3D vector `vec`."""
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), 0.001
    u = vec / length
    uz = float(u[2])
    if uz > 0.99995:
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    elif uz < -0.99995:
        q = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    else:
        s = float(np.sqrt(2.0 * (1.0 + uz)))
        q = np.array([0.5 * s, -u[1] / s, u[0] / s, 0.0], dtype=np.float64)
    return q, max(0.0015, 0.5 * length)


def evaluate_auto_filter(
    s4_arrays: Dict[str, np.ndarray],
    s4_meta: Dict[str, Any],
    cfg: PipelineConfig,
) -> Tuple[bool, List[str]]:
    """Return `(accepted, rejection_reasons)` enforcing batch data-pipeline hygiene."""
    fcfg = cfg.stage5_mujoco
    reasons: List[str] = []

    obj_pos = s4_arrays["obj_pos_world"]
    obj_rot = s4_arrays["obj_rot_world"]
    col_half = np.asarray(s4_meta["asset"]["collision_half_extents"], dtype=np.float32)

    valid_ratio = float(s4_meta.get("valid_pose_ratio", 0.0))
    if valid_ratio < fcfg.min_valid_pose_ratio:
        reasons.append(f"low_valid_pose_ratio({valid_ratio:.2f}<{fcfg.min_valid_pose_ratio:.2f})")

    if int(s4_meta.get("frame0_obj_point_count", 0)) < 25:
        reasons.append("insufficient_frame0_object_points")

    lv = s4_arrays["left_valid"].astype(bool)
    rv = s4_arrays["right_valid"].astype(bool)
    if not (np.any(lv) or np.any(rv)):
        reasons.append("no_hands_detected_in_clip")

    if obj_pos.shape[0] >= 2:
        jumps = np.linalg.norm(np.diff(obj_pos, axis=0), axis=-1)
        max_jump = float(np.max(jumps))
        if max_jump > fcfg.max_frame_jump_m:
            reasons.append(f"excessive_frame_jump({max_jump:.3f}m>{fcfg.max_frame_jump_m:.3f}m)")

    lifted_frames = np.where((obj_pos[:, 2] - obj_pos[0, 2]) > 0.025)[0]
    if lifted_frames.size > 0 and "grasp_confidence" not in s4_arrays:
        lj = s4_arrays["left_joints_world"]
        rj = s4_arrays["right_joints_world"]

        min_dists: List[float] = []
        for t in lifted_frames:
            cand_pts = []
            if lv[t]:
                cand_pts.append(lj[t])
            if rv[t]:
                cand_pts.append(rj[t])
            if not cand_pts:
                min_dists.append(1.0)
                continue
            pts_h = np.concatenate(cand_pts, axis=0)
            local_h = (pts_h - obj_pos[t][None, :]) @ obj_rot[t]
            surf_dist = np.linalg.norm(np.maximum(np.abs(local_h) - col_half[None, :], 0.0), axis=-1)
            min_dists.append(float(np.min(surf_dist)))

        med_lift_dist = float(np.median(min_dists))
        if med_lift_dist > fcfg.max_floating_hand_dist_m:
            reasons.append(
                f"floating_object_without_hand({med_lift_dist:.3f}m>{fcfg.max_floating_hand_dist_m:.3f}m)"
            )

    return (len(reasons) == 0), reasons


def generate_mujoco_mjcf_xml(
    model_name: str,
    asset_meta: Dict[str, Any],
    init_obj_pos: np.ndarray,
    init_obj_quat_wxyz: np.ndarray,
    scene_mesh_dir: Path,
    density: float = 650.0,
    timestep: float = 0.002,
) -> str:
    """Build a standalone, human-readable MuJoCo MJCF XML string with full 5-finger skeleton hands."""
    geom_kind = asset_meta["geom_kind"]
    vis_h = asset_meta["visual_half_extents"]
    col_h = asset_meta["collision_half_extents"]
    rgba = asset_meta.get("rgba", [0.88, 0.52, 0.20, 1.0])
    rgb_str = f"{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f}"

    mesh_assets_xml: List[str] = []
    obj_geoms_xml: List[str] = []

    if geom_kind == "open_box":
        for index, (center, size) in enumerate(walls(col_h)):
            xyz = " ".join(f"{v:.6f}" for v in center)
            dims = " ".join(f"{v:.6f}" for v in size)
            obj_geoms_xml.append(
                f'      <geom name="wall_{index}" type="box" pos="{xyz}" size="{dims}" '
                f'rgba="{rgb_str} 1" density="{density:.1f}" friction="0.9 0.005 0.0001"/>')
    elif geom_kind == "box":
        obj_geoms_xml.append(
            f'      <geom name="obj_visual" type="box" size="{vis_h[0]:.4f} {vis_h[1]:.4f} {vis_h[2]:.4f}" '
            f'rgba="{rgb_str} 1.0" contype="0" conaffinity="0" group="1"/>'
        )
        obj_geoms_xml.append(
            f'      <geom name="obj_collision" type="box" size="{col_h[0]:.4f} {col_h[1]:.4f} {col_h[2]:.4f}" '
            f'density="{density:.1f}" friction="0.9 0.005 0.0001" margin="0.001" rgba="{rgb_str} 0.25" group="3"/>'
        )
    elif geom_kind == "ellipsoid":
        obj_geoms_xml.append(
            f'      <geom name="obj_visual" type="ellipsoid" size="{vis_h[0]:.4f} {vis_h[1]:.4f} {vis_h[2]:.4f}" '
            f'rgba="{rgb_str} 1.0" contype="0" conaffinity="0" group="1"/>'
        )
        obj_geoms_xml.append(
            f'      <geom name="obj_collision" type="ellipsoid" size="{col_h[0]:.4f} {col_h[1]:.4f} {col_h[2]:.4f}" '
            f'density="{density:.1f}" friction="0.9 0.005 0.0001" margin="0.001" rgba="{rgb_str} 0.25" group="3"/>'
        )
    elif geom_kind == "cylinder":
        obj_geoms_xml.append(
            f'      <geom name="obj_visual" type="cylinder" size="{vis_h[0]:.4f} {vis_h[2]:.4f}" '
            f'rgba="{rgb_str} 1.0" contype="0" conaffinity="0" group="1"/>'
        )
        obj_geoms_xml.append(
            f'      <geom name="obj_collision" type="cylinder" size="{col_h[0]:.4f} {col_h[2]:.4f}" '
            f'density="{density:.1f}" friction="0.9 0.005 0.0001" margin="0.001" rgba="{rgb_str} 0.25" group="3"/>'
        )
    else:
        scene_mesh_dir.mkdir(parents=True, exist_ok=True)
        vis_src = Path(asset_meta["visual_mesh_path"])
        vis_dst = scene_mesh_dir / vis_src.name
        if vis_src.exists() and vis_src.resolve() != vis_dst.resolve():
            shutil.copy2(vis_src, vis_dst)
        mesh_assets_xml.append(f'    <mesh name="obj_vis_mesh" file="meshes/{vis_dst.name}"/>')
        obj_geoms_xml.append(
            f'      <geom name="obj_visual" type="mesh" mesh="obj_vis_mesh" '
            f'rgba="{rgb_str} 1.0" contype="0" conaffinity="0" group="1"/>'
        )
        for idx, col_p in enumerate(asset_meta.get("collision_mesh_paths", [])):
            c_src = Path(col_p)
            c_dst = scene_mesh_dir / c_src.name
            if c_src.exists() and c_src.resolve() != c_dst.resolve():
                shutil.copy2(c_src, c_dst)
            m_name = f"obj_col_mesh_{idx:02d}"
            mesh_assets_xml.append(f'    <mesh name="{m_name}" file="meshes/{c_dst.name}"/>')
            obj_geoms_xml.append(
                f'      <geom name="obj_col_{idx:02d}" type="mesh" mesh="{m_name}" '
                f'density="{density:.1f}" friction="0.9 0.005 0.0001" margin="0.001" '
                f'rgba="{rgb_str} 0.25" group="3"/>'
            )

    # 21 joint spheres + 23 articulated bone capsules per hand!
    hand_bodies_xml: List[str] = []
    hand_styles = [
        ("left", "0.95 0.74 0.58 1.0", "0.22 0.85 0.52 1.0"),   # Warm skin bones + emerald fingertips (Left)
        ("right", "0.95 0.74 0.58 1.0", "0.30 0.65 1.00 1.0"),  # Warm skin bones + sky-blue fingertips (Right)
    ]
    for side, bone_rgba, tip_rgba in hand_styles:
        for j in range(21):
            is_tip = j in FINGERTIP_SET
            radius = 0.0075 if is_tip else (0.0105 if j == 0 else 0.0065)
            j_rgba = tip_rgba if (is_tip or j == 0) else bone_rgba
            col_attrs = 'contype="2" conaffinity="1" friction="1.1 0.01 0.0005"'
            hand_bodies_xml.append(
                f'    <body name="{side}_joint_{j:02d}" mocap="true" pos="0 0 2.5">\n'
                f'      <geom name="{side}_jgeom_{j:02d}" type="sphere" size="{radius:.4f}" rgba="{j_rgba}" {col_attrs}/>\n'
                f'    </body>'
            )
        for b_idx, (ja, jb) in enumerate(MANO_BONE_PAIRS):
            b_rad = 0.0055 if ja == 0 else 0.0048
            hand_bodies_xml.append(
                f'    <body name="{side}_bone_{b_idx:02d}" mocap="true" pos="0 0 2.5">\n'
                f'      <geom name="{side}_bgeom_{b_idx:02d}" type="capsule" size="{b_rad:.4f} 0.0180" '
                f'rgba="{bone_rgba}" contype="2" conaffinity="1"/>\n'
                f'    </body>'
            )

    p0 = f"{init_obj_pos[0]:.4f} {init_obj_pos[1]:.4f} {init_obj_pos[2]:.4f}"
    q0 = f"{init_obj_quat_wxyz[0]:.5f} {init_obj_quat_wxyz[1]:.5f} {init_obj_quat_wxyz[2]:.5f} {init_obj_quat_wxyz[3]:.5f}"
    cx, cy = float(init_obj_pos[0]), float(init_obj_pos[1])
    # Position overview camera matching egocentric desk perspective looking down at the workspace
    cam_pos = f"{cx:.4f} {cy - 0.52:.4f} 0.5200"
    light_pos = f"{cx:.4f} {cy - 0.25:.4f} 1.3500"
    mesh_block = "\n".join(mesh_assets_xml)
    obj_geom_block = "\n".join(obj_geoms_xml)
    hands_block = "\n".join(hand_bodies_xml)

    return f"""<mujoco model="{model_name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep:.4f}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>

  <visual>
    <headlight diffuse="0.65 0.65 0.65" ambient="0.38 0.38 0.38" specular="0.15 0.15 0.15"/>
    <rgba haze="0.14 0.18 0.24 1"/>
  </visual>

  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.72 0.56 0.38" rgb2="0.64 0.49 0.33"/>
    <material name="table_mat" texture="grid_tex" texrepeat="8 8" texuniform="true" reflectance="0.06"/>
{mesh_block}
  </asset>

  <worldbody>
    <light pos="{light_pos}" dir="0 0.25 -1" directional="true" castshadow="true"/>
    <camera name="ego_overview" pos="{cam_pos}" xyaxes="1 0 0 0 0.68 0.73" fovy="54"/>
    <camera name="grasp_front" pos="{cx:.4f} {cy + 0.52:.4f} {init_obj_pos[2] + 0.09:.4f}" xyaxes="-1 0 0 0 -0.173648 0.984808" fovy="34"/>
    <camera name="grasp_right" pos="{cx + 0.52:.4f} {cy:.4f} {init_obj_pos[2] + 0.09:.4f}" xyaxes="0 1 0 -0.173648 0 0.984808" fovy="34"/>
    <camera name="top_down" pos="{cx:.4f} {cy:.4f} 0.7500" xyaxes="1 0 0 0 1 0" fovy="50"/>

    <!-- z = 0 RANSAC-aligned tabletop plane (warm wooden grid) -->
    <geom name="tabletop" type="plane" size="1.2 1.2 0.02" pos="0 0 0"
          material="table_mat" friction="0.8 0.005 0.0001" contype="1" conaffinity="1"/>

    <!-- Reconstructed active interacted object -->
    <body name="active_object" pos="{p0}" quat="{q0}">
      <freejoint name="object_freejoint"/>
{obj_geom_block}
    </body>

    <!-- Articulated 21-joint + 23-bone MANO Left & Right hands -->
{hands_block}
  </worldbody>
</mujoco>
"""


def set_mujoco_frame_state(
    model: Any,
    data: Any,
    s4_arrays: Dict[str, np.ndarray],
    frame_idx: int,
    kinematic_object: bool = True,
) -> None:
    """Apply frame `frame_idx` hand joint + bone mocap poses (and object qpos if `kinematic_object=True`)."""
    import mujoco

    if kinematic_object:
        p = s4_arrays["obj_pos_world"][frame_idx]
        q = s4_arrays["obj_quat_wxyz"][frame_idx]
        data.qpos[:3] = p
        data.qpos[3:7] = q
        data.qvel[:] = 0.0

    sky_park = np.array([0.0, 0.0, 2.5], dtype=np.float64)
    for side in ("left", "right"):
        valid = bool(s4_arrays[f"{side}_valid"][frame_idx])
        joints = s4_arrays[f"{side}_joints_world"][frame_idx].astype(np.float64)

        for j in range(21):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_joint_{j:02d}")
            mocap_id = model.body_mocapid[body_id]
            if mocap_id >= 0:
                data.mocap_pos[mocap_id] = joints[j] if valid else sky_park

        for b_idx, (ja, jb) in enumerate(MANO_BONE_PAIRS):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_bone_{b_idx:02d}")
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_bgeom_{b_idx:02d}")
            mocap_id = model.body_mocapid[body_id]
            if mocap_id < 0:
                continue
            if not valid:
                data.mocap_pos[mocap_id] = sky_park
                continue
            pa, pb = joints[ja], joints[jb]
            quat, half_len = _quat_align_z_to_vec(pb - pa)
            data.mocap_pos[mocap_id] = 0.5 * (pa + pb)
            data.mocap_quat[mocap_id] = quat
            if geom_id >= 0:
                model.geom_size[geom_id, 1] = half_len

    if model.nskin:
        update_surface(model, s4_arrays, frame_idx)
    mujoco.mj_forward(model, data)


def _draw_mask_contours(
    rgb: np.ndarray,
    obj_mask: Optional[np.ndarray],
    left_mask: Optional[np.ndarray],
    right_mask: Optional[np.ndarray],
    frame_idx: int,
) -> np.ndarray:
    """Draw clean debug contours on original RGB frame for side-by-side comparison with MuJoCo."""
    canvas = rgb.copy()
    if obj_mask is not None and np.any(obj_mask):
        cnts, _ = cv2.findContours(obj_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cnts, -1, (50, 255, 80), 3)
    if left_mask is not None and np.any(left_mask):
        cnts, _ = cv2.findContours(left_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cnts, -1, (60, 220, 140), 2)
    if right_mask is not None and np.any(right_mask):
        cnts, _ = cv2.findContours(right_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cnts, -1, (80, 165, 255), 2)
    cv2.putText(
        canvas,
        f"Input RGB + Masks (f={frame_idx})",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    return canvas


def set_ego_camera(model, cam_id, arrays, t):
    from scipy.spatial.transform import Rotation
    pose = arrays["T_world_from_cam"][t]
    K = arrays["intrinsics_px"][t]
    h, w = arrays["image_hw"]
    R = pose[:3,:3] @ np.diag([1., -1., -1.])
    model.cam_pos[cam_id] = pose[:3,3]
    model.cam_quat[cam_id] = np.roll(Rotation.from_matrix(R).as_quat(), 1)
    model.cam_fovy[cam_id] = np.degrees(2*np.arctan(h/(2*K[1,1])))


def _grasp_readout(model, data, arrays, frame, pairs):
    """Signed minimum surface gap for simulated fingertip spheres, not grasp force."""
    import mujoco

    labels = []
    for side in ("left", "right"):
        value = "--"
        if pairs[side] and arrays[f"{side}_valid"][frame] and hasattr(mujoco, "mj_geomDistance"):
            distance = min(float(mujoco.mj_geomDistance(model, data, a, b, 0.5, None))
                           for a, b in pairs[side])
            if np.isfinite(distance):
                value = f"{distance * 1000:+.1f}" if distance < 0.5 else ">500"
        labels.append(f"{side[0].upper()} {value}")
    return "     ".join(labels)


def _caption(image, text, bottom=False):
    y = image.shape[0] - 34 if bottom else 0
    band = image[y:y+34]
    band[:] = (band.astype(np.float32) * .22 + [9, 17, 23]).astype(np.uint8)
    scale = min(.62, (image.shape[1] - 24) / max(1, cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0]))
    cv2.putText(image, text, (12, y+23), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (245, 250, 255), 1, cv2.LINE_AA)
    return image


def render_headless_preview_mp4(
    xml_path: Path,
    s4_arrays: Dict[str, np.ndarray],
    fps: float,
    out_mp4_path: Path,
    width: int = 640,
    height: int = 480,
    orig_frames_rgb: Optional[np.ndarray] = None,
    obj_masks: Optional[np.ndarray] = None,
    left_masks: Optional[np.ndarray] = None,
    right_masks: Optional[np.ndarray] = None,
    hand_visual: str = "skin",
) -> bool:
    """Render synchronized diagnostic panels at the same simulation state."""
    renderer = None
    if os.name != "nt" and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"
    try:
        import mujoco

        model = visual_model(xml_path, s4_arrays, hand_visual)
        data = mujoco.MjData(model)

        # Dynamically center overview camera over trajectory midpoint so whole motion stays framed!
        traj_mid_xy = np.median(s4_arrays["obj_pos_world"][:, :2], axis=0)
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ego_overview")
        if cam_id >= 0:
            model.cam_pos[cam_id] = np.array([traj_mid_xy[0], traj_mid_xy[1] - 0.54, 0.52])

        # Fixed world directions, following the object with constant magnification.
        cams = [model.camera(name).id for name in ("grasp_front", "grasp_right")]
        body = model.body("active_object").id
        colliders = [int(g) for g in np.flatnonzero(model.geom_bodyid == body)
                     if model.geom_contype[g] or model.geom_conaffinity[g]]
        pairs = {side: [(model.geom(f"{side}_jgeom_{tip:02d}").id, g)
                        for tip in sorted(FINGERTIP_SET) for g in colliders]
                 for side in ("left", "right")}
        radius = max((float(model.geom_rbound[g] + np.linalg.norm(model.geom_pos[g]))
                      for g in colliders), default=.08)
        distance = max(.54, 5.0 * radius)
        c, z = np.cos(np.deg2rad(10)), np.sin(np.deg2rad(10))
        offsets = distance * np.array([[0., c, z], [c, 0., z]])
        renderer = mujoco.Renderer(model, height=height, width=width)

        def render(name):
            renderer.update_scene(data, camera=name)
            return renderer.render().copy()

        frames = []
        for t, center in enumerate(s4_arrays["obj_pos_world"]):
            if "T_world_from_cam" in s4_arrays and cam_id >= 0:
                set_ego_camera(model, cam_id, s4_arrays, t)
            model.cam_pos[cams] = center + offsets
            set_mujoco_frame_state(model, data, s4_arrays, frame_idx=t, kinematic_object=True)
            ego = _caption(render("ego_overview"), f"EGO     f={t}     {t/fps:.2f} s")
            if orig_frames_rgb is not None and t < len(orig_frames_rgb):
                masks = [m[t] if m is not None and t < len(m) else None
                         for m in (obj_masks, left_masks, right_masks)]
                rgb = _draw_mask_contours(orig_frames_rgb[t], *masks, frame_idx=t)
                ref = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
            else:
                ref = _caption(render("top_down"), "TOP    /    fixed")
            front = _caption(render("grasp_front"), "FRONT    /    object follow")
            right = _caption(render("grasp_right"), "RIGHT    /    object follow")
            gap = _grasp_readout(model, data, s4_arrays, t, pairs)
            _caption(front, "Fingertip collider (mm)     " + gap, bottom=True)
            _caption(right, "+ gap     /     - penetration     /     -- unavailable", bottom=True)
            frames.append(np.vstack((np.hstack((ref, ego)), np.hstack((front, right)))))
        write_mp4(out_mp4_path, frames, fps=fps)
        return True
    except Exception as exc:
        print(f"[Stage 5] Offscreen preview render skipped ({exc}). XML + trajectory are still saved.")
        return False
    finally:
        if renderer is not None:
            renderer.close()


def launch_interactive_viewer(scene_dir: Path, dynamic_physics: bool = False, hand_visual: str = "skin") -> None:
    """Open MuJoCo's interactive desktop 3D viewer on Windows/macOS/Linux desktop."""
    import mujoco
    import mujoco.viewer

    xml_path = scene_dir / "scene.xml"
    traj_path = scene_dir / "trajectory.npz"
    arrays, meta = load_stage_npz(traj_path)
    fps = float(meta.get("fps", 15.0))
    T = arrays["obj_pos_world"].shape[0]

    model = visual_model(xml_path, arrays, hand_visual)
    data = mujoco.MjData(model)
    set_mujoco_frame_state(model, data, arrays, frame_idx=0, kinematic_object=True)

    substeps = max(1, int(round((1.0 / fps) / model.opt.timestep)))
    print(f"[Viewer] Playing {scene_dir.name} ({T} frames @ {fps:.1f} FPS, dynamic_physics={dynamic_physics})...")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        t = 0
        while viewer.is_running():
            t0 = time.perf_counter()
            if dynamic_physics:
                if t == 0:
                    set_mujoco_frame_state(model, data, arrays, frame_idx=0, kinematic_object=True)
                else:
                    set_mujoco_frame_state(model, data, arrays, frame_idx=t, kinematic_object=False)
                    for _ in range(substeps):
                        mujoco.mj_step(model, data)
            else:
                set_mujoco_frame_state(model, data, arrays, frame_idx=t, kinematic_object=True)

            viewer.sync()
            t = (t + 1) % T
            elapsed = time.perf_counter() - t0
            sleep_s = (1.0 / fps) - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)


def contact_quality(xml_path, arrays, meta, cfg):
    """Check the actual exported contact geometry, independently of the optimizer."""
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    body = model.body("active_object").id
    colliders = [int(i) for i in np.flatnonzero(model.geom_bodyid == body)
                 if model.geom_contype[i] or model.geom_conaffinity[i]]
    flags = arrays["grasp_confidence"]
    quality = dict(tolerance_mm=cfg.contact_tolerance_mm, video=meta.get("video_name",xml_path.parent.name), geometry=meta["asset"]["geom_kind"],
                   camera=meta.get("camera_quality", {"method": meta.get("camera_method")}),
                   hand_alignment=meta.get("hand_alignment", {}), contact={})
    reasons = []
    if not colliders or not hasattr(mujoco, "mj_geomDistance"):
        return quality, ["unavailable_collision_distance"]
    gaps = np.full(flags.shape, np.nan)
    skeleton = np.full(flags.shape, np.nan)
    groups = []
    for side in ("left","right"):
        groups.append([model.geom(f"{side}_jgeom_{k:02d}").id for k in range(21)] +
                      [model.geom(f"{side}_bgeom_{k:02d}").id for k in range(len(MANO_BONE_PAIRS))])
    quality["version"] = 3 if "placement" in meta else 2
    if "placement" in meta:
        quality.update(meta["placement"], tracker=meta["tracker"], events=meta["events"])
        if meta["placement"]["placement_success"] is False:
            reasons.append("unstable_placement")
    if meta.get("refinement") in ("skeleton_p4","skeleton_p41","skeleton_p50"):
        from real2sim_ego.utils.transport import validate_releases
        physics = validate_releases(model, arrays, meta)
        placement = dict(meta["placement"], **physics)
        placement["geometric_placement_success"] = placement["placement_success"]
        if physics["physics_stable"] is False:
            placement["placement_success"] = False
            reasons.append("unstable_physics_release")
        if not meta["events"] or any(e["release_frame"] is None for e in meta["events"]):
            reasons.append("incomplete_placement")
        if any(not e["lift_detected"] for e in meta["events"]):
            reasons.append("no_confirmed_lift")
        meta["placement"] = placement
        quality.update(placement, version=4.1)
        if meta.get("refinement")=="skeleton_p50":
            from real2sim_ego.utils.motion_quality import hand_motion
            quality.update(version=5, requested_tracker=meta.get("requested_tracker"),
                           tracking_quality=meta.get("tracking_quality", {}),
                           spa_attempts=meta.get("spa_attempts",[]),
                           motion=hand_motion(arrays,meta["events"],float(meta["fps"])))
    for t in range(len(flags)):
        set_mujoco_frame_state(model, data, arrays, t)
        for i, side in enumerate(("left","right")):
            if arrays[f"{side}_valid"][t]:
                distances = [1000*min(mujoco.mj_geomDistance(model,data,node,g,2.,None)
                                      for g in colliders) for node in groups[i]]
                gaps[t,i] = min(distances[k] for k in FINGERTIP_SET)
                skeleton[t,i] = min(distances)
    # For P1 evaluate unsupported lifts with the true geometry too, including
    # frames the confidence classifier has excluded from the grasp summary.
    z = arrays["obj_pos_world"][:,2]
    lifted = z > z[0]+.025
    nearest = np.where(np.isfinite(gaps), gaps, 2000.).min(axis=1)
    quality["lifted_frames"] = int(lifted.sum())
    quality["unsupported_lift_frames"] = int((lifted & (nearest > 1000*cfg.max_floating_hand_dist_m)).sum())
    if lifted.any() and np.median(nearest[lifted]) > 1000*cfg.max_floating_hand_dist_m:
        reasons.append("floating_object_without_hand")
    if not flags.any():
        reasons.append("no_supported_grasp")
    task = np.zeros(len(flags),bool)
    releasing = task.copy()
    for e in meta.get("events",[]):
        end = e["task_end_frame"]
        stop = len(flags) if end is None else end+1
        task[e["grasp_frame"]:stop] = True
        if e["place_frame"] is not None:
            releasing[e["place_frame"]:stop] = True
    for i, side in enumerate(("left","right")):
        active = (flags[:,i] > 0) & np.isfinite(gaps[:,i])
        valid = np.isfinite(gaps[:,i])
        d = gaps[active & valid,i]
        all_d = gaps[valid,i]
        penetration = max(0., -float(all_d.min())) if len(all_d) else None
        full = skeleton[active & valid,i]
        local = (arrays[f"{side}_joints_world"][:,PALM].mean(1)-arrays["obj_pos_world"])
        local = np.einsum("ti,tij->tj",local,arrays["obj_rot_world"])
        jumps = np.linalg.norm(np.diff(local, axis=0),axis=1)
        bad = np.flatnonzero(active[1:] & active[:-1] & (jumps > cfg.max_anchor_jump_m))+1
        fraction = float(np.mean(full < -cfg.max_skeleton_depth_mm)) if len(full) else None
        if fraction is not None and fraction > cfg.max_deep_fraction:
            reasons.append(f"{side}_skeleton_penetration")
        if len(bad):
            reasons.append(f"{side}_anchor_jump")
        pre = arrays.get(f"{side}_joints_pre_refine")
        wrist_mm = None
        if pre is not None and valid.any():
            shift = arrays[f"{side}_joints_world"][valid,0] - pre[valid,0]
            wrist_mm = float(1000*np.linalg.norm(shift,axis=1).max())
            if wrist_mm > 1000*cfg.max_wrist_correction_m:
                reasons.append(f"{side}_excess_wrist_correction")
        # Include both hands, even if the contact anchor was removed.
        phase = {}
        for name, mask in (("grasp",active), ("release",releasing), ("task",task)):
            use = mask & valid
            deep = np.flatnonzero(use & (skeleton[:,i]<-cfg.max_skeleton_depth_mm))
            phase[name] = dict(frames=int(use.sum()), deep_frames=deep.tolist(),
                               deep_fraction=float(len(deep)/use.sum()) if use.any() else None,
                               max_penetration_mm=max(0.,-float(skeleton[use,i].min())) if use.any() else None)
            if name=="task" and len(deep):
                reasons.append(f"{side}_task_penetration")
        quality["contact"][side] = dict(
            phases=phase,
            max_wrist_correction_mm=wrist_mm,
            anchor_jump_frames=bad.tolist(),
            skeleton_signed_mm=[round(float(x),2) if np.isfinite(x) else None for x in skeleton[:,i]],
            max_skeleton_penetration_mm=max(0.,-float(full.min())) if len(full) else None,
            deep_fraction=fraction,
            clean_contact_ratio=float(np.mean((abs(d)<=cfg.contact_tolerance_mm) &
                                              (full>=-cfg.max_skeleton_depth_mm))) if len(d) else None,
            grasp_frames=int(active.sum()), recovery_frames=int((flags[:,i]==1).sum()),
            median_gap_mm=float(np.median(d.clip(0))) if len(d) else None,
            p95_gap_mm=float(np.percentile(d.clip(0),95)) if len(d) else None,
            max_penetration_mm=penetration,
            contact_success_ratio=float(np.mean(abs(d)<=cfg.contact_tolerance_mm)) if len(d) else None,
            signed_min_mm=[round(float(x),2) if np.isfinite(x) else None for x in gaps[:,i]],
            confidence=flags[:,i].tolist())
        if len(d) >= 3 and np.percentile(d,95) > cfg.max_grasp_gap_mm:
            reasons.append(f"{side}_large_grasp_gap")
        if penetration is not None and penetration > cfg.max_tip_penetration_mm:
            reasons.append(f"{side}_tip_penetration")
    return quality, reasons


def export_batch_stage5(
    stage4_dir: Path,
    out_dir: Path,
    cfg: PipelineConfig,
    video_dir: Optional[Path] = None,
    stage2_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    s4_files = sorted(stage4_dir.glob("*.npz"))
    out_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {"accepted": [], "rejected": {}}
    def process(s4_npz, row):
        arrays, meta = load_stage_npz(s4_npz)
        vid_name = str(meta.get("video_name", s4_npz.stem))

        accepted, reasons = evaluate_auto_filter(arrays, meta, cfg)
        quality = None
        if "grasp_confidence" in arrays:
            with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
                scene_dir = Path(tmp)
                xml_str = generate_mujoco_mjcf_xml(
                    model_name=f"real2sim_{vid_name}",
                    asset_meta=meta["asset"],
                    init_obj_pos=arrays["obj_pos_world"][0],
                    init_obj_quat_wxyz=arrays["obj_quat_wxyz"][0],
                    scene_mesh_dir=scene_dir / "meshes",
                    density=cfg.stage4_asset_track_opt.default_density_kg_m3,
                    timestep=cfg.stage5_mujoco.timestep_s,
                )
                xml_path = scene_dir / "scene.xml"
                xml_path.write_text(xml_str, encoding="utf-8")
                quality, failures = contact_quality(xml_path, arrays, meta, cfg.stage5_mujoco)
                reasons.extend(failures)
                accepted = not reasons

        if accepted:
            scene_dir = out_dir / vid_name
        else:
            # Still export rejected clips under `_rejected/` so we can visually inspect failure modes!
            scene_dir = out_dir / "_rejected" / vid_name

        scene_dir.mkdir(parents=True, exist_ok=True)

        xml_str = generate_mujoco_mjcf_xml(
            model_name=f"real2sim_{vid_name}",
            asset_meta=meta["asset"],
            init_obj_pos=arrays["obj_pos_world"][0],
            init_obj_quat_wxyz=arrays["obj_quat_wxyz"][0],
            scene_mesh_dir=scene_dir / "meshes",
            density=cfg.stage4_asset_track_opt.default_density_kg_m3,
            timestep=cfg.stage5_mujoco.timestep_s,
        )
        xml_path = scene_dir / "scene.xml"
        xml_path.write_text(xml_str, encoding="utf-8")
        if quality is not None:
            quality.update(accepted=accepted, reasons=reasons)
            for side, phases in quality.get("motion",{}).items():
                task = phases["task"]
                peaks = {k:(v["max_step_mm"],v["peak_frame"]) for k,v in task.items()}
                tqdm.write(f"[Motion] {vid_name} {side} (mm, frame) {peaks}")
            (scene_dir / "quality_report.json").write_text(
                json.dumps(quality, indent=2, allow_nan=False), encoding="utf-8")
            tqdm.write(f"[Quality] {vid_name}: " + str({
                k: {key: v[key] for key in ("p95_gap_mm", "deep_fraction", "clean_contact_ratio",
                                             "anchor_jump_frames", "max_wrist_correction_mm")}
                for k,v in quality["contact"].items()}))
        if meta.get("refinement") in ("skeleton_p4","skeleton_p41","skeleton_p50"):
            save_stage_npz(scene_dir/"trajectory.npz",arrays,meta)
        else:
            shutil.copy2(s4_npz, scene_dir / "trajectory.npz")
        if "placement" in meta:
            manifest = dict(task=meta["task"], fps=meta["fps"], tracker=meta["tracker"],
                            events=meta["events"], accepted=accepted, **meta["placement"])
            # Keep frame zero and all full-length streams in trajectory.npz for preview.
            # Export only confirmed intervals, with explicit source frame indices.
            fields = ("obj_pos_world", "obj_rot_world", "obj_quat_wxyz", "left_joints_world",
                      "right_joints_world", "left_valid", "right_valid", "task_state",
                      "grasp_confidence", "contact_flags", "pose_source", "pose_inliers")
            indices = [np.arange(e["grasp_frame"],e["task_end_frame"]+1)
                       for e in meta["events"] if e["task_end_frame"] is not None
                       and e.get("lift_detected",True)]
            if indices:
                ids = np.concatenate(indices)
                save_stage_npz(scene_dir/"pick_place.npz",
                               dict(source_frame=ids, **{k:arrays[k][ids] for k in fields}), manifest)
            else:
                # A rerun without a complete task must not expose a stale segment.
                (scene_dir/"pick_place.npz").unlink(missing_ok=True)
            (scene_dir/"task.json").write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding="utf8")
            tqdm.write(f"[Placement] {vid_name} {meta['placement']}")

        if cfg.stage5_mujoco.render_preview_mp4:
            orig_frames = None
            om, lm, rm = None, None, None
            if video_dir is not None:
                vid_candidates = list(video_dir.rglob(f"{vid_name}.*"))
                if vid_candidates:
                    orig_frames, _, _ = read_video_frames(
                        vid_candidates[0],
                        target_fps=cfg.video.target_fps,
                        max_long_side=cfg.video.max_long_side,
                    )
            if stage2_dir is not None and (stage2_dir / f"{vid_name}.npz").exists():
                s2_arr, s2_m = load_stage_npz(stage2_dir / f"{vid_name}.npz")
                w_m = int(s2_m["width"])
                if "clean_obj_masks_packed" in arrays:
                    om = unpack_bool_masks(arrays["clean_obj_masks_packed"], width=w_m)
                else:
                    om = unpack_bool_masks(s2_arr["obj_masks_packed"], width=w_m)
                lm = unpack_bool_masks(s2_arr["left_masks_packed"], width=w_m)
                rm = unpack_bool_masks(s2_arr["right_masks_packed"], width=w_m)

            row["preview"] = render_headless_preview_mp4(
                xml_path=xml_path,
                s4_arrays=arrays,
                fps=float(meta.get("fps", 15.0)),
                out_mp4_path=scene_dir / "preview.mp4",
                width=cfg.stage5_mujoco.preview_width,
                height=cfg.stage5_mujoco.preview_height,
                orig_frames_rgb=orig_frames,
                obj_masks=om,
                left_masks=lm,
                right_masks=rm,
                hand_visual=cfg.stage5_mujoco.hand_visual,
            )

        if accepted:
            report["accepted"].append(vid_name)
            tqdm.write(f"[Stage 5] ACCEPTED {vid_name} (kind={meta['asset']['geom_kind']}) -> {xml_path}")
        else:
            report["rejected"][vid_name] = reasons
            tqdm.write(f"[Stage 5] REJECTED {vid_name}: {', '.join(reasons)} (audit preview in _rejected/)")

    run_batch(s4_files, process, 5, None, out_dir)
    batch = json.loads((out_dir / "stage5_report.json").read_text(encoding="utf8"))
    report["failed"] = {r["video"]:r["reason"] for r in batch["clips"] if r["status"] != "OK"}
    report_path = out_dir / "batch_filter_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5: MuJoCo MJCF Export, Auto-Filter & Interactive Viewer")
    parser.add_argument("--stage4_dir", type=str, default=None, help="Folder of stage4 .npz outputs")
    parser.add_argument("--out_dir", type=str, default=None, help="Output folder for MuJoCo scenes")
    parser.add_argument("--video_dir", type=str, default=None, help="Optional raw video folder for side-by-side preview")
    parser.add_argument("--stage2_dir", type=str, default=None, help="Optional stage2 folder for mask contour overlay")
    parser.add_argument("--view_scene", type=str, default=None, help="Path to an exported scene folder to view interactively")
    parser.add_argument("--dynamic_physics", action="store_true", help="Enable full dynamic MuJoCo stepping in viewer")
    parser.add_argument("--hand_visual", choices=["skin", "skeleton"])
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.hand_visual:
        cfg.stage5_mujoco.hand_visual = args.hand_visual
    if args.view_scene:
        launch_interactive_viewer(Path(args.view_scene), dynamic_physics=args.dynamic_physics,
                                  hand_visual=cfg.stage5_mujoco.hand_visual)
        return

    if not args.stage4_dir or not args.out_dir:
        parser.error("Provide either `--view_scene <scene_dir>` OR both `--stage4_dir` and `--out_dir`.")

    report = export_batch_stage5(
        Path(args.stage4_dir),
        Path(args.out_dir),
        cfg,
        video_dir=Path(args.video_dir) if args.video_dir else None,
        stage2_dir=Path(args.stage2_dir) if args.stage2_dir else None,
    )
    print(
        f"[Stage 5 Summary] Accepted: {len(report['accepted'])} | Rejected: {len(report['rejected'])} | Failed: {len(report['failed'])}"
    )


if __name__ == "__main__":
    main()
