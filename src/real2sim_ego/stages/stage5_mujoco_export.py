"""Stage 5 (Notebook 4b + Local Viewer): Auto-Filter + MuJoCo MJCF (.xml) Export + Headless EGL Preview.

Features:
1. Automated Sanity Gate (`evaluate_auto_filter`): drops ~15-20% failed reconstructions (e.g. black
   glove edge cases where hands went undetected during object lift, or sudden 6DoF jumps > 15 cm).
2. Generates a clean, physics-valid MuJoCo MJCF `scene.xml` + `trajectory.npz`:
   - `z = 0` tabletop plane with realistic friction.
   - Dynamic rigid `active_object` with `<freejoint/>`, separate visual geom (true measured thickness)
     and collision geom(s) (`>= 8mm` thickness or CoACD convex hulls, `density=650 kg/m^3`).
   - 21-joint MANO Left & Right hand mocap spheres (with collision enabled on fingertips & palm so
     you can run either kinematic replay OR physical contact auditing inside MuJoCo).
3. Headless offscreen video rendering (`MUJOCO_GL=egl` on Kaggle) AND interactive local 3D viewer
   (`python -m real2sim_ego.stages.stage5_mujoco_export --view_scene outputs/mujoco/<video_name>`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
from tqdm import tqdm

from real2sim_ego.config import PipelineConfig, load_config
from real2sim_ego.io_schema import load_stage_npz
from real2sim_ego.utils.video import write_mp4


MANO_BONE_PAIRS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
]
FINGERTIP_SET = {4, 8, 12, 16, 20}


def evaluate_auto_filter(
    s4_arrays: Dict[str, np.ndarray],
    s4_meta: Dict[str, Any],
    cfg: PipelineConfig,
) -> Tuple[bool, List[str]]:
    """Return `(accepted, rejection_reasons)` enforcing data-pipeline hygiene."""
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

    # 1. Check max frame-to-frame object jump
    if obj_pos.shape[0] >= 2:
        jumps = np.linalg.norm(np.diff(obj_pos, axis=0), axis=-1)
        max_jump = float(np.max(jumps))
        if max_jump > fcfg.max_frame_jump_m:
            reasons.append(f"excessive_frame_jump({max_jump:.3f}m>{fcfg.max_frame_jump_m:.3f}m)")

    # 2. Check 'telekinetic floating lift' (object lifted > 2 cm above initial height without nearby hand)
    lifted_frames = np.where((obj_pos[:, 2] - obj_pos[0, 2]) > 0.020)[0]
    if lifted_frames.size > 0:
        lj = s4_arrays["left_joints_world"]
        rj = s4_arrays["right_joints_world"]
        lv = s4_arrays["left_valid"].astype(bool)
        rv = s4_arrays["right_valid"].astype(bool)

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
    """Build a standalone, human-readable MuJoCo MJCF XML string for the reconstructed tabletop clip."""
    geom_kind = asset_meta["geom_kind"]
    vis_h = asset_meta["visual_half_extents"]
    col_h = asset_meta["collision_half_extents"]

    mesh_assets_xml: List[str] = []
    obj_geoms_xml: List[str] = []

    if geom_kind == "box":
        obj_geoms_xml.append(
            f'      <geom name="obj_visual" type="box" size="{vis_h[0]:.4f} {vis_h[1]:.4f} {vis_h[2]:.4f}" '
            f'rgba="0.92 0.52 0.18 1.0" contype="0" conaffinity="0" group="1"/>'
        )
        obj_geoms_xml.append(
            f'      <geom name="obj_collision" type="box" size="{col_h[0]:.4f} {col_h[1]:.4f} {col_h[2]:.4f}" '
            f'density="{density:.1f}" friction="0.9 0.005 0.0001" margin="0.001" rgba="0.92 0.52 0.18 0.25" group="3"/>'
        )
    elif geom_kind == "cylinder":
        obj_geoms_xml.append(
            f'      <geom name="obj_visual" type="cylinder" size="{vis_h[0]:.4f} {vis_h[2]:.4f}" '
            f'rgba="0.22 0.68 0.88 1.0" contype="0" conaffinity="0" group="1"/>'
        )
        obj_geoms_xml.append(
            f'      <geom name="obj_collision" type="cylinder" size="{col_h[0]:.4f} {col_h[2]:.4f}" '
            f'density="{density:.1f}" friction="0.9 0.005 0.0001" margin="0.001" rgba="0.22 0.68 0.88 0.25" group="3"/>'
        )
    else:
        # Copy exported OBJ files into scene/meshes/ so the scene folder is 100% portable
        scene_mesh_dir.mkdir(parents=True, exist_ok=True)
        vis_src = Path(asset_meta["visual_mesh_path"])
        vis_dst = scene_mesh_dir / vis_src.name
        if vis_src.exists() and vis_src.resolve() != vis_dst.resolve():
            shutil.copy2(vis_src, vis_dst)
        mesh_assets_xml.append(f'    <mesh name="obj_vis_mesh" file="meshes/{vis_dst.name}"/>')
        obj_geoms_xml.append(
            '      <geom name="obj_visual" type="mesh" mesh="obj_vis_mesh" '
            'rgba="0.92 0.52 0.18 1.0" contype="0" conaffinity="0" group="1"/>'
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
                f'rgba="0.92 0.52 0.18 0.25" group="3"/>'
            )

    # 21 mocap joint bodies per hand (fingertips & wrist carry physical contact spheres)
    hand_bodies_xml: List[str] = []
    for side, rgba in [("left", "0.25 0.78 0.45 0.95"), ("right", "0.28 0.55 0.95 0.95")]:
        for j in range(21):
            is_tip_or_palm = (j in FINGERTIP_SET) or (j in {0, 5, 9, 13, 17})
            radius = 0.009 if (j in FINGERTIP_SET) else (0.013 if j == 0 else 0.007)
            col_attrs = 'contype="1" conaffinity="1" friction="1.1 0.01 0.0005"' if is_tip_or_palm else 'contype="0" conaffinity="0"'
            hand_bodies_xml.append(
                f'    <body name="{side}_joint_{j:02d}" mocap="true" pos="0 0 1.5">\n'
                f'      <geom type="sphere" size="{radius:.4f}" rgba="{rgba}" {col_attrs}/>\n'
                f'    </body>'
            )

    p0 = f"{init_obj_pos[0]:.4f} {init_obj_pos[1]:.4f} {init_obj_pos[2]:.4f}"
    q0 = f"{init_obj_quat_wxyz[0]:.5f} {init_obj_quat_wxyz[1]:.5f} {init_obj_quat_wxyz[2]:.5f} {init_obj_quat_wxyz[3]:.5f}"
    cx, cy = float(init_obj_pos[0]), float(init_obj_pos[1])
    cam_pos = f"{cx:.4f} {cy - 0.48:.4f} 0.5600"
    light_pos = f"{cx:.4f} {cy - 0.20:.4f} 1.4000"
    mesh_block = "\n".join(mesh_assets_xml)
    obj_geom_block = "\n".join(obj_geoms_xml)
    hands_block = "\n".join(hand_bodies_xml)

    return f"""<mujoco model="{model_name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep:.4f}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <rgba haze="0.15 0.22 0.30 1"/>
  </visual>

  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.16 0.24 0.34" rgb2="0.22 0.31 0.43"/>
    <material name="table_mat" texture="grid_tex" texrepeat="6 6" texuniform="true" reflectance="0.08"/>
{mesh_block}
  </asset>

  <worldbody>
    <light pos="{light_pos}" dir="0 0.15 -1" directional="true" castshadow="true"/>
    <camera name="ego_overview" pos="{cam_pos}" xyaxes="1 0 0 0 0.72 0.69" fovy="52"/>
    <camera name="top_down" pos="{cx:.4f} {cy:.4f} 0.7500" xyaxes="1 0 0 0 1 0" fovy="50"/>

    <!-- z = 0 RANSAC-aligned tabletop plane -->
    <geom name="tabletop" type="plane" size="1.2 1.2 0.02" pos="0 0 0"
          material="table_mat" friction="0.8 0.005 0.0001" contype="1" conaffinity="1"/>

    <!-- Reconstructed active interacted object -->
    <body name="active_object" pos="{p0}" quat="{q0}">
      <freejoint name="object_freejoint"/>
{obj_geom_block}
    </body>

    <!-- 21-joint MANO Left & Right hand mocap bodies -->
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
    """Apply frame `frame_idx` hand mocap positions (and object qpos if `kinematic_object=True`)."""
    import mujoco

    if kinematic_object:
        p = s4_arrays["obj_pos_world"][frame_idx]
        q = s4_arrays["obj_quat_wxyz"][frame_idx]
        data.qpos[:3] = p
        data.qpos[3:7] = q
        data.qvel[:] = 0.0

    for side in ("left", "right"):
        valid = bool(s4_arrays[f"{side}_valid"][frame_idx])
        joints = s4_arrays[f"{side}_joints_world"][frame_idx]
        for j in range(21):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_joint_{j:02d}")
            mocap_id = model.body_mocapid[body_id]
            if mocap_id >= 0:
                data.mocap_pos[mocap_id] = joints[j] if valid else np.array([0.0, 0.0, 2.5])

    mujoco.mj_forward(model, data)


def render_headless_preview_mp4(
    xml_path: Path,
    s4_arrays: Dict[str, np.ndarray],
    fps: float,
    out_mp4_path: Path,
    width: int = 640,
    height: int = 480,
) -> bool:
    """Render an offscreen preview MP4 using MuJoCo (`MUJOCO_GL=egl` on Kaggle Linux, default GL on Windows)."""
    if os.name != "nt" and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"
    try:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=height, width=width)

        T = s4_arrays["obj_pos_world"].shape[0]
        frames = []
        for t in range(T):
            set_mujoco_frame_state(model, data, s4_arrays, frame_idx=t, kinematic_object=True)
            renderer.update_scene(data, camera="ego_overview")
            frames.append(renderer.render().copy())
        renderer.close()
        write_mp4(out_mp4_path, frames, fps=fps)
        return True
    except Exception as exc:
        print(f"[Stage 5] Offscreen preview render skipped ({exc}). XML + trajectory are still saved.")
        return False


def launch_interactive_viewer(scene_dir: Path, dynamic_physics: bool = False) -> None:
    """Open MuJoCo's interactive desktop 3D viewer on Windows/macOS/Linux desktop."""
    import mujoco
    import mujoco.viewer

    xml_path = scene_dir / "scene.xml"
    traj_path = scene_dir / "trajectory.npz"
    arrays, meta = load_stage_npz(traj_path)
    fps = float(meta.get("fps", 15.0))
    T = arrays["obj_pos_world"].shape[0]

    model = mujoco.MjModel.from_xml_path(str(xml_path))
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


def export_batch_stage5(stage4_dir: Path, out_dir: Path, cfg: PipelineConfig) -> Dict[str, Any]:
    s4_files = sorted(stage4_dir.glob("*.npz"))
    out_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {"accepted": [], "rejected": {}}
    for s4_npz in tqdm(s4_files, desc="Stage5 MuJoCo Export + Auto-Filter"):
        arrays, meta = load_stage_npz(s4_npz)
        vid_name = str(meta.get("video_name", s4_npz.stem))

        accepted, reasons = evaluate_auto_filter(arrays, meta, cfg)
        if not accepted:
            report["rejected"][vid_name] = reasons
            tqdm.write(f"[Stage 5] REJECTED {vid_name}: {', '.join(reasons)}")
            continue

        scene_dir = out_dir / vid_name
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

        shutil.copy2(s4_npz, scene_dir / "trajectory.npz")

        if cfg.stage5_mujoco.render_preview_mp4:
            render_headless_preview_mp4(
                xml_path=xml_path,
                s4_arrays=arrays,
                fps=float(meta.get("fps", 15.0)),
                out_mp4_path=scene_dir / "preview.mp4",
                width=cfg.stage5_mujoco.preview_width,
                height=cfg.stage5_mujoco.preview_height,
            )

        report["accepted"].append(vid_name)
        tqdm.write(f"[Stage 5] ACCEPTED {vid_name} -> {xml_path}")

    report_path = out_dir / "batch_filter_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5: MuJoCo MJCF Export, Auto-Filter & Interactive Viewer")
    parser.add_argument("--stage4_dir", type=str, default=None, help="Folder of stage4 .npz outputs")
    parser.add_argument("--out_dir", type=str, default=None, help="Output folder for MuJoCo scenes")
    parser.add_argument("--view_scene", type=str, default=None, help="Path to an exported scene folder to view interactively")
    parser.add_argument("--dynamic_physics", action="store_true", help="Enable full dynamic MuJoCo stepping in viewer")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.view_scene:
        launch_interactive_viewer(Path(args.view_scene), dynamic_physics=args.dynamic_physics)
        return

    if not args.stage4_dir or not args.out_dir:
        parser.error("Provide either `--view_scene <scene_dir>` OR both `--stage4_dir` and `--out_dir`.")

    report = export_batch_stage5(Path(args.stage4_dir), Path(args.out_dir), cfg)
    print(
        f"[Stage 5 Summary] Accepted: {len(report['accepted'])} | Rejected: {len(report['rejected'])}"
    )


if __name__ == "__main__":
    main()
