"""Configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict


@dataclass
class VideoConfig:
    target_fps: float = 15.0
    max_long_side: int = 960


@dataclass
class Stage1Config:
    sample_stride: int = 3
    min_obj_area_px: int = 120
    min_contact_frames: int = 2


@dataclass
class Stage2Config:
    sam2_model_id: str = "facebook/sam2.1-hiera-large"
    moge_model_id: str = "Ruicheng/moge-2-vitl-normal"
    ransac_dist_thresh_m: float = 0.015
    ransac_iters: int = 600
    normal_cos_thresh: float = 0.85
    central_crop_ratio: float = 0.85


@dataclass
class Stage3Config:
    backend: str = "hawor"
    hawor_repo_dir: str = "third_party/HaWoR"
    mano_dir: str = "/kaggle/input/mano-models"
    smooth_window: int = 7


@dataclass
class Stage4Config:
    min_collision_thickness_m: float = 0.008
    box_fill_ratio_thresh: float = 0.82
    cylinder_circularity_thresh: float = 0.86
    coacd_threshold: float = 0.06
    default_density_kg_m3: float = 650.0
    tracker_backend: str = "flow_moge"
    spatracker_model_id: str = "Yuxihenry/SpatialTrackerV2-Offline"
    max_track_points: int = 256
    kabsch_ransac_thresh_m: float = 0.020
    kabsch_ransac_iters: int = 250
    opt_steps: int = 150
    refine_steps: int = 100
    opt_lr: float = 0.005
    w_table: float = 50.0
    w_penetration: float = 25.0
    w_contact: float = 10.0
    w_smooth: float = 8.0
    w_prior: float = 2.0
    lift_height_thresh_m: float = 0.015


@dataclass
class Stage5Config:
    timestep_s: float = 0.002
    render_preview_mp4: bool = True
    hand_visual: str = "skin"
    preview_width: int = 640
    preview_height: int = 480
    max_frame_jump_m: float = 0.15
    max_floating_hand_dist_m: float = 0.05
    min_valid_pose_ratio: float = 0.70
    contact_tolerance_mm: float = 5.
    max_grasp_gap_mm: float = 30.
    max_tip_penetration_mm: float = 20.
    max_skeleton_depth_mm: float = 10.
    max_deep_fraction: float = .05
    max_anchor_jump_m: float = .065
    max_wrist_correction_m: float = .075


@dataclass
class PipelineConfig:
    video: VideoConfig = field(default_factory=VideoConfig)
    stage1_egohos: Stage1Config = field(default_factory=Stage1Config)
    stage2_geometry: Stage2Config = field(default_factory=Stage2Config)
    stage3_hand: Stage3Config = field(default_factory=Stage3Config)
    stage4_asset_track_opt: Stage4Config = field(default_factory=Stage4Config)
    stage5_mujoco: Stage5Config = field(default_factory=Stage5Config)


def _merge_dataclass(dc_instance: Any, raw: Dict[str, Any]) -> None:
    for k, v in (raw or {}).items():
        if hasattr(dc_instance, k):
            setattr(dc_instance, k, v)


def load_config(path: str | Path | None = None) -> PipelineConfig:
    cfg = PipelineConfig()
    if path is None:
        default_path = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
        path = default_path if default_path.exists() else None
    if path is not None and Path(path).exists():
        try:
            import yaml  # type: ignore
        except ImportError:
            return cfg
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        _merge_dataclass(cfg.video, data.get("video", {}))
        _merge_dataclass(cfg.stage1_egohos, data.get("stage1_egohos", {}))
        _merge_dataclass(cfg.stage2_geometry, data.get("stage2_geometry", {}))
        _merge_dataclass(cfg.stage3_hand, data.get("stage3_hand", {}))
        _merge_dataclass(cfg.stage4_asset_track_opt, data.get("stage4_asset_track_opt", {}))
        _merge_dataclass(cfg.stage5_mujoco, data.get("stage5_mujoco", {}))
    return cfg
