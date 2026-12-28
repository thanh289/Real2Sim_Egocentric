"""Video loading, frame downsampling, and multi-GPU batch sharding utilities (for Kaggle 2x T4)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple
import cv2
import numpy as np


VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def list_videos(in_dir: str | Path, num_shards: int = 1, shard_id: int = 0) -> List[Path]:
    """List video files deterministically and optionally shard across GPUs (e.g. cuda:0, cuda:1)."""
    in_dir = Path(in_dir)
    if in_dir.is_file() and in_dir.suffix.lower() in VIDEO_EXTENSIONS:
        videos = [in_dir]
    else:
        videos = sorted(
            p for p in in_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
    if num_shards > 1:
        videos = [v for idx, v in enumerate(videos) if idx % num_shards == shard_id]
    return videos


def read_video_frames(
    video_path: str | Path,
    target_fps: float = 15.0,
    max_long_side: int = 960,
) -> Tuple[np.ndarray, float, List[int]]:
    """Decode an RGB video into `(T, H, W, 3)` uint8 frames with FPS subsampling and resizing."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or np.isnan(src_fps) or src_fps <= 1e-3:
        src_fps = 30.0

    stride = max(1, int(round(src_fps / target_fps))) if target_fps > 0 else 1
    eff_fps = float(src_fps / stride)

    frames: List[np.ndarray] = []
    orig_indices: List[int] = []
    idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            h, w = frame_bgr.shape[:2]
            long_side = max(h, w)
            if max_long_side > 0 and long_side > max_long_side:
                scale = max_long_side / float(long_side)
                new_w = max(2, int(round(w * scale)) // 2 * 2)
                new_h = max(2, int(round(h * scale)) // 2 * 2)
                frame_bgr = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            orig_indices.append(idx)
        idx += 1
    cap.release()

    if not frames:
        raise RuntimeError(f"No readable frames in video: {video_path}")
    return np.stack(frames, axis=0), eff_fps, orig_indices


def dump_frames_to_jpeg_dir(frames_rgb: np.ndarray, tmp_dir: str | Path) -> Path:
    """Write `(T, H, W, 3)` RGB frames as numbered JPEGs (`00000.jpg`) required by SAM 2."""
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for t, rgb in enumerate(frames_rgb):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(tmp_dir / f"{t:05d}.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return tmp_dir


def write_mp4(out_path: str | Path, frames_rgb: Sequence[np.ndarray], fps: float = 15.0) -> Path:
    """Save RGB uint8 frames to an HTML5-playable H.264 `.mp4` (falling back to OpenCV `mp4v`)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_rgb:
        raise ValueError("Cannot write empty frames_rgb to MP4.")
    try:
        import imageio.v2 as imageio  # type: ignore

        with imageio.get_writer(
            str(out_path),
            fps=float(fps),
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
            ffmpeg_log_level="error",
        ) as writer:
            for rgb in frames_rgb:
                writer.append_data(np.asarray(rgb, dtype=np.uint8))
        return out_path
    except Exception:
        h, w = frames_rgb[0].shape[:2]
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (w, h),
        )
        for rgb in frames_rgb:
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        writer.release()
        return out_path
