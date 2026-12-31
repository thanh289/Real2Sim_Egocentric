"""Stage 1 (Notebook 1): EgoHOS active-object & hand contact discovery.

Runs in an isolated legacy environment (mmcv-full==1.6.0 / MMSegmentation v0.x) to locate:
1. Which frames contain active hand-object physical contact.
2. The single connected component of the active object actually touching the hand (preventing mask
   bleed across grids of identical neighboring parts on the table).
3. Clean initial masks & bounding boxes for SAM 2 bidirectional propagation in Stage 2.
"""

from __future__ import annotations

import argparse
import csv
from real2sim_ego.hand_identity import collect_seed, rank_seeds, seed_inputs
import atexit
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple
import cv2
import numpy as np
from tqdm import tqdm
from real2sim_ego.batch import run_batch

from real2sim_ego.config import load_config
from real2sim_ego.io_schema import save_stage_npz
from real2sim_ego.utils.video import list_videos, read_video_frames


def mask_to_xyxy(mask: np.ndarray) -> np.ndarray:
    """Return `[x1, y1, x2, y2]` float32 bounding box for a binary mask, or zeros if empty."""
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return np.zeros(4, dtype=np.float32)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)


def isolate_touched_component(
    obj_mask: np.ndarray,
    hand_union_mask: np.ndarray,
    motion_mag: Optional[np.ndarray] = None,
    min_area_px: int = 120,
) -> Tuple[np.ndarray, float]:
    """Keep only the active-object connected component touching the hand mask, strongly
    prioritizing components that actually MOVE (preventing selection of a large stationary
    object briefly brushed at t=0, such as the purple cabbage next to the picked green pepper).
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (obj_mask > 0).astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(obj_mask, dtype=np.uint8), 0.0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    hand_dilated = cv2.dilate((hand_union_mask > 0).astype(np.uint8), kernel, iterations=1)

    best_score = -1.0
    best_cc = 0
    for cc_id in range(1, num_labels):
        area = int(stats[cc_id, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        comp = labels == cc_id
        comp_u8 = comp.astype(np.uint8)
        contact_overlap = int(np.count_nonzero(comp_u8 & hand_dilated))
        if contact_overlap == 0:
            continue

        # Measure actual pixel motion inside this object candidate (excluding hand pixels)
        motion_bonus = 1.0
        if motion_mag is not None:
            obj_only = comp & (hand_union_mask == 0)
            if np.count_nonzero(obj_only) >= 20:
                p75_flow = float(np.percentile(motion_mag[obj_only], 75))
                # Moving object (~2-20 px displacement across stride) gets up to 8x priority over static clutter!
                motion_bonus = 1.0 + min(p75_flow, 15.0) * 0.6

        # Cap area contribution at 4000 px so huge static objects don't outscore smaller manipulated objects
        base_score = float(contact_overlap) * 8.0 + min(float(area), 4000.0) * 0.05
        score = base_score * motion_bonus
        if score > best_score:
            best_score = score
            best_cc = cc_id

    if best_cc == 0:
        return np.zeros_like(obj_mask, dtype=np.uint8), 0.0
    return (labels == best_cc).astype(np.uint8), best_score


class EgoHOSAdapter:
    """Thin wrapper around `owenzlz/EgoHOS` 3-stage cascaded MMSegmentation models:
    1) `seg_twohands_ccda`       -> `<tmp>/pred_twohands/frame.png`
    2) `twohands_to_cb_ccda`     -> `<tmp>/pred_cb/frame.png` (contact boundary)
    3) `twohands_cb_to_obj1_ccda` -> reads `images/`, `pred_twohands/`, `pred_cb/` by file path!
    """

    def __init__(self, egohos_root: str | Path, device: str = "cuda:0") -> None:
        from mmseg.apis import inference_segmentor, init_segmentor  # type: ignore

        self._infer_fn = inference_segmentor
        root = Path(egohos_root) / "mmsegmentation"
        work_dirs = root / "work_dirs"

        hands, cb, obj = self.checkpoints(work_dirs)
        self.hand_model = init_segmentor(*map(str, hands), device=device)
        self.cb_model = init_segmentor(*map(str, cb), device=device) if cb else None
        self.obj1_model = init_segmentor(*map(str, obj), device=device)

        # EgoHOS custom encoder_decoder.py resolves `pred_twohands` & `pred_cb` relative to img_file path
        self._tmp_root = Path(tempfile.mkdtemp(prefix="egohos_cascade_"))
        self._img_dir = self._tmp_root / "images"
        self._hands_dir = self._tmp_root / "pred_twohands"
        self._cb_dir = self._tmp_root / "pred_cb"
        self._img_dir.mkdir(parents=True, exist_ok=True)
        self._hands_dir.mkdir(parents=True, exist_ok=True)
        self._cb_dir.mkdir(parents=True, exist_ok=True)
        atexit.register(lambda p=self._tmp_root: shutil.rmtree(p, ignore_errors=True))

    @classmethod
    def checkpoints(cls, work_dirs):
        def pair(folder):
            return cls._find_file(folder, "*.py"), cls._find_file(folder, "*.pth")

        hands = cls._find_subdir(work_dirs, ["seg_twohands_ccda", "seg_twohands"])
        obj = cls._find_subdir(work_dirs, [
            "twohands_cb_to_obj1_ccda", "twohands_to_obj1_ccda", "seg_obj1_ccda", "obj1"])
        cb = cls._find_subdir(work_dirs, ["twohands_to_cb_ccda", "to_cb"]) if "cb" in obj.name else None
        return pair(hands), pair(cb) if cb else None, pair(obj)

    @staticmethod
    def _find_subdir_optional(parent: Path, candidates: list[str]) -> Optional[Path]:
        for name in candidates:
            p = parent / name
            if p.exists():
                return p
        matches = [p for p in parent.glob("*") if p.is_dir() and any(c in p.name for c in candidates)]
        return matches[0] if matches else None

    @classmethod
    def _find_subdir(cls, parent: Path, candidates: list[str]) -> Path:
        found = cls._find_subdir_optional(parent, candidates)
        if found is None:
            raise FileNotFoundError(f"Could not find EgoHOS checkpoint folder in {parent} matching {candidates}")
        return found

    @staticmethod
    def _find_file(folder: Path, pattern: str) -> Path:
        files = sorted(folder.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No file matching {pattern} inside {folder}")
        return files[0]

    def predict_frame(self, frame_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(left_hand_mask, right_hand_mask, active_obj1_mask)` as uint8 `{0, 1}` arrays."""
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        # Use `.png` filename everywhere so both basename and stem+".png" resolve identically
        img_path = self._img_dir / "frame.png"
        hands_path = self._hands_dir / "frame.png"
        cb_path = self._cb_dir / "frame.png"
        cv2.imwrite(str(img_path), frame_bgr)

        # Stage A: Two-hand segmentation
        hand_pred = np.asarray(self._infer_fn(self.hand_model, str(img_path))[0], dtype=np.uint8)
        cv2.imwrite(str(hands_path), hand_pred)
        left_mask = (hand_pred == 1).astype(np.uint8)
        right_mask = (hand_pred == 2).astype(np.uint8)

        # Stage B: Contact boundary segmentation (if obj1 model requires pred_cb)
        if self.cb_model is not None:
            cb_pred = np.asarray(self._infer_fn(self.cb_model, str(img_path))[0], dtype=np.uint8)
            cv2.imwrite(str(cb_path), cb_pred)

        # Stage C: First-order active object segmentation reading images/ + pred_twohands/ (+ pred_cb/)
        obj_pred = np.asarray(self._infer_fn(self.obj1_model, str(img_path))[0], dtype=np.uint8)
        obj1_mask = (obj_pred > 0).astype(np.uint8)
        return left_mask, right_mask, obj1_mask


def process_video_stage1(
    video_path: Path,
    out_npz_path: Path,
    adapter: EgoHOSAdapter,
    target_fps: float,
    max_long_side: int,
    sample_stride: int,
    min_obj_area_px: int,
    manifest=None,
) -> Dict[str, object]:
    frames_rgb, eff_fps, orig_indices = read_video_frames(
        video_path, target_fps=target_fps, max_long_side=max_long_side
    )
    T, H, W, _ = frames_rgb.shape

    contact_flags = np.zeros(T, dtype=np.uint8)
    best_contact_score = -1.0
    best_contact_t = -1
    best_obj_mask = np.zeros((H, W), dtype=np.uint8)

    target = np.ones(T, bool)
    if manifest and "target_first_frame" in manifest:
        indices = np.asarray(orig_indices)
        target = (indices >= int(manifest["target_first_frame"])) & (indices < int(manifest["target_stop_frame"]))
    samples, contacts = [], []
    stride = max(1, sample_stride)
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames_rgb]

    for t in range(0, T, stride):
        l_mask, r_mask, o_mask = adapter.predict_frame(frames_rgb[t])

        samples.append(collect_seed(t, l_mask, r_mask))

        # Compute local dense optical-flow magnitude across [t-stride, t+stride] to detect which object is moving!
        t_prev = max(0, t - stride)
        t_next = min(T - 1, t + stride)
        motion_mag = None
        if t_next > t_prev:
            flow = cv2.calcOpticalFlowFarneback(
                grays[t_prev], grays[t_next], None, 0.5, 2, 15, 2, 5, 1.1, 0
            )
            motion_mag = np.linalg.norm(flow, axis=-1)

        touched_obj, score = isolate_touched_component(
            o_mask, (l_mask | r_mask), motion_mag=motion_mag, min_area_px=min_obj_area_px
        )
        # Slightly downweight t==0/1 border frames where a previous action may just be releasing an object
        if t < stride:
            score *= 0.45
        if score > 0:
            contacts.append((t, np.packbits(touched_obj, axis=-1), score))
            contact_flags[t] = 1
            # Fill neighboring unsampled stride frames with tentative contact flag
            lo = max(0, t - sample_stride // 2)
            hi = min(T, t + sample_stride // 2 + 1)
            contact_flags[lo:hi] = 1
            if score > best_contact_score:
                best_contact_score = score
                best_contact_t = t
                best_obj_mask = touched_obj

    meta = {
        "video_name": video_path.stem,
        "video_filename": video_path.name,
        "fps": eff_fps,
        "num_frames": int(T),
        "height": int(H),
        "width": int(W),
        "contact_frame_idx": int(best_contact_t),
        "hand_seed_version": "6.2.1",
        "has_valid_contact": bool(best_contact_t >= 0),
    }

    arrays = {
        "orig_frame_indices": np.asarray(orig_indices, dtype=np.int32),
        "contact_flags": contact_flags,
        "contact_obj_mask": best_obj_mask,
        "contact_obj_box_xyxy": mask_to_xyxy(best_obj_mask),
        "contact_sample_frames": np.asarray([c[0] for c in contacts], np.int32),
        "contact_samples_packed": np.asarray([c[1] for c in contacts], np.uint8).reshape(-1,H,(W+7)//8),
        "contact_sample_scores": np.asarray([c[2] for c in contacts], np.float32),
        **rank_seeds(samples, target),
    }
    arrays, meta = seed_inputs(arrays, meta, arrays["hand_seed_pairs"][0])
    meta["hand_seed_pairs"] = arrays["hand_seed_pairs"].tolist()
    save_stage_npz(out_npz_path, arrays=arrays, meta=meta)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: EgoHOS active object & hand contact discovery")
    parser.add_argument("--video_dir", type=str, required=True, help="Directory of input RGB videos")
    parser.add_argument("--out_dir", type=str, required=True, help="Output folder for stage1 .npz files")
    parser.add_argument("--egohos_dir", type=str, default="third_party/EgoHOS", help="Path to cloned EgoHOS repo")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_shards", type=int, default=1, help="Total GPU shards (set 2 on Kaggle 2x T4)")
    parser.add_argument("--shard_id", type=int, default=0, help="Current shard index [0..num_shards-1]")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    videos = list_videos(args.video_dir, num_shards=args.num_shards, shard_id=args.shard_id)
    adapter: Optional[EgoHOSAdapter] = None
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    records = {}
    manifest = Path(args.video_dir).parent/"targets.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            records = {Path(r["file"]).name: r for r in csv.DictReader(stream)}

    def process(vid, row):
        nonlocal adapter
        out_npz = out_root / f"{vid.stem}.npz"

        if adapter is None:
            adapter = EgoHOSAdapter(args.egohos_dir, device=args.device)
        meta = process_video_stage1(
            video_path=vid,
            out_npz_path=out_npz,
            adapter=adapter,
            target_fps=cfg.video.target_fps,
            max_long_side=cfg.video.max_long_side,
            sample_stride=cfg.stage1_egohos.sample_stride,
            min_obj_area_px=cfg.stage1_egohos.min_obj_area_px,
            manifest=records.get(vid.name),
        )
        row["hand_seed_pairs"] = meta["hand_seed_pairs"]
        status = "OK" if meta["has_valid_contact"] else "NO_CONTACT"
        tqdm.write(f"[Stage 1] {vid.name}: {status} (contact_frame={meta['contact_frame_idx']})")

    def can_resume(vid, path):
        with np.load(path, allow_pickle=False) as data:
            return "hand_seed_pairs" in data.files

    run_batch(videos, process, 1, args, out_root, can_resume=can_resume)


if __name__ == "__main__":
    main()
