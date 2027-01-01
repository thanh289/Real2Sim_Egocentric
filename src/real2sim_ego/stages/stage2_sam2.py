"""NB2. Track hands and object candidates in 2D, retaining the NB2b audit schema."""
from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import tempfile
from typing import Dict, Tuple

import numpy as np
from tqdm import tqdm

from real2sim_ego import hand_identity, multi_object as multi
from real2sim_ego.batch import complete, run_batch
from real2sim_ego.config import load_config
from real2sim_ego.io_schema import load_stage_npz, save_stage_npz
from real2sim_ego.utils.video import dump_frames_to_jpeg_dir, list_videos, read_video_frames


def _free_torch_vram() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_sam2_hands_bidirectional(
    tmp_jpeg_dir: Path,
    num_frames: int,
    height: int,
    width: int,
    s1_arrays: Dict[str, np.ndarray],
    s1_meta: Dict[str, object],
    model_id: str,
    device: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Track left hand (`id=2`) and right hand (`id=3`) across all frames `0..T-1`."""
    import torch
    from sam2.sam2_video_predictor import SAM2VideoPredictor  # type: ignore

    left_masks = np.zeros((num_frames, height, width), dtype=bool)
    right_masks = np.zeros((num_frames, height, width), dtype=bool)

    l_idx = int(s1_meta.get("left_init_frame_idx", -1))
    r_idx = int(s1_meta.get("right_init_frame_idx", -1))
    has_l = l_idx >= 0 and np.count_nonzero(s1_arrays.get("left_hand_mask_init", 0)) > 0
    has_r = r_idx >= 0 and np.count_nonzero(s1_arrays.get("right_hand_mask_init", 0)) > 0
    if not has_l and not has_r:
        return left_masks, right_masks

    valid_hand_frames = ([l_idx] if has_l else []) + ([r_idx] if has_r else [])
    min_f = min(valid_hand_frames)
    max_f = max(valid_hand_frames)

    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(dev)
    predictor = SAM2VideoPredictor.from_pretrained(model_id, device=dev).to(dev).eval()

    def _register_hands(state: object) -> None:
        for f_i, oid, m_key, b_key, flag in [
            (l_idx, 2, "left_hand_mask_init", "left_hand_box_xyxy", has_l),
            (r_idx, 3, "right_hand_mask_init", "right_hand_box_xyxy", has_r),
        ]:
            if not flag:
                continue
            if hasattr(predictor, "add_new_mask"):
                mask_t = torch.from_numpy(s1_arrays[m_key] > 0).to(device=dev)
                predictor.add_new_mask(state, frame_idx=f_i, obj_id=oid, mask=mask_t)
            else:
                box_t = torch.from_numpy(s1_arrays[b_key].astype(np.float32)).to(device=dev)
                predictor.add_new_points_or_box(state, frame_idx=f_i, obj_id=oid, box=box_t)

    amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
            state_fwd = predictor.init_state(video_path=str(tmp_jpeg_dir))
            _register_hands(state_fwd)
            for f_idx, obj_ids, mask_logits in predictor.propagate_in_video(
                state_fwd, start_frame_idx=min_f, reverse=False
            ):
                for i, oid in enumerate(obj_ids):
                    m = (mask_logits[i, 0] > 0.0).detach().cpu().numpy()
                    if oid == 2:
                        left_masks[f_idx] = m
                    elif oid == 3:
                        right_masks[f_idx] = m

            if max_f > 0:
                del state_fwd
                state_bwd = predictor.init_state(video_path=str(tmp_jpeg_dir))
                _register_hands(state_bwd)
                for f_idx, obj_ids, mask_logits in predictor.propagate_in_video(
                    state_bwd, start_frame_idx=max_f, reverse=True
                ):
                    for i, oid in enumerate(obj_ids):
                        m = (mask_logits[i, 0] > 0.0).detach().cpu().numpy()
                        if oid == 2 and not np.any(left_masks[f_idx]):
                            left_masks[f_idx] = m
                        elif oid == 3 and not np.any(right_masks[f_idx]):
                            right_masks[f_idx] = m
    finally:
        del predictor
        _free_torch_vram()

    return left_masks, right_masks


def read_clip(vid, row, args, cfg):
    s1_path = Path(args.stage1_dir) / f"{vid.stem}.npz"
    if not s1_path.is_file():
        row.update(status="MISSING_INPUT", reason=str(s1_path))
        return
    s1_arrays, s1_meta = load_stage_npz(s1_path)
    has_any_hand = (
        int(s1_meta.get("left_init_frame_idx", -1)) >= 0
        or int(s1_meta.get("right_init_frame_idx", -1)) >= 0
    )
    if not has_any_hand and not s1_meta.get("has_valid_contact", False):
        tqdm.write(f"[Stage 2] Skipping {vid.name} (no hands detected in Stage 1).")
        row.update(status="NO_VALID_HAND", reason="No Stage 1 detection")
        return

    frames_rgb, eff_fps, indices = read_video_frames(
        vid, target_fps=cfg.video.target_fps, max_long_side=cfg.video.max_long_side
    )
    return s1_arrays, s1_meta, frames_rgb, eff_fps, indices


def track_instances(vid, row, clip, scenes, manifest, tmp_dir, audit, model_id, device):
    """Validate the NB0b timeline, track from SAM seeds and write the complete audit."""
    s1_arrays, s1_meta, frames_rgb, eff_fps, indices = clip
    T, H, W, _ = frames_rgb.shape
    if (s1_meta["video_name"] != vid.stem or not np.array_equal(indices, s1_arrays["orig_frame_indices"])
            or (H,W) != (s1_meta["height"], s1_meta["width"])):
        raise ValueError("NB1 video dimensions or frame indices mismatch")
    if vid.name not in manifest:
        raise ValueError("Video missing from targets.csv")
    try:
        data = scenes.load(vid, manifest[vid.name])
    except FileNotFoundError as exc:
        row.update(status="MISSING_INPUT", reason=str(exc))
        return
    plans, target = multi.proposals(data, indices, (H,W))

    def propagate(arrays, meta):
        return run_sam2_hands_bidirectional(tmp_dir, T, H, W, arrays, meta, model_id, device)

    hands, hand_report = hand_identity.recover(s1_arrays, s1_meta, target, propagate)
    left_masks, right_masks = hands
    row.update(hand_attempts=len(hand_report["attempts"]), suppressed=hand_report["suppressed"])
    multi.add_contact_prompts(plans, s1_arrays, hands, indices, target, frames_rgb)
    if any(p["prompts"] for p in plans):
        from sam2.sam2_video_predictor import SAM2VideoPredictor
        predictor = SAM2VideoPredictor.from_pretrained(
            model_id, device=device).to(device).eval()
        try:
            tracks = multi.sam_tracks(predictor, tmp_dir, device, (T,H,W), plans)
            try:
                extra, report = multi.evaluate(plans, tracks, hands, target, indices)
            finally:
                tracks.close()
        finally:
            del predictor
            _free_torch_vram()
    else:
        extra, report = multi.evaluate(plans, (), hands, target, indices)
    report.update(hand_tracking=hand_report, video=vid.name, semantic_result_id=data["result_id"], action=data["scene"]["action"],
                  support_hint=data["scene"].get("support","uncertain"),
                  height=H, width=W, fps=eff_fps)
    row.update(semantic_primary=report["semantic_primary"], primary=report["primary"], supported=report["supported"],
               tracked=len(report["instance_ids"]))
    seeds = {k: v for k, v in s1_arrays.items() if k.startswith(("hand_seed_", "hand_sample"))}
    save_stage_npz(audit/(vid.stem+".npz"), dict(extra, **seeds,
                   left_masks_packed=np.packbits(left_masks, axis=-1),
                   right_masks_packed=np.packbits(right_masks, axis=-1)), report)
    multi.audit_image(audit/(vid.stem+".jpg"), frames_rgb, hands, extra, report)
    report["preview"] = multi.audit_video(audit/(vid.stem+".mp4"), frames_rgb, hands,
                                           extra, report, eff_fps)
    (audit/(vid.stem+".json")).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    return hands, extra, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--stage1_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--semantics", type=Path, required=True, help="NB0b ZIP or directory containing semantic_report.json")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    videos = list_videos(args.video_dir, num_shards=args.num_shards, shard_id=args.shard_id)
    scenes = multi.Scenes(args.semantics)
    with (Path(args.video_dir).parent/"targets.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = {Path(r["file"]).name: r for r in csv.DictReader(stream)}

    root = Path(args.out_dir)
    audit = root/"audit"
    audit.mkdir(parents=True, exist_ok=True)
    marker = root/f"inputs_shard{args.shard_id}.json"
    inputs = dict(mode="sam2", stage1=str(Path(args.stage1_dir).resolve()),
                  videos=[str(v.resolve()) for v in videos], config=str(cfg.video),
                  model=cfg.stage2_geometry.sam2_model_id,
                  results=[scenes.index.get(v.name, {}).get("result_id") for v in videos])
    if any(root.glob("*.npz")) or (marker.exists() and json.loads(marker.read_text(encoding="utf8")) != inputs):
        raise ValueError("Existing Stage 2 outputs or inputs differ. Choose a fresh OUT_DIR.")
    marker.write_text(json.dumps(inputs), encoding="utf8")

    def process(vid, row):
        previous = audit/(vid.stem+".npz")
        if (not args.overwrite and complete(previous, "audit")
                and all((audit/(vid.stem+ext)).is_file() for ext in (".jpg", ".json"))):
            with np.load(previous, allow_pickle=False) as saved:
                info = json.loads(str(saved["__meta_json__"].item()))
            if (info.get("video") == vid.name and info.get("semantic_result_id")
                    and info["semantic_result_id"] == scenes.index.get(vid.name, {}).get("result_id")):
                row.update(status="RESUMED", supported=info["supported"], primary=info["primary"])
                return
        clip = read_clip(vid, row, args, cfg)
        if clip is None:
            return
        with tempfile.TemporaryDirectory(prefix="sam2_frames_") as tmp:
            dump_frames_to_jpeg_dir(clip[2], Path(tmp))
            result = track_instances(vid, row, clip, scenes, manifest, Path(tmp), audit,
                                     cfg.stage2_geometry.sam2_model_id, args.device)
        if result is not None and not row["supported"]:
            row["status"] = "NO_SUPPORTED_TRACK"

    run_batch(videos, process, 2, args, root)


if __name__ == "__main__":
    main()
