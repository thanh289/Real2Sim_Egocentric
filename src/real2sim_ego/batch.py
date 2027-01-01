"""Per-video isolation and resumable, shard-local reports for Kaggle batches."""
from __future__ import annotations

import gc
import json
import sys
import traceback
import zipfile
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm


class NoValidHand(Exception):
    """Detection completed without a usable hand track."""


def complete(path, stage):
    required = {
        1: {"contact_flags", "orig_frame_indices", "left_hand_mask_init", "right_hand_mask_init"},
        "audit": {"instance_masks_packed", "instance_hand_near", "orig_frame_indices",
                  "target_mask", "left_masks_packed", "right_masks_packed"},
        2: {"depth_maps", "obj_masks_packed", "T_world_from_cam", "intrinsics_px"},
        3: {s+"_"+k for s in ("left","right") for k in ("valid","joints_world","verts_world")},
        4: {"obj_pos_world", "obj_quat_wxyz", "left_joints_world", "right_joints_world"},
    }
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["__meta_json__"].item()))
            if not required[stage].issubset(data.files) or meta.get("video_name", path.stem) != path.stem:
                return False
            if stage == 3:
                n = len(data["left_valid"])
                if not n or meta.get("num_frames", n) != n:
                    return False
                any_hand = False
                for side in ("left","right"):
                    valid = data[side+"_valid"].astype(bool)
                    if valid.shape != (n,):
                        return False
                    any_hand |= bool(valid.any())
                    for key, count in (("joints_world",21), ("verts_world",778)):
                        values = data[side+"_"+key]
                        if values.shape != (n,count,3) or not np.isfinite(values[valid]).all():
                            return False
                return any_hand
            if stage == 4:
                asset = meta.get("asset", {})
                meshes = list(asset.get("collision_mesh_paths") or []) + [asset.get("visual_mesh_path")]
                if any(f and not Path(f).is_file() for f in meshes):
                    return False
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, TypeError, zlib.error, AttributeError):
        return False


def write_report(path, rows):
    report = dict(total=len(rows), counts=dict(Counter(r["status"] for r in rows)), clips=rows)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)
    return report


def run_batch(videos, worker, stage, args, root, can_resume=None):
    shard = args.shard_id if args else 0
    suffix = f"_shard{shard}" if args and args.num_shards > 1 else ""
    path = root / f"stage{stage}_report{suffix}.json"
    rows = []
    write_report(path, rows)
    for vid in tqdm(videos, desc=f"Stage {stage} (shard {shard})"):
        row = dict(video=vid.name, status="OK")
        try:
            output = root/(vid.stem+".npz")
            if (args and not args.overwrite and complete(output, stage)
                    and (can_resume is None or can_resume(vid, output))):
                row["status"] = "RESUMED"
            else:
                worker(vid, row)
        except NoValidHand as exc:
            row.update(status="NO_VALID_HAND", reason=str(exc))
        except Exception as exc:
            if isinstance(exc, OSError) and exc.errno in (28, 30, 13):
                raise
            oom = "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"
            row.update(status="OOM" if oom else "ERROR", reason=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc(limit=8))
        rows.append(row)
        write_report(path, rows)
        if row["status"] not in ("OK", "RESUMED"):
            tqdm.write(f"[Stage {stage}] {vid.name}: {row['status']} {row.get('reason','')}")
        if row["status"] in ("ERROR", "OOM"):
            # Release the worker frame and exception traceback before clearing CUDA.
            gc.collect()
            torch = sys.modules.get("torch")
            if torch and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
    print(f"[Stage {stage}] {path}: {dict(Counter(r['status'] for r in rows))}")
    if rows and all(r["status"] in ("ERROR","OOM","MISSING_INPUT") for r in rows):
        raise RuntimeError(f"No clip succeeded. Inspect {path}: {rows[0].get('reason')}")


def merge(root, stage, shards):
    rows = []
    for i in range(shards):
        report = root/f"stage{stage}_report_shard{i}.json"
        rows.extend(json.loads(report.read_text(encoding="utf8"))["clips"])
    rows.sort(key=lambda r: r["video"])
    target = root/f"stage{stage}_report.json"
    summary = write_report(target, rows)
    print(target, summary["counts"])
    if not rows:
        raise RuntimeError("No videos found. Check VIDEO_IN.")


if __name__ == "__main__":
    merge(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
