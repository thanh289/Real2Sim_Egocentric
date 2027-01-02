"""NB2c batch runner. No dependency on a primary object, table pose or hand model."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import time
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from real2sim_ego.config import load_config
from real2sim_ego.io_schema import load_stage_npz, save_stage_npz
from real2sim_ego.scene_geometry import VERSION, reconstruct
from real2sim_ego.semantics import save
from real2sim_ego.utils.cloud_preview import ply, preview
from real2sim_ego.utils.video import read_video_frames


class Bundle:
    """Resolve a unique report/folder inside a Kaggle dataset or ZIP without extraction."""
    def __init__(self, source, folder):
        path = Path(source)
        self.path = path
        self.folder = folder
        self.names = {}
        if path.is_dir():
            self.root = path if path.name == folder else path/folder
            if not self.root.is_dir():
                raise ValueError(f"Missing {folder}/ under {path}")
        else:
            with ZipFile(path) as archive:
                for name in archive.namelist():
                    f = Path(name)
                    if f.parent.name == folder and f.suffix == ".npz":
                        key = f.name
                    elif folder == "inventory" and f.name == "inventory_report.json":
                        key = f.name
                    else:
                        continue
                    if key in self.names:
                        raise ValueError("Duplicate bundle entry: "+key)
                    self.names[key] = name

    def read(self, name):
        if Path(name).name != name:
            raise ValueError("Invalid filename")
        if self.path.is_dir():
            base = self.root.parent if name.endswith(".json") else self.root
            return (base/name).read_bytes()
        with ZipFile(self.path) as archive:
            return archive.read(self.names[name])

    def rows(self, limit):
        rows = json.loads(self.read("inventory_report.json"))["clips"]
        if not rows or len({r["video"] for r in rows}) != len(rows):
            raise ValueError("Empty or duplicate inventory")
        for r in rows:
            video = r["video"]
            if Path(video).name != video or not video.endswith(".mp4") or "\\" in video:
                raise ValueError("Invalid video name")
        return rows[:limit]


def _meta(data):
    return json.loads(str(data["__meta_json__"].item()))


def _unpack(packed, width):
    return np.unpackbits(packed, axis=-1, count=width).astype(bool)


def inputs(row, inventory_bytes, audit_bytes):
    if hashlib.sha256(audit_bytes).hexdigest() != row["audit_sha256"]:
        raise ValueError("NB2 audit SHA-256 differs from NB2b")
    w, h = row["width"], row["height"]
    with np.load(io.BytesIO(inventory_bytes), allow_pickle=False) as inv, \
            np.load(io.BytesIO(audit_bytes), allow_pickle=False) as audit:
        meta, original = _meta(inv), _meta(audit)
        if meta != row or any(original[k] != meta[k] for k in ("video", "semantic_result_id", "height", "width", "fps")):
            raise ValueError("Inventory index, masks and NB2 metadata must match")
        idx, target = inv["orig_frame_indices"], inv["target_mask"].astype(bool)
        if (not np.array_equal(idx, audit["orig_frame_indices"]) or not np.array_equal(target, audit["target_mask"])
                or idx.ndim != 1 or not len(idx) or not np.all(np.diff(idx)>0) or not target.any()):
            raise ValueError("Inconsistent timeline")
        if ([o["id"] for o in meta["objects"]] != meta["instance_ids"]
                or any(o["mask_index"] != i for i,o in enumerate(meta["objects"]))):
            raise ValueError("Broken object mask order")
        selected = _unpack(inv["instance_masks_packed"], w)
        hands = _unpack(audit["left_masks_packed"] | audit["right_masks_packed"], w)
        if hands.shape != (len(idx),h,w) or selected.shape != (len(meta["objects"]),len(idx),h,w):
            raise ValueError("Unexpected mask shape")
        selected &= ~hands[None]
        # Exclude unresolved moving proposals too. Use NB2b masks for object geometry.
        dynamic = [t["source_index"] for t in meta["tracks"] if t["decision"] in ("REPAIR","REVIEW")]
        if dynamic:
            hands |= _unpack(np.bitwise_or.reduce(audit["instance_masks_packed"][dynamic], axis=0), w)
    return idx, target, selected, hands, original


class DepthProvider:
    def __init__(self, device, model_id):
        self.model = None
        self.device, self.model_id = device, model_id

    def infer(self, frames):
        import torch
        from ..utils.moge import denormalize_moge_intrinsics, load_moge2_model
        if self.model is None:
            self.model = load_moge2_model(self.model_id, self.device)
        n, h, w = frames.shape[:3]
        depth = np.zeros((n,h,w), np.float16)
        valid = np.zeros((n,h,w), bool)
        intrinsics = np.empty((n,3,3), np.float32)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        with torch.inference_mode():
            for i, frame in enumerate(frames):
                img = torch.from_numpy(frame).permute(2,0,1).to(device=self.device, dtype=dtype)/255.
                result = self.model.infer(img)
                d = result["depth"].float().cpu().numpy()
                valid[i] = result["mask"].bool().cpu().numpy() & np.isfinite(d) & (d>.05) & (d<20)
                depth[i] = np.where(valid[i], d, 0.)
                intrinsics[i] = denormalize_moge_intrinsics(
                    result["intrinsics"].float().cpu().numpy(), w, h)
                del result
        return depth, valid, intrinsics


def get_depth(provider, frames, idx, row, legacy, cache, key, save_depth, prior=None):
    shape = frames.shape[:3]
    for path, source in ((prior, "prior_cache"), (legacy, "NB2"), (cache, "cache")):
        if path is None or not path.is_file():
            continue
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = _meta(data)
                if source == "NB2":
                    audit = meta.get("multi_object", {})
                    if any(audit.get(k) != row[k] for k in ("video","semantic_result_id","fps","width","height")):
                        continue
                elif meta.get("depth_key") != key:
                    continue
                if not np.array_equal(data["orig_frame_indices"], idx):
                    continue
                d, K = data["depth_maps"], data["intrinsics_px"]
                valid = _unpack(data["valid_depth_masks"], shape[2])
                if (d.shape == valid.shape == shape and K.shape == (len(idx),3,3)
                        and np.isfinite(K).all() and np.all(K[:,(0,1),(0,1)] > 0)):
                    return d, valid, K, source
        except (KeyError, ValueError, OSError, BadZipFile, EOFError):
            continue
    d, valid, K = provider.infer(frames)
    if save_depth:
        save_stage_npz(cache, dict(depth_maps=d, valid_depth_masks=np.packbits(valid,axis=-1),
                                   intrinsics_px=K, orig_frame_indices=idx), dict(depth_key=key))
    return d, valid, K, "MoGe-2"


def process(row, inventory, audit, videos, out, provider, legacy_dir=None, max_views=5,
            support=True, save_depth=True, refresh=False, prior_dir=None):
    name = row["video"]
    stem = Path(name).stem
    filename = stem+".npz"
    path, thumb = out/"scene3d"/filename, out/"preview"/(stem+".jpg")
    inv = inventory.read(filename)
    idx, target, masks, excluded, original = inputs(row, inv, audit.read(filename))
    video = videos/name
    video_sha = hashlib.sha256(video.read_bytes()).hexdigest()
    signature = [video_sha, row["width"], row["height"], row["fps"], provider.model_id]
    depth_key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    legacy = legacy_dir/filename if legacy_dir else None
    prior = prior_dir/filename if prior_dir else None
    def stamp(file):
        if file and file.is_file():
            stat = file.stat()
            return [str(file.resolve()), stat.st_size, stat.st_mtime_ns]
    key = hashlib.sha256(inv + json.dumps([VERSION, depth_key, max_views, support,
                                          stamp(legacy), stamp(prior)]).encode()).hexdigest()
    if not refresh and path.is_file() and thumb.is_file():
        try:
            with np.load(path, allow_pickle=False) as data, ZipFile(path) as archive:
                cached = _meta(data)
                if cached["key"] == key and archive.testzip() is None:
                    return dict(cached, resumed=True)
        except (ValueError, KeyError, BadZipFile, OSError, EOFError):
            pass
    frames, fps, sampled = read_video_frames(video, target_fps=row["fps"],
                                              max_long_side=max(row["width"],row["height"]))
    if (not np.array_equal(sampled,idx) or abs(fps-row["fps"])>.1
            or frames.shape[:3] != excluded.shape):
        raise ValueError("NB0 RGB and NB2 timeline/resolution mismatch")
    depth, valid, K, source = get_depth(provider, frames, idx, row, legacy,
                                      out/"depth_cache"/filename, depth_key, save_depth, prior)
    allow_plane = support and original.get("support_hint") != "none_visible"
    comparisons = {}
    arrays, meta = reconstruct(frames, depth, valid, K, masks, excluded, row, idx, target,
                               max_views=max_views, support=allow_plane, comparisons=comparisons)
    objects = meta["objects"]
    world = sum(o["status"] == "WORLD" for o in objects)
    if not objects:
        status = "NO_KEEP"
    elif not len(arrays["xyz_local"]):
        status = "NO_DEPTH"
    elif (meta["support_only"] or world < len(objects) or meta["camera_checks"]["usable_frames"] < .5*meta["target_frames"]
          or any(not o["in_snapshot"] or o["quality"] == "limited" for o in objects)):
        status = "PARTIAL"
    else:
        status = "OK"
    meta.update(status=status, key=key, video_sha256=video_sha, depth_source=source,
                inventory_sha256=hashlib.sha256(inv).hexdigest(), depth_key=depth_key,
                audit_sha256=row["audit_sha256"], semantic_result_id=row["semantic_result_id"],
                support_enabled=allow_plane, world_objects=world, fps=fps,
                width=row["width"], height=row["height"], instance_ids=row["instance_ids"])
    jpg = preview(frames[meta["anchor_index"]], masks, arrays, meta, comparisons)
    save_stage_npz(path, arrays, meta)
    thumb.parent.mkdir(exist_ok=True)
    thumb.write_bytes(jpg)
    return meta


def run(videos, source, inventory_path, out, device="cuda:0", legacy_dir=None,
        limit=None, max_views=5, support=True, save_depth=True, refresh=False,
        shards=1, shard=0, provider=None, prior_dir=None):
    if not (0 <= shard < shards and 1 <= max_views <= 12 and (limit is None or limit>0)):
        raise ValueError("Invalid shard, view budget or limit")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    inventory, audit = Bundle(inventory_path,"inventory"), Bundle(source,"audit")
    rows = inventory.rows(limit)[shard::shards]
    if prior_dir is not None:
        prior_dir = Path(prior_dir)
        if not any(prior_dir.glob("*.npz")):
            raise ValueError("DEPTH_CACHE_IN must point to an NB2c depth_cache folder with NPZ files")
    if legacy_dir is None and audit.path.is_dir():
        legacy_dir = audit.root.parent
    if provider is None:
        model = load_config().stage2_geometry.moge_model_id
        provider = DepthProvider(device, model)
    cv2.setNumThreads(1)
    results = []
    for row in rows:
        start = time.monotonic()
        result = dict(video=row["video"])
        try:
            if row["status"] == "ERROR":
                result.update(status="UPSTREAM_ERROR", error=row.get("error"))
            else:
                result.update(process(row, inventory, audit, Path(videos), out, provider,
                                      Path(legacy_dir) if legacy_dir else None, max_views,
                                      support, save_depth, refresh, prior_dir))
        except Exception as exc:
            result.update(status="ERROR", error=f"{type(exc).__name__}: {exc}"[:500])
        result["seconds"] = round(time.monotonic()-start,3)
        if device.startswith("cuda"):
            import torch
            result["worker_peak_mib"] = round(torch.cuda.max_memory_allocated(device)/2**20)
            if result["status"] == "ERROR":
                torch.cuda.empty_cache()
        print(result["video"], result["status"], result.get("depth_source",""),
              result.get("seconds"), result.get("error",""), flush=True)
        results.append(result)
        if len(results) % 20 == 0:
            save(out/f"worker_{shard}.json",dict(clips=results))
    save(out/f"worker_{shard}.json",dict(clips=results))
    return results


def finish(out, inventory_path, shards=1, limit=None, export_ply=True):
    out = Path(out)
    rows = Bundle(inventory_path, "inventory").rows(limit)
    results = []
    for shard in range(shards):
        actual = json.loads((out/f"worker_{shard}.json").read_text(encoding="utf8"))["clips"]
        if [r["video"] for r in actual] != [r["video"] for r in rows[shard::shards]]:
            raise ValueError("Missing or stale worker report")
        results.extend(actual)
    results.sort(key=lambda r:r["video"])
    objects = [o for r in results for o in r.get("objects",[])]
    summary = dict(version=VERSION,
                   identity_filtered_count=sum(bool(o["identity"]["excluded_frames"]) for o in objects),
                   grade_counts=dict(Counter(o["geometry_grade"] for o in objects)),
                   support_only_count=sum(bool(r.get("support_only")) for r in results),
                   quality_counts=dict(Counter(o["quality"] for o in objects)),
                   quality_flags=dict(Counter(flag for o in objects for flag in o["quality_flags"])),
                   fusion_counts=dict(Counter(o["fusion"]["decision"] for o in objects if "fusion" in o)),
                   support_count=sum(len(r.get("support_planes",[])) for r in results),
                   counts=dict(Counter(r["status"] for r in results)),
                   depth_sources=dict(Counter(r["depth_source"] for r in results if "depth_source" in r)),
                   clips=results)
    save(out/"scene_report.json", summary)
    with ZipFile(out/"scene_diagnostics.zip","w") as diag:
        diag.write(out/"scene_report.json","scene_report.json")
        for r in results:
            if "key" not in r:
                continue
            stem = Path(r["video"]).stem
            diag.write(out/"preview"/(stem+".jpg"),stem+".jpg")
            if export_ply:
                arrays, meta = load_stage_npz(out/"scene3d"/(stem+".npz"))
                if meta["key"] != r["key"]:
                    raise ValueError("Scene output changed while merging")
                with ZipFile(out/"scene3d"/(stem+"_ply.zip"),"w") as assets:
                    assets.writestr("scene.ply",ply(arrays["scene_xyz"],arrays["scene_rgb"]))
                    for i, obj in enumerate(meta["objects"]):
                        a,b = arrays["offsets"][i:i+2]
                        if b > a:
                            assets.writestr(f"local_{i}.ply",ply(arrays["xyz_local"][a:b],arrays["rgb"][a:b]))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("videos","source","inventory_path","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--legacy_dir", type=Path)
    parser.add_argument("--prior_dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_views", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--support", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_depth", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--refresh", action="store_true")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
