"""NB2e. Prepare once on CPU, run isolated GPU workers, then assemble diagnostics."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
import trimesh

from ..config import load_config
from ..io_schema import load_stage_npz
from ..scene_geometry import VERSION as SCENE_VERSION
from ..semantics import save
from ..shape_completion import compare_surface, observed_mesh, project, recover
from ..utils.cloud_preview import BG, _label, _panel
from ..utils.video import read_video_frames
from .stage2c_clouds import Bundle, inputs, _unpack
from .stage2d_assets import _render

VERSION = "6.5.2"
MODELS = ("triposr","triposg")


def _depth(path, data, meta, row):
    if not path or not path.is_file():
        return None,"no_cache"
    cached,stamp = load_stage_npz(path)
    signature = [meta["video_sha256"],row["width"],row["height"],row["fps"],
                 load_config().stage2_geometry.moge_model_id]
    key = meta.get("depth_key",hashlib.sha256(json.dumps(signature).encode()).hexdigest())
    if (stamp.get("depth_key")!=key or not np.array_equal(cached["orig_frame_indices"],data["orig_frame_indices"])
            or cached["depth_maps"].shape!=(len(data["target_mask"]),row["height"],row["width"])):
        return None,"incompatible_cache"
    d = cached["depth_maps"]
    d *= data["depth_scale"][:,None,None]
    d[~_unpack(cached["valid_depth_masks"],row["width"]) | ~np.isfinite(d)] = 0
    return d,"matched"


def _baseline(path, asset, i, m, folder):
    """Optional exact NB2d comparison. Do not rebuild older assets with newer code."""
    if not path.is_file():
        return dict(status="report_only")
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if any(manifest[k]!=asset[k] for k in ("video","version","scene_key","instance_ids","objects")):
            raise ValueError("Unrelated NB2d mesh bundle")
        payload = archive.read(asset["objects"][i]["file"])
    mesh = trimesh.load(io.BytesIO(payload),file_type="ply",process=False)
    (folder/"NB2d.ply").write_bytes(payload)
    return dict(status="measured",**compare_surface(mesh,m))


def _clip(row, asset, videos, audit, inventory, scene, cache, work, min_pixels, assets_dir):
    video = row["video"]
    name = Path(video).stem+".npz"
    data,meta = load_stage_npz(scene/"scene3d"/name)
    inv = inventory.read(name)
    raw_audit = audit.read(name)
    idx,target,masks,_,_ = inputs(row,inv,raw_audit)
    if (meta["version"]!=SCENE_VERSION or meta["video"]!=video or asset["video"]!=video
            or meta["key"]!=asset["scene_key"] or meta["audit_sha256"]!=row["audit_sha256"]
            or meta["semantic_result_id"]!=row["semantic_result_id"]
            or meta["instance_ids"]!=row["instance_ids"] or asset["instance_ids"]!=row["instance_ids"]
            or any([o["id"] for o in source["objects"]]!=row["instance_ids"] for source in (asset,meta))
            or not np.array_equal(idx,data["orig_frame_indices"])
            or not np.array_equal(target,data["target_mask"])
            or ("inventory_sha256" in meta and hashlib.sha256(inv).hexdigest()!=meta["inventory_sha256"])):
        raise ValueError("Mismatched NB2b, NB2c or NB2d output")
    path = videos/video
    if hashlib.sha256(path.read_bytes()).hexdigest()!=meta["video_sha256"]:
        raise ValueError("NB0 video SHA mismatch")
    frames,fps,indices = read_video_frames(path,row["fps"],max(row["width"],row["height"]))
    if (not np.array_equal(indices,idx) or abs(fps-row["fps"])>.1
            or frames.shape[:3]!=(len(idx),row["height"],row["width"])):
        raise ValueError("NB0 frame mismatch")
    with np.load(io.BytesIO(raw_audit),allow_pickle=False) as raw:
        hands = _unpack(raw["left_masks_packed"] | raw["right_masks_packed"],row["width"])
    try:
        depth,cache_status = _depth(cache/name if cache else None,data,meta,row)
    except (OSError,KeyError,ValueError,BadZipFile,EOFError):
        depth,cache_status = None,"invalid_cache"
    # Older NB2c files lack inventory_sha256. Cross-check observed rays as well.
    for i,obj in enumerate(meta["objects"]):
        if any(obj.get(k)!=row["objects"][i].get(k) for k in
               ("physical_type","name","source_id","reconstruction_role")):
            raise ValueError("Object changed since NB2c")
        for t in np.flatnonzero(data["sample_counts"][i]):
            pts = data["samples_cam"][i,t,:data["sample_counts"][i,t]]
            u,v,_,ok = project(pts,np.eye(4),data["intrinsics_px"][t],masks.shape[-2:])
            if not (ok & masks[i,t,v,u]).all():
                raise ValueError("Inventory mask inconsistent with NB2c samples")
            if depth is not None and data["fusion_valid"][t]:
                if not np.allclose(depth[t,v,u],pts[:,2],rtol=.002,atol=.0005):
                    depth,cache_status = None,"depth_mismatch"
    result = dict(video=video,status="OK",scene_key=meta["key"],cache=cache_status,
                  support_only=meta["support_only"],missing_boxes=meta["missing_boxes"],
                  inventory_check="sha256" if "inventory_sha256" in meta else "metadata_and_samples",
                  objects=[])
    for i,(obj,baseline) in enumerate(zip(meta["objects"],asset["objects"])):
        item = dict(id=obj["id"],name=obj.get("name",obj["id"]),physical_type=obj["physical_type"],
                    reconstruction_role=obj.get("reconstruction_role","active"),
                    baseline=baseline["kind"],selected="NB2d" if baseline.get("file") else None,
                    simulation_ready=False,
                    flags=obj["quality_flags"],models={})
        result["objects"].append(item)
        if obj["physical_type"]!="rigid":
            item["skip"] = "nonrigid_or_unknown"
        elif "identity_uncertain" in obj["quality_flags"]:
            item["skip"] = "identity_uncertain"
        elif obj["status"]!="WORLD" or not data["fusion_valid"][obj["ref_index"]] or not baseline.get("file"):
            item["skip"] = "missing_pose_or_asset"
        if "skip" in item:
            continue
        folder = work/f"{Path(video).stem}_{i}"
        folder.mkdir()
        try:
            t = obj["ref_index"]
            if obj["ref_frame"]!=idx[t] or baseline["ref_frame"]!=idx[t]:
                raise ValueError("Reference frame mismatch")
            m,stats,crop = recover(data,meta,i,frames,masks,hands,depth)
            item.update(stats,ref_frame=int(idx[t]),folder=folder.name,
                        T_world_from_local=data["T_world_from_local"][i].tolist())
            np.savez_compressed(folder/"observations.npz",**m)
            if not cv2.imwrite(str(folder/"crop.png"),cv2.cvtColor(crop,cv2.COLOR_RGBA2BGRA)):
                raise IOError("Cannot save crop")
            try:
                item["baseline_fit"] = _baseline(assets_dir/(Path(video).stem+".zip"),asset,i,m,folder)
            except Exception as exc:
                item["baseline_fit"] = dict(status="unavailable",error=str(exc)[:400])
            if stats["added_px"]:
                try:
                    mesh,record = observed_mesh(data,meta,i,m)
                    item["multiview"] = dict(kind=record["kind"],quality=record["visual_quality"],
                                             flags=record["visual_flags"])
                    if mesh is not None:
                        item["multiview"].update(compare_surface(mesh,m))
                        mesh.export(folder/"multiview.ply")
                except Exception as exc:
                    item["multiview"] = dict(error=str(exc)[:400])
            if stats["visible_px"]<min_pixels:
                item["skip"] = "small_visible_mask"
        except Exception as exc:
            item.update(skip="preparation_failed",error=str(exc)[:400])
            item.pop("folder",None)
            result["status"] = "PARTIAL"
    return result


def prepare(videos,audit,inventory,scene,assets,work,cache=None,limit=None,min_pixels=512):
    """Use a fresh temporary workspace so a failed GPU run cannot reuse older meshes."""
    if min_pixels<1 or (limit is not None and limit<1):
        raise ValueError("Invalid limit or minimum area")
    work,scene = Path(work),Path(scene)
    work.mkdir(parents=True,exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("Use an empty workspace")
    inventory,audit = Bundle(inventory,"inventory"),Bundle(audit,"audit")
    rows = {r["video"]:r for r in inventory.rows(None)}
    report = json.loads(Path(assets).read_text(encoding="utf8"))
    clips = report["clips"][:limit]
    if (not clips or report["scene_version"]!=SCENE_VERSION or report["version"] not in ("6.4.4","6.4.4.1")
            or len({r["video"] for r in clips})!=len(clips)):
        raise ValueError("Need matching NB2d asset_report.json")
    summary = dict(version=VERSION,asset_version=report["version"],clips=[],workers={})
    for asset in clips:
        video = asset["video"]
        try:
            row = rows[video]
            result = _clip(row,asset,Path(videos),audit,inventory,scene,Path(cache) if cache else None,
                           work,min_pixels,Path(assets).parent/"assets")
        except Exception as exc:
            result = dict(video=video,status="ERROR",error=f"{type(exc).__name__}: {exc}"[:500],objects=[])
        summary["clips"].append(result)
        print(video,result["status"],result.get("error",result.get("cache")),flush=True)
    jobs = [o["folder"] for r in summary["clips"] for o in r["objects"] if "skip" not in o]
    save(work/"jobs.json",jobs)
    save(work/"prepared.json",summary)
    return jobs


def _preview(folder,item):
    m,_ = load_stage_npz(folder/"observations.npz")
    panels = []
    crop = cv2.imread(str(folder/"crop.png"),cv2.IMREAD_UNCHANGED)
    img = cv2.cvtColor(crop,cv2.COLOR_BGRA2RGB)
    img[crop[:,:,3]==0] = BG
    panels.append(("Input",cv2.resize(img,(240,240))))
    pts = np.vstack((m["xyz"],m["extra"]))
    color = np.vstack((m["rgb"],np.tile([20,240,135],(len(m["extra"]),1))))
    panels.append(("Added points in green",_panel(pts,color,240,240,0)))
    for key in ("NB2d","multiview",*MODELS):
        path = folder/(key+".ply")
        if not path.is_file():
            continue
        mesh = trimesh.load(path,process=False)
        if len(mesh.faces)>60000:
            # Bound CPU preview cost. The original exported mesh is untouched.
            from ..utils.cloud_registration import subset
            sel = subset(len(mesh.vertices),60000)
            panel = _panel(mesh.vertices[sel],mesh.visual.vertex_colors[sel,:3],240,240,50)
        else:
            panel = _render(mesh,50,pts,240,240)
        panels.append((key+" / 50 deg",panel))
    row = np.full((310,240*len(panels),3),BG,np.uint8)
    _label(row,f"{item['id']} {item['name'][:28]}  +{item['added_px']} px",(10,24),size=.48)
    for j,(title,panel) in enumerate(panels):
        row[33:273,j*240:(j+1)*240] = panel
        _label(row,title,(j*240+8,296),size=.44)
    return cv2.imencode(".jpg",cv2.cvtColor(row,cv2.COLOR_RGB2BGR))[1].tobytes()


def finish(work,out,models):
    work,out = Path(work),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    result = json.loads((work/"prepared.json").read_text(encoding="utf8"))
    for model in models:
        if model not in MODELS:
            raise ValueError(model)
        log = work/(model+".json")
        result["workers"][model] = (json.loads(log.read_text(encoding="utf8")) if log.exists()
                                    else dict(status="WORKER_FAILED"))
    with ZipFile(out/"completion_diagnostics.zip","w") as diag, ZipFile(out/"proposals.zip","w") as bundle:
        for clip in result["clips"]:
            for item in clip["objects"]:
                if "folder" not in item:
                    continue
                name = item["folder"]
                folder = work/name
                for key in models:
                    entry = folder/(key+".json")
                    if entry.is_file():
                        item["models"][key] = json.loads(entry.read_text(encoding="utf8"))
                    elif "skip" not in item:
                        item["models"][key] = dict(status="NOT_RUN")
                try:
                    diag.writestr(name+".jpg",_preview(folder,item))
                except Exception as exc:
                    item["preview_error"] = str(exc)[:400]
                for f in folder.iterdir():
                    if f.name!="NB2d.ply" and f.suffix in (".ply",".npz",".npy",".png"):
                        bundle.write(f,name+"/"+f.name)
        save(out/"completion_report.json",result)
        for archive in (diag,bundle):
            archive.write(out/"completion_report.json","completion_report.json")
    return result
