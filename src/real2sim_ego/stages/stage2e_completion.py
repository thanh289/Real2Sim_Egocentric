"""NB2e. Prepare once on CPU, run isolated GPU workers, then assemble diagnostics."""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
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
from ..scene_assets import VERSION as ASSET_VERSION, build_asset
from ..semantics import save
from ..shape_completion import compare_surface, native_crops, observed_mesh, project, recover
from ..shape_validation import choose, evaluate, local_bridge, rebuild, validation_views
from ..utils.cloud_preview import BG, _label, _panel
from ..utils.video import read_video_frames
from .stage2c_clouds import Bundle, inputs, _unpack
from .stage2d_assets import _render

VERSION = "6.5.3"
MODELS = ("triposr","triposg")


def _depth(path, data, meta, row):
    if not path or not path.is_file():
        return None,"no_cache",None
    cached,stamp = load_stage_npz(path)
    signature = [meta["video_sha256"],row["width"],row["height"],row["fps"],
                 load_config().stage2_geometry.moge_model_id]
    key = meta.get("depth_key",hashlib.sha256(json.dumps(signature).encode()).hexdigest())
    if (stamp.get("depth_key")!=key or not np.array_equal(cached["orig_frame_indices"],data["orig_frame_indices"])
            or cached["depth_maps"].shape!=(len(data["target_mask"]),row["height"],row["width"])):
        return None,"incompatible_cache",None
    d = cached["depth_maps"]
    d[~_unpack(cached["valid_depth_masks"],row["width"]) | ~np.isfinite(d)] = 0
    scaled = d.copy()
    scaled *= data["depth_scale"][:,None,None]
    scaled[~np.isfinite(scaled)] = 0
    return scaled,"matched",(d,cached["intrinsics_px"])


def _index_assets(root):
    """Kaggle can unpack each clip ZIP, sometimes under an extra directory."""
    result = defaultdict(list)
    for p in root.rglob("*.zip"):
        result[p.stem].append(p)
    for p in root.rglob("manifest.json"):
        try:
            manifest = json.loads(p.read_text(encoding="utf8"))
            if "scene_key" in manifest:
                result[Path(manifest["video"]).stem].append(p.parent)
        except (OSError,ValueError,KeyError,TypeError):
            continue
    return result


def _baseline(paths, asset, i, m, folder, data, meta):
    """Verify provenance before loading. Rebuild only with the same asset version."""
    payload = None
    filename = asset["objects"][i]["file"]
    if filename!=f"local_{i}.ply":
        raise ValueError("Invalid mesh filename")
    for path in paths:
        try:
            if path.is_dir():
                manifest = json.loads((path/"manifest.json").read_text(encoding="utf8"))
                source = "unpacked"
            else:
                with ZipFile(path) as archive:
                    manifest = json.loads(archive.read("manifest.json"))
                source = "zip"
            if any(manifest[k]!=asset[k] for k in ("video","version","scene_key","instance_ids","objects")):
                continue
            if path.is_dir():
                payload = (path/filename).read_bytes()
            else:
                with ZipFile(path) as archive:
                    payload = archive.read(filename)
            break
        except (OSError,KeyError,BadZipFile,ValueError):
            continue
    if payload is None:
        if asset["version"]!=ASSET_VERSION:
            return dict(status="report_only")
        mesh,record = build_asset(data,meta,i)
        if mesh is None or any(record.get(k)!=asset["objects"][i].get(k)
                               for k in ("selected","kind","ref_frame","vertices","faces")):
            return dict(status="rebuild_mismatch")
        payload = mesh.export(file_type="ply")
        source = "rebuilt"
    mesh = trimesh.load(io.BytesIO(payload),file_type="ply",process=False)
    (folder/"NB2d.ply").write_bytes(payload)
    return dict(status="measured",source=source,**compare_surface(mesh,m))


def _clip(row, asset, videos, audit, inventory, scene, cache, work, min_pixels, sources, budget, validate):
    video = row["video"]
    name = Path(video).stem+".npz"
    data,meta = load_stage_npz(scene/"scene3d"/name)
    inv = inventory.read(name)
    raw_audit = audit.read(name)
    idx,target,masks,excluded,_ = inputs(row,inv,raw_audit)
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
        depth,cache_status,raw_depth = _depth(cache/name if cache else None,data,meta,row)
    except (OSError,KeyError,ValueError,BadZipFile,EOFError):
        depth,cache_status,raw_depth = None,"invalid_cache",None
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
                    depth,cache_status,raw_depth = None,"depth_mismatch",None
    result = dict(video=video,status="OK",scene_key=meta["key"],cache=cache_status,
                  support_only=meta["support_only"],missing_boxes=meta["missing_boxes"],
                  inventory_check="sha256" if "inventory_sha256" in meta else "metadata_and_samples",
                  objects=[])
    native_jobs = {}
    split = None
    if validate and any(o["physical_type"]=="rigid" for o in meta["objects"]):
        try:
            split = rebuild(row,frames,masks,hands,excluded,raw_depth,idx,target,budget)
        except Exception as exc:
            result["split_error"] = f"{type(exc).__name__}: {exc}"[:400]
    result["holdout_frames"] = idx[split["held"]].tolist() if split else []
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
            item.update(ref_frame=int(idx[t]),folder=folder.name,
                        T_world_from_local=data["T_world_from_local"][i].tolist())
            # The published asset and its metrics never enter model fitting or
            # validation. All competitors use a separate reconstruction below.
            a,b = data["offsets"][i:i+2]
            original = dict(xyz=data["xyz_local"][a:b],extra=np.empty((0,3)),pitch=obj["voxel_m"],
                            mask=masks[i,t],hidden=hands[t] | (masks[:,t].sum(0)>masks[i,t]),
                            cam=np.linalg.inv(data["T_world_from_cam"][t])@data["T_world_from_local"][i],
                            K=data["intrinsics_px"][t])
            try:
                item["baseline_fit"] = _baseline(sources[Path(video).stem],asset,i,original,folder,data,meta)
            except Exception as exc:
                item["baseline_fit"] = dict(status="unavailable",error=str(exc)[:400])
            src,description = data,meta
            images,tracks,occluders,d = frames,masks,hands,depth
            control = None
            if split:
                ref = split["meta"]["objects"][i]
                if ref["status"]=="WORLD" and "identity_uncertain" not in ref["quality_flags"]:
                    control,_ = build_asset(split["data"],split["meta"],i)
                if control is not None:
                    src,description = split["data"],split["meta"]
                    images,tracks,occluders,d = (split[k] for k in ("frames","masks","hands","depth"))
            local_jobs = {}
            m,stats,crop = recover(src,description,i,images,tracks,occluders,d,local_jobs,folder/"crop.png")
            item.update(stats,fit_ref_frame=description["objects"][i]["ref_frame"],
                        protocol="holdout" if control is not None else "diagnostic_only")
            np.savez_compressed(folder/"observations.npz",**m)
            if not cv2.imwrite(str(folder/"crop.png"),cv2.cvtColor(crop,cv2.COLOR_RGBA2BGRA)):
                raise IOError("Cannot save crop")
            for n,options in local_jobs.items():
                native_jobs.setdefault(n,[]).extend((dest,mask,item,added,colors)
                                                   for dest,mask,added,colors in options)
            if control is not None:
                control.export(folder/"control.ply")
                item["control_fit"] = compare_surface(control,m)
                bridge = local_bridge(data,meta,split,i)
                if bridge is not None:
                    item["T_local_from_fit"] = bridge.tolist()
                    np.savez_compressed(folder/"published.npz",**original)
                try:
                    checks,views = validation_views(split,frames,masks,hands,raw_depth,idx,i)
                    item["validation_views"] = checks
                    if views:
                        np.savez_compressed(folder/"validation.npz",**views)
                except Exception as exc:
                    item["validation_error"] = str(exc)[:400]
            if stats["added_px"]:
                try:
                    mesh,record = observed_mesh(src,description,i,m)
                    item["multiview"] = dict(kind=record["kind"],quality=record["visual_quality"],
                                             flags=record["visual_flags"],
                                             retained_islands=record.get("retained_islands",False))
                    if mesh is not None:
                        item["multiview"].update(compare_surface(mesh,m))
                        mesh.export(folder/"multiview.ply")
                except Exception as exc:
                    item["multiview"] = dict(error=str(exc)[:400])
            if stats["crop_pixels"]<min_pixels:
                item["skip"] = "small_visible_mask"
        except Exception as exc:
            item.update(skip="preparation_failed",error=str(exc)[:400])
            item.pop("folder",None)
            result["status"] = "PARTIAL"
    try:
        native_crops(path,native_jobs)
    except (cv2.error,ValueError,OSError) as exc:
        result["native_crop_warning"] = str(exc)[:300]
    return result


def prepare(videos,audit,inventory,scene,assets,work,cache=None,limit=None,min_pixels=512,
            assets_dir=None,budget=8,validate=True):
    """Use a fresh temporary workspace so a failed GPU run cannot reuse older meshes."""
    if min_pixels<1 or (limit is not None and limit<1) or not 1<=budget<=12:
        raise ValueError("Invalid limit, view budget or minimum area")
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
    sources = _index_assets(Path(assets_dir) if assets_dir else Path(assets).parent)
    summary = dict(version=VERSION,asset_version=report["version"],clips=[],workers={},
                   validation_enabled=validate,view_budget=budget)
    for asset in clips:
        video = asset["video"]
        try:
            row = rows[video]
            result = _clip(row,asset,Path(videos),audit,inventory,scene,Path(cache) if cache else None,
                           work,min_pixels,sources,budget,validate)
        except Exception as exc:
            result = dict(video=video,status="ERROR",error=f"{type(exc).__name__}: {exc}"[:500],objects=[])
        summary["clips"].append(result)
        print(video,result["status"],result.get("error",result.get("cache")),flush=True)
    jobs = [o["folder"] for r in summary["clips"] for o in r["objects"] if "skip" not in o]
    save(work/"jobs.json",jobs)
    save(work/"prepared.json",summary)
    return jobs


def _select_visual(folder,item):
    """Freeze the validation choice before checking transfer to the output frame."""
    if item.get("protocol")!="holdout":
        item["decision"] = "no_independent_control"
        return
    if not (folder/"validation.npz").is_file():
        item["decision"] = "no_registered_holdout"
        return
    views,_ = load_stage_npz(folder/"validation.npz")
    fits = dict(control=item["control_fit"])
    if "visible_coverage" in item.get("multiview",{}):
        fits["multiview"] = item["multiview"]
    fits.update({name:s for name,s in item["models"].items() if s.get("status")=="PROPOSAL"})
    scores = item["validation_scores"] = {}
    with np.load(folder/"observations.npz",allow_pickle=False) as obs:
        pitch = float(obs["pitch"])
        used = set(item["views"]) | set(item["contributors"]) | {item["crop_frame"]}
        if used.intersection(views["frame"]):
            raise ValueError("Overlapping fitting and validation frames")
    for key in fits:
        try:
            mesh = trimesh.load(folder/(key+".ply"),process=False)
            overlay = []
            scores[key] = evaluate(mesh,views,pitch,overlay)
            if overlay:
                cv2.imwrite(str(folder/(key+"_validation.jpg")),cv2.cvtColor(overlay[0],cv2.COLOR_RGB2BGR))
        except Exception as exc:
            if key=="control":
                raise
            item.setdefault("validation_errors",{})[key] = str(exc)[:400]
    winner,flags = choose(scores,fits)
    item.update(validation_winner=winner,rejections=flags)
    if winner=="NB2d":
        item["decision"] = "insufficient_validation" if len(views["frame"])<2 else "retain_baseline"
        return
    if "T_local_from_fit" not in item or item["baseline_fit"].get("status")!="measured":
        item["decision"] = "unverified_local_transfer"
        return
    mesh = trimesh.load(folder/(winner+".ply"),process=False)
    mesh.apply_transform(np.asarray(item["T_local_from_fit"]))
    published,_ = load_stage_npz(folder/"published.npz")
    fit = item["transfer_fit"] = compare_surface(mesh,published)
    base = item["baseline_fit"]
    if (fit["visible_coverage"]<base["visible_coverage"]-.04 or
            fit["outside_fraction"]>base["outside_fraction"]+.03 or
            fit["median_error_mm"]>base["median_error_mm"]+1000*float(published["pitch"])):
        item["decision"] = "published_fit_regression"
        return
    mesh.export(folder/"selected.ply")
    item.update(selected=winner,decision="validated_visual")


def _preview(folder,item):
    m,_ = load_stage_npz(folder/"observations.npz")
    panels = []
    overlays = []
    crop = cv2.imread(str(folder/"crop.png"),cv2.IMREAD_UNCHANGED)
    img = cv2.cvtColor(crop,cv2.COLOR_BGRA2RGB)
    img[crop[:,:,3]==0] = BG
    panels.append((f"Input f={item['crop_frame']}",cv2.resize(img,(240,240))))
    pts = np.vstack((m["xyz"],m["extra"]))
    color = np.vstack((m["rgb"],np.tile([20,240,135],(len(m["extra"]),1))))
    panels.append(("Added points in green",_panel(pts,color,240,240,0)))
    baseline = "control" if (folder/"control.ply").exists() else "NB2d"
    for key in (baseline,"multiview",*MODELS):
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
        validation = item.get("validation_scores",{}).get(key)
        label = key+" / 50 deg"
        if validation:
            label += f"  {np.mean([v['score'] for v in validation]):.3f}"
            path = folder/(key+"_validation.jpg")
            if path.is_file():
                overlays.append((len(panels),validation[0]["frame"],cv2.imread(str(path))))
        panels.append((label,panel))
    row = np.full((518 if overlays else 310,240*len(panels),3),BG,np.uint8)
    if overlays:
        _label(row,f"Held-out frame {overlays[0][1]} / masked regions ignored",(15,346),size=.46)
        for j,(text,color) in enumerate([("Depth match",(64,220,160)),("Depth mismatch",(140,122,251)),
                ("Missing surface",(251,166,65)),("Outside mask",(236,79,113)),
                ("Unknown depth",(149,161,177))]):
            _label(row,text,(15,374+j*26),color,size=.45)
        for j,_,img in overlays:
            row[310:,240*j:240*(j+1)] = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    _label(row,f"{item['id']} {item['name'][:28]}  +{item['added_px']} px",(10,24),size=.48)
    if len(panels)>2:
        _label(row,f"Visual  {item['selected']}  /  {item['decision']}",(400,24),size=.43)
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
                    _select_visual(folder,item)
                except Exception as exc:
                    item.update(selected="NB2d",decision="evaluation_error",validation_error=str(exc)[:400])
                visual = folder/("NB2d.ply" if item["selected"]=="NB2d" else "selected.ply")
                if visual.is_file():
                    item["visual_file"] = name+"/selected.ply"
                    bundle.write(visual,item["visual_file"])
                try:
                    diag.writestr(name+".jpg",_preview(folder,item))
                except Exception as exc:
                    item["preview_error"] = str(exc)[:400]
                for f in folder.iterdir():
                    if (f.name not in ("NB2d.ply","selected.ply","published.npz","validation.npz")
                            and f.suffix in (".ply",".npz",".npy",".png")):
                        bundle.write(f,name+"/"+f.name)
        items = [o for c in result["clips"] for o in c["objects"]]
        result["visual_counts"] = dict(Counter(o["selected"] or "unavailable" for o in items))
        result["decisions"] = dict(Counter(o.get("decision",o.get("skip")) for o in items))
        save(out/"completion_report.json",result)
        for archive in (diag,bundle):
            archive.write(out/"completion_report.json","completion_report.json")
    return result
