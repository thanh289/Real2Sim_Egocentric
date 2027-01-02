"""CPU-only NB2d asset export. Read one indexed NB2c scene at a time."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time
from zipfile import ZipFile

import cv2
import numpy as np

from ..io_schema import load_stage_npz
from ..scene_assets import VERSION, build_asset
from ..scene_geometry import VERSION as SCENE_VERSION
from ..semantics import save
from ..utils.asset_quality import unavailable
from ..utils.cloud_preview import BG, PALETTE, _label, _panel


def _render(mesh, angle, bounds, width=344, height=212):
    """Headless orthographic triangle preview. Use the exported PLY for inspection."""
    panel = np.full((height,width,3),BG,np.uint8)
    theta = np.deg2rad(angle)
    c,s = np.cos(theta),np.sin(theta)
    rotation = np.array([[c,0,-s],[0,1,0],[s,0,c]])
    xyz = mesh.vertices @ rotation
    lo,hi = np.percentile((bounds@rotation)[:,:2],[.5,99.5],axis=0)
    scale = min((width-40)/max(.01,hi[0]-lo[0]),(height-36)/max(.01,hi[1]-lo[1]))*.88
    pixels = np.rint((xyz[:,:2]-(lo+hi)*.5)*scale+[width/2,height/2]).astype(np.int32)
    # Sort far to near. Flat lighting makes folds and missing triangles visible.
    normals = mesh.face_normals @ rotation
    gain = .40+.67*np.abs(normals @ np.array([.25,.45,.855]))
    colors = np.clip(mesh.visual.face_colors[:,:3]*gain[:,None],0,255).astype(np.uint8)
    triangles = pixels[mesh.faces]
    for j in np.argsort(xyz[mesh.faces,2].mean(1))[::-1]:
        cv2.fillConvexPoly(panel,triangles[j],colors[j].tolist())
    return panel


def _row(i, points, rgb, mesh, info, comparison=None):
    row = np.full((395,1440,3),BG,np.uint8)
    title = f"{info['id']}   {info['name'][:32]}    /    {info['kind']}"
    _label(row,title,(18,24),PALETTE[i%len(PALETTE)],.57)
    notes = info["quality_flags"]+info["reasons"]
    _label(row,", ".join(notes)[:105],(18,48),size=.46)
    _label(row,"Before  /  "+info.get("baseline_result","no surface"),(725,25),size=.51)
    _label(row,"Selected  /  "+info.get("selected","none"),(1080,25),size=.51)
    if len(points):
        row[59:271,12:356] = _panel(points,rgb,344,212,50)
    if comparison and "baseline" in comparison:
        row[59:271,368:712] = _render(comparison["baseline"],50,points)
        _label(row,"Before  /  50 deg",(374,292))
    if mesh is not None:
        row[59:271,724:1068] = _render(mesh,50,points)
        row[59:271,1080:1424] = _render(mesh,0,points)
        _label(row, f"{info['faces']} faces    closed {info['watertight']}",(1080,48),size=.47)
        _label(row, f"frame {info['ref_frame']}    {len(points)} pts",(18,292))
        _label(row,"Selected  /  50 deg",(730,292))
        _label(row,"Selected  /  front",(1086,292))
    for j,att in enumerate(info.get("attempts",[])):
        fit = att.get("main_fit",att["surface_fit"])
        label = f"{att['method']} {fit['coverage']:.1%} / {1000*fit['deviation_m']:.2f} mm"
        color = PALETTE[i%len(PALETTE)] if att["method"]==info.get("selected") else (182,194,208)
        _label(row,label,(18+470*(j%3),321+23*(j//3)),color,.45)
    quality = f"Visual   {info['visual_quality']}     /     Collision   {info['collision_quality']}"
    _label(row,quality,(18,376),PALETTE[i%len(PALETTE)],.5)
    holes = info.get("openings",{})
    if holes.get("measurable"):
        note = (f"Extra openings   {holes['extra']}    /    total {holes['total_fraction']:.2%} of mask"
                f"    /    largest {holes['largest_mm2']:.2f} mm^2")
        _label(row,note,(533,376),size=.48)
    if "continuity_regression" in info["visual_flags"]:
        _label(row,"Check fragmentation",(727,48),(255,175,76),.47)
    return row


def _export(source, out, row):
    video = row["video"]
    if Path(video).name!=video or "\\" in video or not video.endswith(".mp4"):
        raise ValueError("Invalid scene filename")
    stem = Path(video).stem
    data, meta = load_stage_npz(source/"scene3d"/(stem+".npz"))
    if (meta["version"]!=SCENE_VERSION or meta["video"]!=video or meta["key"]!=row["key"]
            or meta["instance_ids"]!=row["instance_ids"]
            or meta["instance_ids"]!=[o["id"] for o in meta["objects"]]
            or len(data["offsets"])!=len(meta["objects"])+1):
        raise ValueError("Stale NB2c scene or inconsistent instance order")
    items = []
    result = dict(version=VERSION,video=video,scene_key=meta["key"],scene_version=meta["version"],
                  scene_status=row["status"],support_only=meta["support_only"],world=meta["world"],
                  instance_ids=meta["instance_ids"],objects=items,units="m",
                  coordinates="local per object at ref_frame", missing_boxes=meta["missing_boxes"])
    header = np.full((55,1440,3),BG,np.uint8)
    _label(header,video,(18,33),size=.6)
    _label(header,"Local cloud    /    before and after repair    /    main coverage and deviation",(560,33))
    panels = [header]
    bundle = out/"assets"/(stem+".zip")
    tmp = bundle.with_suffix(".partial")
    with ZipFile(tmp,"w") as archive:
        for i,obj in enumerate(meta["objects"]):
            a,b = data["offsets"][i:i+2]
            try:
                comparison = {}
                mesh, info = build_asset(data,meta,i,comparison)
                panel = _row(i,data["xyz_local"][a:b],data["rgb"][a:b],mesh,info,comparison)
                if mesh is not None:
                    info["file"] = f"local_{i}.ply"
                    archive.writestr(info["file"],mesh.export(file_type="ply"))
            except Exception as exc:
                info = dict(id=obj["id"],name=obj.get("name",obj["id"]),kind="error",**unavailable(),
                            quality_flags=obj["quality_flags"],reasons=[f"{type(exc).__name__}: {exc}"[:300]])
                panel = _row(i,[],[],None,info)
            items.append(info)
            panels.append(panel)
        count = sum("file" in o for o in items)
        result["status"] = ("EMPTY" if not items else "ERROR" if all(o["kind"]=="error" for o in items)
                            else "SKIPPED" if not count else "PARTIAL" if count<len(items)
                            else "EXPORTED")
        archive.writestr("manifest.json",json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    jpg = cv2.imencode(".jpg",cv2.cvtColor(np.vstack(panels),cv2.COLOR_RGB2BGR),
                       [cv2.IMWRITE_JPEG_QUALITY,92])[1].tobytes()
    (out/"preview"/(stem+".jpg")).write_bytes(jpg)
    tmp.replace(bundle)
    return result


def run(source, out, limit=None):
    source,out = Path(source),Path(out)
    if source.name=="scene3d":
        source = source.parent
    report = json.loads((source/"scene_report.json").read_text(encoding="utf8"))
    if report["version"]!=SCENE_VERSION or not (source/"scene3d").is_dir():
        raise ValueError(f"Need NB2c {SCENE_VERSION} scene_report.json and scene3d/*.npz")
    if limit is not None and limit<1:
        raise ValueError("LIMIT must be positive")
    rows = report["clips"][:limit]
    if not rows or len({r["video"] for r in rows})!=len(rows):
        raise ValueError("Empty or duplicate scene index")
    (out/"assets").mkdir(parents=True,exist_ok=True)
    (out/"preview").mkdir(exist_ok=True)
    results = []
    with ZipFile(out/"asset_diagnostics.zip","w") as diag:
        for row in rows:
            start = time.monotonic()
            result = dict(video=row["video"],status="UPSTREAM_ERROR",error=row.get("error"))
            if "key" in row:
                try:
                    result = _export(source,out,row)
                    name = Path(row["video"]).stem+".jpg"
                    diag.write(out/"preview"/name,name)
                except Exception as exc:
                    result = dict(video=row["video"],status="ERROR",error=f"{type(exc).__name__}: {exc}"[:500])
            result["seconds"] = round(time.monotonic()-start,3)
            results.append(result)
            print(row["video"],result["status"],result["seconds"],result.get("error",""),flush=True)
        objects = [obj for r in results for obj in r.get("objects",[])]
        candidates = [o for o in objects if o.get("geometry_grade")=="mesh_candidate"]
        summary = dict(version=VERSION,scene_version=SCENE_VERSION,clips=results,
                       visual_counts=dict(Counter(o["visual_quality"] for o in objects)),
                       collision_counts=dict(Counter(o["collision_quality"] for o in objects)),
                       visual_flags=dict(Counter(f for o in objects for f in o["visual_flags"])),
                       collision_flags=dict(Counter(f for o in objects for f in o["collision_flags"])),
                       mesh_candidates=len(candidates),
                       baseline_shells=sum(o.get("baseline_result")=="rigid_shell" for o in candidates),
                       selected_methods=dict(Counter(o["selected"] for o in objects if "selected" in o)),
                       recovered_shells=sum(o["kind"]=="rigid_shell" and
                                            o.get("baseline_result")!="rigid_shell" for o in candidates),
                       counts=dict(Counter(r["status"] for r in results)),
                       kinds=dict(Counter(o["kind"] for o in objects)))
        save(out/"asset_report.json",summary)
        diag.write(out/"asset_report.json","asset_report.json")
    return summary
