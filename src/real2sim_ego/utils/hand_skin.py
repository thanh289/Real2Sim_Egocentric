"""Visual MANO surfaces. Physics and contact metrics always use the original geoms."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from .grasp import PALM


def fit_surface(vertices, raw, fitted):
    """Transfer palm motion exactly, then blend residual finger corrections.

    Shared weights across time prevent vertices jumping between fingers when
    they touch. MANO pose and shape come from the observed mesh each frame.
    """
    src = raw - raw[:, :1]
    dst = fitted - fitted[:, :1]
    u, _, vt = np.linalg.svd(src[:, PALM].transpose(0, 2, 1) @ dst[:, PALM])
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
    rot = u @ vt
    residual = dst - src @ rot
    # Estimate attachment from a bounded sample, including open-hand frames.
    sample = np.linspace(0, len(raw)-1, min(24, len(raw)), dtype=int)
    diff = vertices[sample, :, None] - raw[sample, None]
    dist2 = np.median(np.sum(diff*diff, axis=-1), axis=0)
    weights = (dist2 + .004**2)**-2
    weights /= weights.sum(axis=1, keepdims=True)
    return (vertices - raw[:, :1]) @ rot + fitted[:, :1] + weights @ residual


def skin_arrays(stage3, side, fitted):
    """Export wrist-relative coordinates in metres. Older archives may lack faces."""
    verts = np.asarray(stage3[side+"_verts_world"], dtype=np.float32)
    raw = np.asarray(stage3[side+"_joints_world"], dtype=np.float32)
    faces = np.asarray(stage3.get("faces_"+side, []), dtype=np.int32)
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or verts.ndim != 3:
        return {}
    faces = faces[(faces.min(1) >= 0) & (faces.max(1) < verts.shape[1])]
    faces = faces[(np.diff(np.sort(faces, axis=1), axis=1) > 0).all(1)]
    if not len(faces):
        return {}
    _, ids = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[ids]
    valid = stage3[side+"_valid"].astype(bool).copy()
    valid &= np.isfinite(verts).all((1,2)) & np.isfinite(raw).all((1,2))
    valid &= np.isfinite(fitted).all((1,2)) & (np.ptp(verts, axis=1).max(1) > .01)
    if not valid.any():
        return {}
    local = np.zeros_like(verts)
    local[valid] = fit_surface(verts[valid], raw[valid], fitted[valid]) - fitted[valid, :1]
    # HaWoR may supply either hand's face winding first. Orient relative to wrist.
    a,b,c = local[np.flatnonzero(valid)[0]][faces].transpose(1,0,2)
    if np.sum(a*np.cross(b,c)) < 0:
        faces = faces[:, [0,2,1]]
    return {side+"_skin_local": local.astype(np.float16), side+"_skin_faces": faces,
            side+"_skin_valid": valid}


def visual_model(path, arrays, style="skin"):
    """Compile visual skins in memory only. scene.xml remains usable standalone."""
    import mujoco
    path = Path(path)
    if style == "skeleton":
        return mujoco.MjModel.from_xml_path(str(path))
    root = ET.parse(path).getroot()
    for mesh in root.findall("./asset/mesh[@file]"):
        mesh.set("file", str((path.parent / mesh.get("file")).resolve()))
    surfaces = ET.SubElement(root, "deformable")
    for side in ("left","right"):
        valid = arrays.get(side+"_skin_valid")
        if valid is None or not valid.any():
            if arrays[side+"_valid"].any():
                print(f"[HandSkin] {side}: no MANO surface, using skeleton")
            continue
        local = arrays[side+"_skin_local"][np.flatnonzero(valid)[0]]
        faces = arrays[side+"_skin_faces"]
        skin = ET.SubElement(surfaces, "skin", name=side+"_mano", rgba="0.74 0.425 0.285 1",
                             vertex=" ".join(map(str,local.astype(np.float32).ravel())),
                             face=" ".join(map(str,faces.ravel())))
        ET.SubElement(skin, "bone", body=side+"_joint_00", bindpos="0 0 0",
                      bindquat="1 0 0 0", vertid=" ".join(map(str,range(len(local)))),
                      vertweight=" ".join(["1"]*len(local)))
    if len(surfaces):
        try:
            model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
            print("[HandSkin] MANO:", ", ".join(s.get("name") for s in surfaces))
            return model
        except ValueError as exc:
            print(f"[HandSkin] Skin compilation failed, using skeleton: {exc}")
    return mujoco.MjModel.from_xml_path(str(path))


def update_surface(model, arrays, t):
    """MuJoCo recomputes normals and occlusion for each updated surface."""
    for i in range(model.nskin):
        side = model.skin(i).name.removesuffix("_mano")
        if side not in ("left", "right") or side+"_skin_valid" not in arrays:
            continue
        visible = bool(arrays[side+"_skin_valid"][t] and arrays[side+"_valid"][t])
        model.skin_rgba[i,3] = float(visible)
        for kind, count in (("j",21), ("b",23)):
            for j in range(count):
                geom = model.geom(f"{side}_{kind}geom_{j:02d}")
                geom.rgba[3] = float(not visible)
        if visible:
            start = model.skin_vertadr[i]
            model.skin_vert.reshape(-1,3)[start:start+model.skin_vertnum[i]] = arrays[side+"_skin_local"][t]
