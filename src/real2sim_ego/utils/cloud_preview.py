"""Small, headless diagnostics. All scene views use the same anchor instant."""
import cv2
import numpy as np

PALETTE = [(67, 221, 190), (255, 175, 76), (161, 165, 255), (245, 116, 159), (200, 221, 98)]
BG = (16, 23, 34)
WHITE = (232, 240, 248)


def _label(image, text, xy, color=WHITE, size=.52):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def _panel(xyz, rgb, width, height, angle, focus=None, shared=None):
    panel = np.full((height,width,3), BG, np.uint8)
    if not len(xyz):
        _label(panel, "No points", (20,height//2))
        return panel
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c,0,-s], [0,1,0], [s,0,c]])
    points = xyz @ rotation
    bounds = points[focus] if focus is not None and np.any(focus) else points
    if shared is not None:
        bounds = shared @ rotation
    lo, hi = np.percentile(bounds[:,:2], [.5,99.5], axis=0)
    scale = min((width-40)/max(.01, hi[0]-lo[0]), (height-36)/max(.01, hi[1]-lo[1]))*.88
    pixels = np.rint((points[:,:2]-(lo+hi)*.5)*scale+[width/2,height/2]).astype(int)
    visible = ((pixels >= 0) & (pixels < [width,height])).all(axis=1)
    ids = np.flatnonzero(visible)
    ids = ids[np.argsort(points[ids,2])[::-1]]
    for i in ids:
        cv2.circle(panel, tuple(pixels[i]), 1, rgb[i].tolist(), -1)
    return panel


def preview(frame, masks, data, meta, comparisons=None):
    comparisons = comparisons or {}
    count = len(meta["objects"])
    canvas = np.full((380+210*count+206*len(comparisons), 1110, 3), BG, np.uint8)
    anchor = meta["anchor_index"]
    _label(canvas, f"{meta['video']}    /    frame {meta['anchor_frame']}", (22,30), size=.62)
    usable = meta["camera_checks"]["usable_frames"]
    _label(canvas, f"Camera usable  {usable}/{meta['target_frames']}     "
                   f"Support candidates  {len(meta['support_planes'])}", (620,30))
    left = frame.copy()
    for i, m in enumerate(masks[:,anchor]):
        if not meta["objects"][i]["in_snapshot"]:
            continue
        if not meta["objects"][i]["in_snapshot"]:
            continue
        contours = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(left, contours, -1, PALETTE[i%len(PALETTE)], 2)
    h, w = left.shape[:2]
    scale = min(445/w,278/h)
    small = cv2.resize(left, (round(w*scale),round(h*scale)), interpolation=cv2.INTER_AREA)
    canvas[78:78+len(small), 22:22+small.shape[1]] = small
    _label(canvas, "RGB + selected masks", (22,62))
    labels = data["scene_labels"]
    colors = (data["scene_rgb"]*.35).astype(np.uint8)
    for i in range(count):
        colors[labels==i] = PALETTE[i%len(PALETTE)]
    for x, angle, title in [(475,0,"Scene / front"),(793,55,"Scene / rotated 55 deg")]:
        _label(canvas, title, (x+5,62))
        canvas[78:356,x:x+310] = _panel(data["scene_xyz"], colors, 310, 278, angle, labels>=0)
    y = 376
    for i, obj in enumerate(meta["objects"]):
        color = PALETTE[i%len(PALETTE)]
        cv2.line(canvas,(20,y),(1090,y),(51,65,80),1)
        _label(canvas, f"{obj['id']} / {obj['name'][:36]}", (22,y+36), color,.56)
        _label(canvas, f"{obj['physical_type']}    {obj['status']}    {obj['quality']}",
               (22,y+62), (255,175,76) if obj["quality_flags"] else WHITE)
        _label(canvas, f"{obj.get('reconstruction_role','object')}  /  {obj['geometry_grade']}",
               (22,y+190), color, .48)
        if obj["status"] == "NO_DEPTH":
            y += 210
            continue
        _label(canvas, f"Frame {obj['ref_frame']}    {obj['point_count']} pts    "
                       f"Used {obj['fused_views']}/{obj['aligned_views']} aligned", (22,y+88))
        dims = " x ".join(f"{d*100:.1f}" for d in obj["observed_extent_m"])
        _label(canvas, f"Visible span  {dims} cm", (22,y+114))
        surface = obj["surface"]
        support = meta["support_checks"].get(obj["id"],{}).get("confidence")
        plane = f"   Support {support:.2f}" if support is not None else ""
        _label(canvas, f"Coverage {surface['coverage']:.0%}   Largest {surface['largest_fraction']:.0%}{plane}",
               (22,y+138), size=.47)
        notes = (["off anchor"] if not obj["in_snapshot"] else []) + obj["quality_flags"]
        if obj["identity"]["excluded_frames"]:
            notes.append(f"filtered {len(obj['identity']['excluded_frames'])} frames")
        if obj["identity"]["excluded_frames"]:
            notes.append(f"filtered {len(obj['identity']['excluded_frames'])} frames")
        _label(canvas, (", ".join(notes) or obj["fusion"]["decision"])[:52], (22,y+162), color, .46)
        a, b = data["offsets"][i:i+2]
        xyz, rgb = data["xyz_local"][a:b], data["rgb"][a:b]
        for x, angle in [(475,0),(793,55)]:
            canvas[y+8:y+181,x:x+310] = _panel(xyz, rgb, 310, 173, angle)
        y += 210
        if i in comparisons:
            pair = comparisons[i]
            fusion = obj["fusion"]
            chosen = fusion["decision"]=="fused"
            shared = np.vstack((pair["single"][0],pair["candidate"][0]))
            _label(canvas, "Same angle and scale / 55 deg", (22,y+38))
            _label(canvas, "Fusion: "+fusion["decision"], (22,y+66), color)
            _label(canvas, ", ".join(fusion["reasons"])[:48], (22,y+92), size=.45)
            val = fusion["validation"]
            if val:
                _label(canvas, f"Held out: {1000*val['single_m']:.2f} -> {1000*val['fused_m']:.2f} mm",
                       (22,y+123))
            _label(canvas,f"Subsets tested: {len(fusion['attempts'])}",(22,y+150))
            for x,key,title in [(475,"single","Single"),(793,"candidate","Fused candidate")]:
                points,colors = pair[key]
                if (key=="candidate")==chosen:
                    title += " / selected"
                _label(canvas,title,(x+5,y+20),color)
                canvas[y+25:y+198,x:x+310] = _panel(points,colors,310,173,55,shared=shared)
            y += 206
    return cv2.imencode(".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes()


def ply(xyz, rgb):
    """Binary RGB PLY in the same metre coordinates as the NPZ."""
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    vertices = np.empty(len(xyz), dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    vertices["xyz"], vertices["rgb"] = xyz, rgb
    return header.encode("ascii")+vertices.tobytes()
