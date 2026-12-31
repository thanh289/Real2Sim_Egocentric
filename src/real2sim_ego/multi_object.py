"""P6.2. Read verified NB0b hypotheses, test separate SAM tracks, retain stable scene IDs."""
from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .scene_graph import CONTACT, HANDS, select_objects, validate


class Scenes:
    """Read only indexed JSON files. No archive extraction or API access."""
    def __init__(self, path):
        self.path = Path(path)
        report = self.read("semantic_report.json")
        self.index = {r["video"]: r for r in report["clips"]}
        if len(self.index) != len(report["clips"]):
            raise ValueError("Duplicate video in semantic report")

    def read(self, name):
        if Path(name).name != name:
            raise ValueError("Invalid scene filename")
        if self.path.is_dir():
            return json.loads((self.path/name).read_bytes())
        with ZipFile(self.path) as z:
            return json.loads(z.read(name))

    def load(self, video, manifest=None):
        row = self.index.get(video.name)
        if not row or row["status"] not in ("OK", "REVIEW"):
            raise FileNotFoundError(f"No NB0b result for {video.name}")
        data = self.read(video.stem+".json")
        if (not row.get("result_id") or data.get("result_id") != row["result_id"]
                or data["manifest"]["file"] != "target_clips/"+video.name):
            raise ValueError("Stale NB0b output. Use the matching P6.1.2 or newer report.")
        if manifest is not None and data["manifest"] != manifest:
            raise ValueError("Different NB0 source or cut in targets.csv")
        data["scene"], _ = validate(data["scene"], data["frames"])
        return data


def proposals(data, indices, shape):
    """Remap only target anchors to the closest frame actually retained by NB2."""
    indices = np.asarray(indices)
    h, w = shape
    m = data["manifest"]
    a, b, n = (int(m[k]) for k in ("target_first_frame", "target_stop_frame", "output_frames"))
    stride = indices[1]-indices[0] if len(indices) > 1 else n
    if (not 0 <= a < b <= n or stride < 1 or not np.array_equal(indices, np.arange(0, n, stride))):
        raise ValueError("NB0b timeline differs from video. Check target_clips and padding.")
    target = (indices >= a) & (indices < b)
    ts = np.flatnonzero(target)
    if not len(ts):
        raise ValueError("No sampled target frame")
    graph, frames = data["scene"], data["frames"]
    sizes = {f["frame"]: (f["width"], f["height"]) for f in frames if f["target"]}
    decisions = select_objects(graph, frames)
    plans = []
    for obj in graph["objects"]:
        key = obj["id"]
        decision = decisions[key]
        previous = data.get("selection", {}).get(key, {})
        tier = decision["status"]
        if previous.get("status") == "review" and tier == "candidate":
            tier = "review"
        plan = dict(id=key, name=obj["name"], roles=obj["roles"], physical_type=obj["physical_type"],
                    tier=tier, reason=decision["reason"], prompts=[], expected=[], via=[])
        plans.append(plan)
        if tier == "context":
            continue
        for phase in graph["phases"]:
            active = {e["object_id"] for e in phase["relations"] if e["subject"] in HANDS
                      and e["confidence"] != "low" and e["verb"].strip().lower() in CONTACT}
            for edge in phase["relations"]:
                if (edge["object_id"] == key and edge["subject"] in active
                        and edge["confidence"] != "low" and edge["verb"].strip().lower() in CONTACT):
                    plan["via"].append([phase["first"], phase["last"], edge["subject"]])
                if (edge["object_id"] == key and edge["subject"] in HANDS
                        and edge["verb"].strip().lower() in CONTACT):
                    plan["expected"].append([phase["first"], phase["last"], edge["subject"]])
        for box in obj["anchors"]:
            f = box["frame"]
            if f not in sizes or not a <= f < b:
                continue
            if tier == "candidate" and previous and box not in previous["anchors"]:
                continue
            t = int(ts[np.argmin(abs(indices[ts]-f))])
            if any(p["t"] == t for p in plan["prompts"]):
                continue
            sw, sh = sizes[f]
            rect = [
                round(box["x1"]*w/sw), round(box["y1"]*h/sh),
                round(box["x2"]*w/sw), round(box["y2"]*h/sh)]
            if min(rect[2]-rect[0], rect[3]-rect[1]) >= 2:
                plan["prompts"].append(dict(t=t, source_frame=f, mapped_frame=int(indices[t]), box=rect))
    return plans, target


def sam_tracks(predictor, directory, device, shape, plans):
    """Share decoded video features, isolate each object and seed in SAM's memory."""
    import torch
    dev = torch.device(device)
    amp = torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    with torch.inference_mode(), torch.autocast("cuda", dtype=amp, enabled=dev.type == "cuda"):
        state = predictor.init_state(video_path=str(directory), offload_video_to_cpu=True)
        for plan in plans:
            for p in plan["prompts"][:2]:
                predictor.reset_state(state)
                anchor = p["t"]
                x, y, u, v = p["box"]
                pad = max(1, round(.05*min(u-x, v-y)))
                box = np.array([max(0,x-pad), max(0,y-pad), min(shape[2]-1,u+pad),
                                min(shape[1]-1,v+pad)], np.float32)
                predictor.add_new_points_or_box(state, frame_idx=anchor, obj_id=1, box=box)
                raw = np.zeros(shape, bool)
                for rev in ([False, True] if anchor else [False]):
                    for t, ids, logits in predictor.propagate_in_video(
                            state, start_frame_idx=anchor, reverse=rev):
                        raw[t] = (logits[list(ids).index(1), 0] > 0).cpu().numpy()
                yield plan, p, raw


def assess(raw, hands, plan, prompt, target, indices):
    """All evidence is image-space. A proximity signal is not proof of a 3D grasp."""
    n, h, w = raw.shape
    mask = raw & ~(hands[0] | hands[1])
    area = mask.sum((1, 2))
    visible = area >= 6
    t = prompt["t"]
    x, y, u, v = prompt["box"]
    inside = int(mask[t, y:v, x:u].sum())
    fit = inside / max(1, int(area[t]) + (u-x)*(v-y) - inside)
    leakage = 1 - area[target].sum()/max(1, raw[target].sum())
    radius = max(2, round(min(h, w)*.013))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    proximity = np.zeros((n, 2), bool)
    centers = np.full((n, 3, 2), np.nan)
    for i in np.flatnonzero(visible):
        expanded = cv2.dilate(mask[i].astype(np.uint8), kernel).astype(bool)
        for j, hand in enumerate(hands):
            proximity[i, j] = np.count_nonzero(hand[i] & expanded) >= 3
        for j, pixels in enumerate((mask[i], hands[0][i], hands[1][i])):
            mom = cv2.moments(pixels.astype(np.uint8), binaryImage=True)
            if mom["m00"]:
                centers[i,j] = [mom["m10"]/mom["m00"], mom["m01"]/mom["m00"]]
    expected = np.zeros_like(proximity)
    step = int(indices[1]-indices[0]) if n > 1 else 1
    for a, b, side in plan["expected"]:
        use = (indices >= a-step) & (indices <= b+step)
        for j, label in enumerate(("left_hand", "right_hand")):
            if side in (label, "unknown_hand"):
                expected[use, j] = True
    hits = proximity & target[:, None]
    matched = hits & expected if expected.any() else hits
    support = int(matched.any(1).sum())
    delta = np.diff(centers, axis=0)
    pairs = matched[1:] & matched[:-1]
    residual = np.linalg.norm(delta[:, 1:]-delta[:, :1], axis=2)[pairs]
    agreement = float(np.exp(-np.median(residual)/max(1, 3*radius))) if residual.size else 0.
    count = int((visible & target).sum())
    span = float(count/target.sum())
    consistency = float(support/max(1, count))
    ratio = area[1:] / np.maximum(1, area[:-1])
    jumps = int(((ratio > 5) | (ratio < .2))[visible[1:] & visible[:-1] & target[1:] & target[:-1]].sum())
    reasons = []
    if not visible[t] or fit < .06:
        reasons.append("poor_seed_fit")
    if leakage > .65:
        reasons.append("mostly_hand")
    if count < min(3, target.sum()):
        reasons.append("short_track")
    if jumps > max(1, count*.2):
        reasons.append("area_jumps")
    if support < min(2, target.sum()):
        reasons.append("no_sustained_hand_evidence")
    score = .35*fit + .25*consistency + .2*span + .2*agreement - .2*leakage
    stats = dict(score=round(float(score), 4), reasons=reasons, visible_frames=count,
                 seed_iou=round(float(fit), 4), hand_overlap=round(float(leakage), 4),
                 nearby_frames=hits.sum(0).tolist(), matched_frames=support,
                 motion_agreement=round(agreement, 4), area_jumps=jumps)
    return mask, proximity, stats


def _iou(a, b, target):
    overlap = np.count_nonzero((a & b)[target])
    return overlap/max(1, np.count_nonzero((a | b)[target]))


def evaluate(plans, tracks, hands, target, indices):
    """Keep every best hypothesis for audit, but never force a winner."""
    indices = np.asarray(indices)
    best = {}
    for plan, prompt, raw in tracks:
        key = plan["id"]
        mask, near, stats = assess(raw, hands, plan, prompt, target, indices)
        prompt.update(stats)
        old = best.get(key)
        if old:
            plan["seed_agreement"] = round(_iou(mask, old[0], target), 4)
        if not old or (not stats["reasons"], stats["score"]) > (not old[2]["reasons"], old[2]["score"]):
            best[key] = mask, near, prompt
    ranked = []
    for plan in plans:
        key = plan["id"]
        if key not in best:
            plan["status"] = "CONTEXT" if plan["tier"] == "context" else "NO_BOX"
            continue
        mask, near, prompt = best[key]
        plan["seed"] = prompt["t"]
        reasons = list(prompt["reasons"])
        if plan["tier"] == "review":
            if plan.get("seed_agreement", 0) < .4 or prompt["seed_iou"] < .15:
                reasons.append("weak_review_evidence")
            if "support" in plan["roles"] and not {"held","tool"}.intersection(plan["roles"]):
                reasons.append("possible_support")
        if plan["reason"] == "object_contact" and not plan["expected"]:
            reasons.append("indirect_only")
        plan.update(status="REVIEW" if reasons else "SUPPORTED", issues=reasons)
        if not reasons:
            ranked.append(plan)
    ranked.sort(key=lambda p: (p["tier"] == "candidate", bool({"held","tool"} & set(p["roles"])),
                               "target" in p["roles"], best[p["id"]][2]["score"]), reverse=True)
    accepted = []
    for plan in ranked:
        key = plan["id"]
        duplicate = next((k for k in accepted if _iou(best[key][0], best[k][0], target) > .7), None)
        if duplicate:
            plan.update(status="DUPLICATE", duplicate_of=duplicate)
        else:
            accepted.append(key)
    # Only direct hand-supported instances may relay evidence. A tool can touch
    # the target while its user's hand stays far away from that target.
    by_id = {p["id"]: p for p in plans}
    direct = set(accepted)
    for plan in plans:
        key = plan["id"]
        if "indirect_only" not in plan.get("issues", []):
            continue
        if set(plan["issues"]) - {"indirect_only", "no_sustained_hand_evidence"}:
            continue
        for first, last, other in plan["via"]:
            if other not in direct:
                continue
            mask, link = best[key][0], best[other][0]
            if _iou(mask, link, target) > .7:
                continue
            ts = np.flatnonzero(target & (indices >= first) & (indices <= last))
            count = sum(np.count_nonzero(mask[t] & (cv2.dilate(
                link[t].astype(np.uint8), np.ones((9,9), np.uint8)) > 0)) >= 3 for t in ts)
            if count >= 2:
                plan.update(status="SUPPORTED", issues=[], linked_to=other, linked_frames=count)
                accepted.append(key)
                break
    ids = list(best)
    primary = next((k for k in accepted if k in direct and by_id[k]["physical_type"]
                    in ("rigid", "mixed", "unknown")), None)
    shape = hands[0].shape
    packed = np.empty((len(ids), *shape[:2], (shape[2]+7)//8), np.uint8)
    proximity = np.zeros((len(ids), shape[0], 2), np.uint8)
    for i, key in enumerate(ids):
        packed[i] = np.packbits(best[key][0], axis=-1)
        proximity[i] = best[key][1]
    arrays = dict(instance_masks_packed=packed, instance_hand_near=proximity,
                  orig_frame_indices=indices, target_mask=target)
    report = dict(version="6.2", objects=plans, instance_ids=ids, supported=accepted, primary=primary)
    return arrays, report


def unpack(arrays, report, key, width):
    i = report["instance_ids"].index(key)
    return np.unpackbits(arrays["instance_masks_packed"][i], axis=-1, count=width).astype(bool)


def audit_image(path, frames, hands, arrays, report):
    """RGB contact sheet with persistent IDs. R marks tracks requiring review."""
    ids = report["instance_ids"]
    plans = {p["id"]: p for p in report["objects"]}
    valid = np.flatnonzero(arrays["target_mask"])
    selected = {plans[k]["seed"] for k in ids}
    selected.update(valid[np.linspace(0, len(valid)-1, min(6,len(valid))).round().astype(int)])
    tiles = []
    for t in sorted(selected):
        image = cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR)
        for hand, color in zip(hands, ((130,210,60), (255,150,60))):
            contours = cv2.findContours(hand[t].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(image, contours, -1, color, 1)
        for j, key in enumerate(ids):
            mask = np.unpackbits(arrays["instance_masks_packed"][j,t], axis=-1, count=image.shape[1])
            if not mask.any():
                continue
            color = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[j*47%180,190,255]]]), cv2.COLOR_HSV2BGR)[0,0])
            supported = key in report["supported"]
            if supported:
                pixels = mask.astype(bool)
                image[pixels] = .65*image[pixels]+.35*np.array(color)
            contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(image, contours, -1, color, 2 if supported else 1)
            x, y, _, _ = cv2.boundingRect(max(contours, key=cv2.contourArea))
            label = key if supported else key+"?"
            pos = (min(x,image.shape[1]-54),max(20,y-4))
            for ink, thick in [((0,0,0),4),(color,2)]:
                cv2.putText(image, label, pos, 0, .65, ink, thick, cv2.LINE_AA)
        h, w = image.shape[:2]
        tile = cv2.resize(image,(576, round(576*h/w)))
        tile = cv2.copyMakeBorder(tile,32,0,0,0,cv2.BORDER_CONSTANT)
        label = f"f{arrays['orig_frame_indices'][t]}   " + ("TARGET" if arrays["target_mask"][t] else "context")
        cv2.putText(tile,label,(8,23),0,.6,(230,230,230),1)
        tiles.append(tile)
    if len(tiles)%2:
        tiles.append(np.zeros_like(tiles[0]))
    if not cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)])):
        raise OSError("Cannot write mask audit image")
