"""Bounded, image-space SAM2 retries. The original audit is always read-only."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .config import Stage2Config
from .multi_object import assess, sam_tracks
from .utils.video import dump_frames_to_jpeg_dir, read_video_frames


def expected_hands(windows, indices, target):
    expected = np.zeros((len(indices), 2), bool)
    step = int(np.median(np.diff(indices))) if len(indices) > 1 else 1
    for start, end, hand in windows:
        active = target & (indices >= start-step) & (indices <= end+step)
        for j, side in enumerate(("left_hand", "right_hand")):
            if hand in (side, "unknown_hand"):
                expected[active, j] = True
    return expected


def _center(mask):
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    if not m["m00"]:
        return np.array([np.nan, np.nan])
    return np.array([m["m10"], m["m01"]]) / m["m00"]


def motion_pattern(packed, hands, near, target):
    """Describe 2D relative motion, not a physical grasp or world velocity."""
    h, w = hands[0].shape[1:]
    out = {}
    for j, side in enumerate(("left", "right")):
        active = target & near[:, j].astype(bool)
        ts = np.flatnonzero(active[1:] & active[:-1])
        if len(ts) < 3:
            out[side] = "insufficient"
            continue
        obj = np.full((len(target), 2), np.nan)
        hand = obj.copy()
        for t in np.flatnonzero(active):
            obj[t] = _center(np.unpackbits(packed[t], axis=-1, count=w))
            hand[t] = _center(hands[j][t])
        a, b = np.diff(obj, axis=0)[ts], np.diff(hand, axis=0)[ts]
        speeds = [np.median(np.linalg.norm(d, axis=1)) for d in (a, b, a-b)]
        ospeed, hspeed, residual = speeds
        floor = max(1., min(h, w)*.005)
        if not np.isfinite(speeds).all():
            label = "insufficient"
        elif max(ospeed, hspeed) < floor:
            label = "little_motion"
        elif ospeed < .4*hspeed and residual > .6*hspeed:
            label = "hand_moves_past"
        elif residual < .55*max(ospeed, hspeed):
            label = "co_motion"
        else:
            label = "uncertain"
        out[side] = label
    return out


def _inside(mask):
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    return list(cv2.minMaxLoc(distance)[3])


def _gap(obj, hand):
    """Closest visible object and hand pixels in this frame, in x/y order."""
    if not obj.any() or not hand.any():
        return None
    distance = cv2.distanceTransform((~hand).astype(np.uint8), cv2.DIST_L2, 3)
    gap = cv2.minMaxLoc(distance, mask=obj.astype(np.uint8))[0]
    # A flat contact edge has many equally close points. Use a central
    # observed pixel instead of whichever extremity comes first in scan order.
    y, x = np.where(obj & (distance <= gap + .5))
    mid = np.argmin((x-np.median(x))**2 + (y-np.median(y))**2)
    edge = int(x[mid]), int(y[mid])
    ys, xs = np.where(hand)
    k = np.argmin((xs-edge[0])**2 + (ys-edge[1])**2)
    return gap, edge, (int(xs[k]), int(ys[k]))


def restrict_extension(old, raw, hands, expected):
    """Keep SAM predictions only along plausible paths to an expected hand.

    Never fill a missing pixel, erase a hole in the candidate or trim the
    original region. Leave hand pixels for assess() to measure leakage.
    """
    clipped = raw.copy()
    h, w = old.shape[1:]
    valid = np.flatnonzero(expected.any(axis=1))
    for t in range(len(old)):
        if not (raw[t] & ~old[t]).any():
            continue
        allowed = np.zeros((h, w), np.uint8)
        # For padding, continue following the nearest phase's hand. These
        # frames still cannot contribute to any acceptance metric.
        when = t
        if not expected[t].any() and len(valid):
            when = valid[np.argmin(abs(valid-t))]
        for j in np.flatnonzero(expected[when]):
            pair = _gap(old[t], hands[j][t])
            if pair is None or pair[0] > .22*min(h, w):
                continue
            gap, edge, point = pair
            _, _, bw, bh = cv2.boundingRect(old[t].astype(np.uint8))
            radius = max(3, round(min(.065*min(h, w), max(.23*min(bw, bh), .30*gap))))
            cv2.line(allowed, edge, point, 1, 2*radius)
        clipped[t] &= old[t] | allowed.astype(bool) | hands[0][t] | hands[1][t]
    return clipped


def boundary_evidence(frames, old, candidate, target, others, tool):
    """Estimate support from image edges and count plausible thin crossings.

    This is a conservative 2D occlusion heuristic, not a depth ordering.
    Count only new contours away from the old perimeter. Large blobs over
    another instance never qualify simply because its outline is sharp.
    """
    supported = boundary = crossings = 0
    kernel = np.ones((3, 3), np.uint8)
    for t in np.flatnonzero(target):
        added = candidate[t] & ~old[t]
        if not added.any():
            continue
        x, y, w, h = cv2.boundingRect(added.astype(np.uint8))
        roi = np.s_[max(0, y-5):y+h+5, max(0, x-5):x+w+5]
        mask = candidate[t][roi].astype(np.uint8)
        orig = old[t][roi].astype(np.uint8)
        gray = cv2.cvtColor(frames[t][roi], cv2.COLOR_RGB2GRAY)
        edges = cv2.dilate(cv2.Canny(gray, 35, 100), kernel).astype(bool)
        outline = (mask > cv2.erode(mask, kernel)) & (cv2.dilate(orig, kernel) == 0)
        supported += int((outline & edges).sum())
        boundary += int(outline.sum())
        if not tool:
            continue
        # Require an elongated addition, not just an elongated original tool.
        overlap = added[roi] & others[t][roi]
        if not overlap.any():
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(added[roi].astype(np.uint8))
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 8:
                continue
            part = labels == i
            short, long = sorted(cv2.minAreaRect(cv2.findNonZero(part.astype(np.uint8)))[1])
            if long < 4*max(1, short) or short > .035*min(added.shape):
                continue
            border = outline & part
            if border.sum() >= 6 and (border & edges).sum() >= .55*border.sum():
                crossings += int((part & overlap).sum())
    return dict(edge_support=round(supported/max(1, boundary), 4),
                boundary_pixels=boundary, possible_occlusion_pixels=crossings)


def prompts_for(mask, hands, expected, limit):
    """Expand toward the expected hand only. Do not draw a synthetic connector."""
    _, h, w = mask.shape
    options = []
    for j in range(2):
        times = np.flatnonzero(expected[:, j])
        # Bound seed search as well as SAM propagation.
        for t in times[np.linspace(0, len(times)-1, min(12, len(times))).astype(int)]:
            obj, hand = mask[t], hands[j][t]
            if obj.sum() < 6 or hand.sum() < 6:
                continue
            gap, edge, (xh, yh) = _gap(obj, hand)
            if gap > .22*min(h, w):
                continue
            x, y, bw, bh = cv2.boundingRect(obj.astype(np.uint8))
            margin = max(3, round(.12*max(bw, bh)))
            box = [max(0, min(x, xh)-margin), max(0, min(y, yh)-margin),
                   min(w, max(x+bw, xh)+margin), min(h, max(y+bh, yh)+margin)]
            options.append(dict(t=int(t), box=box, points=[_inside(obj), _inside(hand)],
                                labels=[1, 0], side=j, gap=round(gap, 2), edge=edge,
                                hand_point=[xh, yh], area=int(obj.sum())))
    if not options:
        return []
    first = max(options, key=lambda p: (p["area"], -p["gap"]))
    seeds = [first]
    if limit > 1:
        other = [p for p in options if p["t"] != first["t"] and p["area"] >= .5*first["area"]]
        if other:
            second = max(other, key=lambda p: abs(p["t"]-first["t"]))
            # Test a point in the gap only as an alternate prompt. SAM must
            # propagate coherent new pixels over multiple target frames.
            if second["gap"] > .02*min(h, w):
                mid = [round((a+b)/2) for a, b in zip(second["edge"], second["hand_point"])]
                if not any(hand[second["t"], mid[1], mid[0]] for hand in hands):
                    second["points"].append(mid)
                    second["labels"].append(1)
            seeds.append(second)
    return seeds


def _attached_fraction(old, candidate, target):
    """Count extensions belonging to a component that also contains original pixels."""
    attached = total = 0
    for t in np.flatnonzero(target):
        new = candidate[t] & ~old[t]
        if not new.any():
            continue
        _, labels = cv2.connectedComponents(candidate[t].astype(np.uint8))
        original = labels[candidate[t] & old[t]]
        anchors = np.flatnonzero(np.bincount(original) >= 3)
        attached += int(np.isin(labels[new], anchors).sum())
        total += int(new.sum())
    return attached / max(1, total)


def compare(old, candidate, before, after, target, others, visual=None):
    """Require measurable improvement, original identity and bounded growth."""
    def count(x):
        return int(np.count_nonzero(x[target]))

    base = max(1, count(old))
    retention = count(old & candidate)/base
    growth = count(candidate)/base
    added = candidate & ~old
    added_count = count(added)
    overlap = count(added & others)
    contamination = overlap/max(1, added_count)
    crossings = (visual or {}).get("possible_occlusion_pixels", 0)
    unexplained = max(0, overlap-crossings)/max(1, added_count)
    attached = _attached_fraction(old, candidate, target)
    gain = after["matched_frames"] - before["matched_frames"]
    temporal_gain = after["temporal_iou"] - before["temporal_iou"]
    limits = []
    if retention < .80 or not .85 <= growth <= 1.7:
        limits.append("identity_or_size_change")
    if unexplained > .25:
        limits.append("overlaps_other_object")
    if crossings and contamination > .25 and (after["motion_agreement"] < .55
                                              or after["matched_pairs"] < 2):
        limits.append("weak_occlusion_evidence")
    if attached < .7:
        limits.append("disconnected_extension")
    if after["hand_overlap"] > .2 or after["reasons"] or after["area_jumps"] > before["area_jumps"]:
        limits.append("unreliable_track")
    if after["visible_frames"] < .85*before["visible_frames"] or temporal_gain < -.10:
        limits.append("lost_continuity")
    if after["matched_frames"] < 2 or after["matched_pairs"] < 1 or gain < 0:
        limits.append("weak_interaction")
    if gain < 2 and not (temporal_gain >= .08 and growth >= 1.03):
        limits.append("no_clear_gain")
    if added_count < max(6, base*.005):
        limits.append("negligible_extension")
    return dict(retention=round(retention, 4), area_ratio=round(growth, 4),
                added_overlap=round(contamination, 4), unexplained_overlap=round(unexplained, 4),
                attached=round(attached, 4), contact_gain=gain,
                temporal_gain=round(temporal_gain, 4), reasons=limits)


def preview(frames, old, candidate, hands, prompt, indices, target, accepted):
    rows = []
    ts = np.flatnonzero(target)
    changes = np.count_nonzero(candidate & ~old, axis=(1, 2))
    times = sorted({prompt["t"], *ts[np.argsort(changes[ts])[-2:]].tolist()})
    for t in times:
        pair = []
        for mask, title, color in ((old, "NB2", (0, 170, 255)),
                                   (candidate, "ACCEPT" if accepted else "REJECT", (220, 220, 0))):
            img = cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR)
            for region, c in [(hands[prompt["side"]][t], (180, 60, 220)), (mask[t], color)]:
                contours = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_SIMPLE)[0]
                cv2.drawContours(img, contours, -1, c, 2)
            cv2.putText(img, f"{title} f{indices[t]}", (8, 26), 0, .7, (255, 255, 255), 2)
            pair.append(img)
        rows.append(np.hstack(pair))
    return cv2.imencode(".jpg", np.vstack(rows))[1].tobytes()


class RepairEngine:
    """One model per batch, one video state per flagged clip, at most two seeds per track."""
    def __init__(self, videos, attempts=2, device="cuda:0", predictor=None, diagnostics=None):
        if attempts not in (1, 2):
            raise ValueError("Use one or two attempts per track")
        self.videos, self.attempts = Path(videos), attempts
        self.device, self.predictor = device, predictor
        self.diagnostics = diagnostics

    def __call__(self, meta, tracks, masks, near, hands, indices, target):
        queue = []
        for track in tracks:
            if track["decision"] != "REPAIR" and not track.get("optional_repair"):
                continue
            trigger = track.get("optional_repair", track["reason"])
            log = track["repair"] = dict(status="NO_SEED", trigger=trigger, attempts=[])
            if hands is None:
                log["status"] = "NO_HAND_MASKS"
                continue
            i = track["source_index"]
            windows = track["evidence"]["expected"]
            expected = expected_hands(windows, indices, target)
            old = np.unpackbits(masks[i], axis=-1, count=meta["width"]).astype(bool)
            seeds = prompts_for(old, hands, expected, self.attempts)
            if seeds:
                obj = next(o for o in meta["objects"] if o["id"] == track["object_id"])
                queue.append(dict(id=track["source_id"], expected=windows, prompts=seeds,
                                  tool="tool" in obj["roles"],
                                  track=track, old=old))
        if not queue:
            return
        try:
            self._run(meta, queue, tracks, masks, near, hands, indices, target)
        except (RuntimeError, OSError, ValueError, ImportError, cv2.error) as exc:
            for plan in queue:
                log = plan["track"]["repair"]
                if log["status"] != "ACCEPTED":
                    log.update(status="ERROR", error=f"{type(exc).__name__}: {str(exc)[:180]}")
            print("Repair failed", meta["video"], type(exc).__name__, str(exc)[:180])

    def _run(self, meta, queue, tracks, masks, near, hands, indices, target):
        video = self.videos / meta["video"]
        h, w = meta["height"], meta["width"]
        frames, fps, sampled = read_video_frames(video, target_fps=meta["fps"], max_long_side=max(h, w))
        if (not np.array_equal(sampled, indices) or frames.shape[1:3] != (h, w)
                or abs(fps-meta["fps"]) > .1):
            raise ValueError("NB0/NB2 timeline or resolution mismatch")
        if self.predictor is None:
            from sam2.sam2_video_predictor import SAM2VideoPredictor
            self.predictor = SAM2VideoPredictor.from_pretrained(
                Stage2Config().sam2_model_id, device=self.device).to(self.device).eval()
        occupied = np.zeros_like(hands[0])
        for track in tracks:
            if track["decision"] == "KEEP":
                occupied |= np.unpackbits(masks[track["source_index"]], axis=-1, count=w).astype(bool)
        with TemporaryDirectory() as tmp:
            dump_frames_to_jpeg_dir(frames, tmp)
            with closing(sam_tracks(self.predictor, tmp, self.device, hands[0].shape, queue)) as stream:
                for plan, seed, raw in stream:
                    track = plan["track"]
                    log = track["repair"]
                    old = plan["old"]
                    proposal = raw
                    if log["trigger"] == "check_contact_gap" or track["evidence"]["matched_frames"] < 2:
                        expected = expected_hands(plan["expected"], indices, target)
                        proposal = restrict_extension(old, raw, hands, expected)
                    candidate, proximity, stats = assess(proposal, hands, plan, seed, target, indices)
                    visual = boundary_evidence(frames, old, candidate, target, occupied, plan["tool"])
                    trimmed = int((raw & ~proposal)[target].sum())
                    visual["trimmed_pixels"] = trimmed
                    comparison = compare(old, candidate, track["evidence"], stats, target, occupied, visual)
                    if trimmed > int(old[target].sum()):
                        comparison["reasons"].append("excessive_background_growth")
                    attempt = dict(prompt=seed, metrics=stats, comparison=comparison, visual=visual)
                    log["attempts"].append(attempt)
                    ok = not comparison["reasons"]
                    if self.diagnostics is not None:
                        name = f"{video.stem}_{track['source_index']}_{seed['t']}.jpg"
                        self.diagnostics.writestr(name, preview(frames, old, candidate, hands,
                                                               seed, indices, target, ok))
                        attempt["preview"] = name
                    if ok:
                        rank = (comparison["contact_gain"], visual["edge_support"], comparison["temporal_gain"],
                                comparison["retention"])
                        if "best" not in plan or rank > plan["best"][0]:
                            plan["best"] = (rank, candidate, proximity, stats, seed["t"])
                    if seed is not plan["prompts"][-1]:
                        continue
                    if "best" not in plan:
                        log["status"] = "REJECTED"
                        continue
                    _, new, hits, stats, t = plan.pop("best")
                    i = track["source_index"]
                    masks[i] = np.packbits(new, axis=-1)
                    near[i] = hits
                    occupied |= new
                    ev = track["evidence"]
                    log.update(status="ACCEPTED", selected_seed=t, before=ev.copy())
                    consistent = hits & expected_hands(plan["expected"], indices, target)
                    ev.update(stats, interaction="hand_near",
                              relative_motion=motion_pattern(masks[i], hands, hits, target),
                              near_frames=dict(zip(("left", "right"), stats["nearby_frames"])),
                              consistent_frames=dict(zip(("left", "right"), consistent.sum(0).tolist())))
                    track.update(decision="KEEP", reason="repaired")
