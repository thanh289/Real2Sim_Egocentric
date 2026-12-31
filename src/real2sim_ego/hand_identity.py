"""EgoHOS seed selection and bounded SAM2 hand recovery. No screen-side prior."""
from __future__ import annotations

import cv2
import numpy as np

SIDES = ("left", "right")


def _iou(a, b):
    intersection = np.count_nonzero(a & b)
    return intersection / max(1, np.count_nonzero(a) + np.count_nonzero(b) - intersection)


def _component(mask):
    """Remove detached fragments for prompting, penalize heavily fragmented detections."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n < 2:
        return np.zeros_like(mask, np.uint8), 0.
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(areas.argmax())
    size = int(areas[largest])
    if size < max(24, mask.size * .00022):
        return np.zeros_like(mask, np.uint8), 0.
    purity = size / float(areas.sum())
    coverage = min(1., np.sqrt(size / (.025 * mask.size)))
    return (labels == largest+1).astype(np.uint8), float(purity * coverage)


def collect_seed(t, left, right):
    masks, quality = zip(*(_component(x) for x in (left, right)))
    return t, np.packbits(np.stack(masks), axis=-1), quality


def rank_seeds(samples, target):
    """Rank a common frame when both hands are reliable, retaining alternatives."""
    times, packed, quality = map(np.asarray, zip(*samples))
    scores = np.zeros_like(quality, dtype=float)
    small = np.unpackbits(packed[:, :, ::4], axis=-1)[:, :, :, ::4]
    # Compare each detection with both labels in neighboring samples. A single
    # large wrong-label detection should not beat a consistent smaller hand.
    for i, t in enumerate(times):
        for side in range(2):
            if not quality[i, side]:
                continue
            votes = []
            for j in range(max(0,i-2), min(len(times),i+3)):
                if i == j:
                    continue
                a, b = small[i, side], small[j]
                votes.append(_iou(a,b[side]) - _iou(a,b[1-side]))
            agreement = np.mean(votes) if votes else 0.
            scores[i,side] = .52*quality[i,side] + .38*agreement + .10*target[t]
    choices = []
    paired = np.flatnonzero((scores > .15).all(1) & (quality >= .25).all(1))
    def joint(i):
        return scores[i].mean() + .5*scores[i].min()
    # Keep temporally distinct alternatives first.
    ranked = sorted(paired, key=joint, reverse=True)
    for gap in (2, 1):
        for i in ranked:
            if all(abs(i-j) >= gap for j in choices):
                choices.append(int(i))
            if len(choices) == 3:
                break
        if len(choices) == 3:
            break
    pairs = [[int(times[i])]*2 for i in choices]
    # When the hands are visible at different times still provide alternative seeds.
    ordered = [[int(times[i]) for i in np.argsort(-scores[:,s]) if scores[i,s] > 0] or [-1]
               for s in range(2)]
    for i in range(min(3, max(map(len,ordered)))):
        independent = [candidates[i % len(candidates)] for candidates in ordered]
        if independent not in pairs:
            pairs.append(independent)
    return dict(hand_sample_frames=times.astype(np.int32), hand_samples_packed=packed,
                hand_seed_scores=scores.astype(np.float32), hand_seed_pairs=np.asarray(pairs[:3], np.int32))


def seed_inputs(arrays, meta, pair):
    params, masks = dict(meta), dict(arrays)
    for s, side in enumerate(SIDES):
        t = int(pair[s])
        mask = np.zeros((meta["height"], meta["width"]), np.uint8)
        if t >= 0:
            pos = np.flatnonzero(arrays["hand_sample_frames"] == t)[0]
            mask = np.unpackbits(arrays["hand_samples_packed"][pos,s], axis=-1, count=meta["width"])
        params[side+"_init_frame_idx"] = t
        masks[side+"_hand_mask_init"] = mask
        x,y,w,h = cv2.boundingRect(mask)
        masks[side+"_hand_box_xyxy"] = np.array([x,y,max(x,x+w-1),max(y,y+h-1)],np.float32)
    return masks, params


def overlap(hands):
    left,right = hands
    inter = np.count_nonzero(left & right, axis=(1,2))
    union = np.count_nonzero(left, axis=(1,2)) + np.count_nonzero(right, axis=(1,2)) - inter
    return inter / np.maximum(1, union)


def _measure(hands, arrays, target, pair):
    iou = overlap(hands)
    duplicate = iou >= .65
    evidence = [[], []]
    for j,t in enumerate(arrays.get("hand_sample_frames", [])):
        if not target[t]:
            continue
        for s in range(2):
            if arrays["hand_seed_scores"][j,s] < .15:
                continue
            ref = np.unpackbits(arrays["hand_samples_packed"][j,s], axis=-1, count=hands[s].shape[2])
            evidence[s].append((_iou(ref,hands[s][t]),_iou(ref,hands[1-s][t])))
    agreement = [float(np.mean([x for x,y in v])) if v else 0. for v in evidence]
    swapped = [len(v) >= 2 and np.mean([y-x for x,y in v]) > .25 for v in evidence]
    visible = [int(h[target].any((1,2)).sum()) for h in hands]
    count = int(duplicate[target].sum())
    persistent = count >= max(1, min(3, int(np.ceil(.15*target.sum()))))
    missing = any(pair[s] >= 0 and (visible[s] == 0 or
                  (len(v) >= 2 and agreement[s] < .1)) for s,v in enumerate(evidence))
    score = sum(agreement) + .25*sum(visible)/target.sum() - 2*count/target.sum() - sum(swapped)
    return dict(seeds=list(map(int,pair)), score=round(float(score),4),
                median_iou=round(float(np.median(iou[target])),4), duplicate_frames=count,
                visible=visible, agreement=agreement, swap_suspected=bool(all(swapped)),
                retry=bool(persistent or missing or any(swapped)))


def recover(arrays, meta, target, propagate):
    """Try at most three seed pairs. Keep one identity on unresolved duplicate frames."""
    pairs = arrays.get("hand_seed_pairs", [[meta.get(s+"_init_frame_idx",-1) for s in SIDES]])
    attempts = []
    best = None
    for pair in pairs[:3]:
        inputs = seed_inputs(arrays, meta, pair) if "hand_seed_pairs" in arrays else (arrays, meta)
        hands = propagate(*inputs)
        metrics = _measure(hands, arrays, target, pair)
        attempts.append(metrics)
        rank = (not metrics["retry"], metrics["score"])
        if best is None or rank > best[0]:
            best = rank, hands, len(attempts)-1
        if not metrics["retry"]:
            break
    _, hands, selected = best
    decision = attempts[selected]
    if decision["swap_suspected"]:
        hands = hands[::-1]
    conflict = overlap(hands) >= .65
    removed = None
    if conflict.any():
        support = decision["agreement"][::-1] if decision["swap_suspected"] else decision["agreement"]
        # Break ties with neighboring distinct frames. Never duplicate evidence for two hands.
        strength = [support[s] + .1*float(h[~conflict].any((1,2)).sum()/len(target))
                    for s,h in enumerate(hands)]
        if abs(strength[0]-strength[1]) < .01:
            removed = "both_ambiguous"
            for h in hands:
                h[conflict] = False
        else:
            weaker = int(np.argmin(strength))
            hands[weaker][conflict] = False
            removed = SIDES[weaker]
    return hands, dict(attempts=attempts, selected=selected, suppressed=removed,
                       suppressed_frames=np.flatnonzero(conflict).tolist(),
                       target_frames=int(target.sum()), final_visible=[int(h[target].any((1,2)).sum()) for h in hands])
