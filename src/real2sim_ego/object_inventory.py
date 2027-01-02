"""P6.2.5. Select active objects, transfer endpoints and evidenced interaction supports."""
from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from .mask_verification import audits, confirmed_transfers, plan
from .semantics import save
from .mask_repair import expected_hands, motion_pattern

VERSION = "6.2.5"


def read_report(source):
    path = Path(source)
    if path.is_dir():
        path /= "verification_report.json"
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            names = [n for n in z.namelist() if Path(n).name == "verification_report.json"]
            if len(names) != 1:
                raise ValueError("Expected one verification_report.json in ZIP")
            return json.loads(z.read(names[0]))
    return json.loads(path.read_text(encoding="utf8"))


def _verified(meta, row):
    """Bind each verdict to its original mask, including nonconsecutive M labels."""
    candidates, inventory, flagged = plan(meta)
    if (row["video"] != meta["video"] or row["semantic_result_id"] != meta["semantic_result_id"]
            or row["inventory"] != inventory or row["candidates"] != candidates):
        raise ValueError("NB2 and verification metadata disagree")
    if row["status"] == "SKIPPED" and not flagged:
        return {}, {}, inventory
    if row["status"] == "NO_MASK" and not candidates:
        return {}, {}, inventory
    if row["status"] not in ("OK", "NO_VISIBLE_MASK"):
        raise ValueError("Unusable verification status " + row["status"])
    answers, duplicates = {}, {}
    for label, alias in row.get("redundant_reviews", {}).items():
        key, other = candidates[label], candidates[alias["representative"]]
        if key in meta["supported"] or other not in meta["supported"]:
            raise ValueError("Invalid duplicate reference")
        duplicates[key] = other
    seen = row.get("visible_frames", {})
    for answer in row.get("results", []):
        label = answer["mask_id"]
        key = candidates[label]
        obj = answer["object_id"]
        if (key != answer["source_id"] or key in answers or key in duplicates
                or answer["evidence_frame"] not in seen[label]
                or answer.get("transfer_role", "none") not in ("none", "source", "destination", "endpoint")
                or answer["confidence"] not in ("high", "medium", "low")
                or answer["verdict"] not in ("match", "partial", "wrong", "uncertain")
                or (obj not in inventory if answer["verdict"] in ("match", "partial") else obj != "")):
            raise ValueError("Invalid mask verification mapping")
        answers[key] = answer
    if len(seen) != len(answers):
        raise ValueError("Incomplete verification results")
    return answers, duplicates, inventory


def _evidence(track, obj, near, indices, target):
    """Re-evaluate proximity using the *destination* object's time and hand."""
    prompt = next(p for p in track["prompts"] if p["t"] == track["seed"])
    stats = {k: prompt[k] for k in ("visible_frames", "temporal_iou", "matched_pairs",
                                    "motion_agreement", "area_jumps", "hand_overlap", "seed_iou")}
    expected = expected_hands(obj["expected"], indices, target)
    hits = near.astype(bool) & target[:, None]
    matched = hits & expected if obj["expected"] else hits
    pairs = (matched[1:] & matched[:-1]).any(axis=1)
    relation = ("linked" if track.get("linked_to") else
                "hand_near" if matched.any(axis=1).sum() >= 2 else "unconfirmed")
    return dict(**stats, seed_agreement=track.get("seed_agreement"), interaction=relation,
                near_frames=dict(zip(("left", "right"), hits.sum(0).tolist())),
                consistent_frames=dict(zip(("left", "right"), matched.sum(0).tolist())),
                expected=obj["expected"], matched_frames=int(matched.any(axis=1).sum()),
                expected_pairs=int(pairs.sum()), expected_frames=int(expected.any(axis=1).sum()),
                linked_to=track.get("linked_to"), linked_frames=track.get("linked_frames", 0))


def _transfer_role(obj, answer, directed=()):
    if answer and answer["mask_id"] in directed:
        return answer["transfer_role"]
    if set(obj["roles"]) & {"source", "destination"}:
        return "endpoint"
    if (answer and answer["verdict"] == "match" and answer["confidence"] == "high"
            and answer.get("transfer_role", "none") != "none"):
        return "endpoint"
    return "none"


def _classify(track, obj, answer, ev, skipped):
    # Independent gates: identity, completeness, interaction and track quality.
    verdict = answer["verdict"] if answer else None
    confidence = answer["confidence"] if answer else None
    if verdict == "wrong":
        return ("REJECT" if confidence == "high" else "REVIEW"), "identity_disputed"
    if obj is None:
        return "REVIEW", "unknown_identity"
    if not skipped and (not answer or verdict == "uncertain" or confidence == "low"):
        return "REVIEW", "insufficient_verification"
    if track["id"] != obj["id"] and confidence != "high":
        return "REVIEW", "weak_reassignment"
    if track["id"] != obj["id"] and track["reason"] not in ("motion", "egohos"):
        return "REVIEW", "conflicting_identities"
    roles = set(obj["roles"])
    endpoint = ev["transfer_role"] != "none"
    if not endpoint and (("support" in roles and not roles & {"held", "tool"})
                         or not roles & {"target", "tool", "held"}):
        return "CONTEXT", "support_or_incidental"
    issues = set(track["issues"])
    if issues & {"mostly_hand", "short_track", "poor_seed_fit", "area_jumps"}:
        return "REVIEW", "unreliable_track"
    if verdict == "partial" or (answer and answer.get("missing_parts", "").strip()):
        return "REPAIR", "incomplete_mask"
    if endpoint and verdict == "match":
        # Transfer evidence is independent of a hand grasp. Require a real track.
        confirmed = (answer.get("transfer_role", "none") != "none"
                     and roles & {"source", "destination"})
        if (ev["temporal_iou"] >= .4 and not ev["area_jumps"] and ev["hand_overlap"] < .3
                and ev["seed_iou"] >= .15 and (confidence == "high" or confirmed)):
            return "KEEP", "transfer_endpoint"
        if not ev["expected"]:
            return "REVIEW", "weak_transfer_evidence"
    if ev["matched_frames"] < 2 and not (ev["linked_to"] and ev["linked_frames"] >= 2):
        if ev["expected"] and track["id"] == obj["id"] and verdict == "match":
            return "REPAIR", "check_contact_gap"
        return "REVIEW", "insufficient_interaction"
    if ("tool" in roles and "weak_review_evidence" in issues and verdict == "match"
            and ev["temporal_iou"] < .45 and ev["expected"]):
        return "REPAIR", "fragmented_tool"
    if ev["interaction"] == "hand_moves_past" and roles == {"held"}:
        return "REVIEW", "hold_not_corroborated"
    # Motion is corroboration, never a requirement for a stationary hold.
    stable = ev["temporal_iou"] >= .25 or (ev["seed_agreement"] or 0) >= .5
    follows = ev["matched_pairs"] >= 2 and ev["motion_agreement"] >= .55
    if not (stable or follows):
        return "REVIEW", "unstable_track"
    if track["status"] == "REVIEW":
        # Only a weak seed may be rescued. Preserve all other NB2 objections.
        if (confidence != "high" or issues != {"weak_review_evidence"}
                or not (stable and follows) or ev["matched_frames"] < 4 or ev["hand_overlap"] > .3):
            return "REVIEW", "weak_nb2_evidence"
        return "KEEP", "corroborated_review"
    if skipped:
        return "KEEP", "nb2_clean_unverified"
    return "KEEP", "reidentified" if track["id"] != obj["id"] else "corroborated"


def _filter_overlap(tracks, masks, target):
    """Recheck rescued proposals that bypassed NB2's SUPPORTED-only deduplication."""
    accepted = []
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1, dtype=np.uint8)
    for t in sorted(tracks, key=lambda item: (item["reason"] == "interaction_support",
                                               item["nb2_status"] != "SUPPORTED")):
        if t["decision"] != "KEEP":
            continue
        a = masks[t["source_index"]]
        for prior in accepted:
            b = masks[prior["source_index"]]
            intersection = int(bits[a & b].sum(axis=(1, 2))[target].sum())
            union = int(bits[a | b].sum(axis=(1, 2))[target].sum())
            if intersection > .7 * union:
                t.update(decision="DUPLICATE", reason="overlapping_track",
                         duplicate_of=prior["source_id"])
                break
        else:
            accepted.append(t)


def _support_partner(obj, track, direct, masks, target, indices, width):
    """Check declared contact with a retained actor in the corresponding phase."""
    for first, last, partner in obj.get("via", []):
        other = direct.get(partner)
        if other is None:
            continue
        count = 0
        for t in np.flatnonzero(target & (indices>=first) & (indices<=last)):
            a,b = np.unpackbits(masks[[track["source_index"],other["source_index"]],t],
                                axis=-1,count=width)
            # Duplicate masks do not corroborate one another.
            if not a.any() or not b.any() or (a & b).sum() > .5*min(a.sum(),b.sum()):
                continue
            radius = max(2,round(min(a.shape)*.01))
            expanded = cv2.dilate(b,np.ones((2*radius+1,)*2,np.uint8))
            count += int(np.count_nonzero(a & expanded) >= 3)
        if count >= 2:
            return other["source_id"], count
    return None, 0


def _keep_supports(tracks, plans, masks, target, indices, width):
    """A work surface can be stationary. Require independent identity and interaction evidence."""
    direct = {t["object_id"]:t for t in tracks if t["decision"]=="KEEP"
              and t["evidence"]["interaction"]=="hand_near"
              and not t["evidence"]["linked_to"]}
    for t in tracks:
        if t["reason"] != "support_or_incidental":
            continue
        obj = plans[t["object_id"]]
        roles = set(obj["roles"])
        if "support" not in roles or roles & {"environment","held","tool"}:
            continue
        ev, answer = t["evidence"], t["verification"]
        if (not answer or answer["verdict"]!="match" or answer.get("missing_parts","").strip()
                or answer["confidence"] not in ("medium","high")):
            continue
        # An anonymous proposal requires a high-confidence identity and an
        # independent semantic localization (including a suppressed duplicate).
        if t["source_id"] != obj["id"]:
            if answer["confidence"]!="high":
                continue
            agreement = 0.
            for prompt in obj["prompts"]:
                at = prompt["t"]
                if not target[at]:
                    continue
                x,y,u,v = prompt["box"]
                pixels = np.unpackbits(masks[t["source_index"],at],axis=-1,count=width)
                inside = int(pixels[y:v,x:u].sum())
                union = int(pixels.sum())+(u-x)*(v-y)-inside
                agreement = max(agreement, inside/max(1,union))
            ev["semantic_box_iou"] = agreement
            if agreement < .15:
                continue
        permitted = {"possible_support","weak_review_evidence","indirect_only","no_sustained_hand_evidence"}
        if (set(t["issues"])-permitted or ev["visible_frames"]<3 or ev["temporal_iou"]<.4
                or ev["area_jumps"] or ev["hand_overlap"]>=.3 or ev["seed_iou"]<.15):
            t.update(decision="REVIEW",reason="unreliable_support")
            continue
        # Support-specific contact need not follow the user's hand. Ignore
        # generic proximity outside the predicted hand/time windows.
        contact = (ev["expected_frames"]>0 and ev["expected_pairs"]>=1
                   and ev["matched_frames"]>=max(2,.20*ev["expected_frames"]))
        endpoint = answer.get("transfer_role","none")!="none" and "target" in roles
        if answer["confidence"]=="medium" and not (
                endpoint or (ev["seed_agreement"] or 0)>=.5 or ev["expected_pairs"]>=3):
            continue
        partner, count = _support_partner(obj,t,direct,masks,target,indices,width)
        if partner:
            ev.update(linked_to=partner,linked_frames=count, support_basis="object_contact")
        elif contact and ("target" in roles or obj["reason"]=="possible_support"):
            ev.update(support_basis="phase_contact")
        elif endpoint and max(ev["near_frames"].values())>=max(3,.2*ev["visible_frames"]):
            ev.update(support_basis="endpoint_proximity")
        else:
            continue
        ev["interaction"] = "interaction_support"
        t.update(decision="KEEP",reason="interaction_support")


def fuse(meta, arrays, row, repair=None):
    answers, duplicates, inventory = _verified(meta, row)
    events = confirmed_transfers(row.get("transfers", []), answers.values(),
                                 row.get("visible_frames", {}), inventory)
    directed = {e[k] for e in events for k in ("source_mask", "destination_mask")}
    plans = {p["id"]: p for p in meta["objects"]}
    indices, target = arrays["orig_frame_indices"], arrays["target_mask"].astype(bool)
    ids = meta["instance_ids"]
    masks, near = arrays["instance_masks_packed"], arrays["instance_hand_near"]
    if (len(set(ids)) != len(ids) or target.shape != indices.shape or not target.any()
            or near.shape != (len(ids), len(indices), 2)
            or masks.shape != (len(ids), len(indices), meta["height"], (meta["width"]+7)//8)):
        raise ValueError("Invalid audit dimensions")
    hands = None
    if "left_masks_packed" in arrays and "right_masks_packed" in arrays:
        hands = tuple(np.unpackbits(arrays[k+"_masks_packed"], axis=-1, count=meta["width"]).astype(bool)
                      for k in ("left", "right"))
    tracks = []
    for i, key in enumerate(ids):
        track = plans[key]
        duplicate = duplicates.get(key, track.get("duplicate_of"))
        result = dict(source_id=key, source_index=i, nb2_status=track["status"],
                      issues=track["issues"], object_id=None)
        tracks.append(result)
        if duplicate:
            result.update(decision="DUPLICATE", reason="overlapping_track", duplicate_of=duplicate)
            continue
        answer = answers.get(key)
        obj_id = (answer or {}).get("object_id") or (key if key in inventory else None)
        obj = plans.get(obj_id)
        ev = _evidence(track, obj or track, near[i], indices, target)
        ev["transfer_role"] = _transfer_role(obj, answer, directed) if obj else "none"
        if hands is not None:
            ev["relative_motion"] = motion_pattern(masks[i], hands, near[i], target)
            observed = {ev["relative_motion"][side] for side, count in ev["consistent_frames"].items()
                        if count >= 2}
            if observed == {"hand_moves_past"} and not ev["linked_to"]:
                ev["interaction"] = "hand_moves_past"
        decision, reason = _classify(track, obj, answer, ev, row["status"] == "SKIPPED")
        if reason == "transfer_endpoint":
            ev["interaction"] = "transfer"
            if ev["expected"] and ev["matched_frames"] < 2 and {"held", "tool"} & set(obj["roles"]):
                result["optional_repair"] = "check_contact_gap"
        result.update(object_id=obj_id, verification=answer, evidence=ev,
                      decision=decision, reason=reason)

    if repair is not None and any(t["decision"] == "REPAIR" or t.get("optional_repair") for t in tracks):
        masks, near = masks.copy(), near.copy()
        repair(meta, tracks, masks, near, hands, indices, target)

    _keep_supports(tracks, plans, masks, target, indices, meta["width"])
    # Do not assign the same semantic instance to two different 3D inputs.
    claims = Counter(t["object_id"] for t in tracks if t["decision"] == "KEEP")
    for t in tracks:
        if t["decision"] == "KEEP" and claims[t["object_id"]] > 1:
            t.update(decision="REVIEW", reason="ambiguous_instance")
    _filter_overlap(tracks, masks, target)
    direct = {t["source_id"] for t in tracks
              if t["decision"] == "KEEP" and not t["evidence"]["linked_to"]
              and t["reason"] != "interaction_support"}
    for t in tracks:
        if t["decision"] == "KEEP" and t["evidence"]["linked_to"] not in direct | {None}:
            t.update(decision="REVIEW", reason="missing_interaction_partner")

    kept = [t for t in tracks if t["decision"] == "KEEP"]
    selected = [t["source_index"] for t in kept]
    objects = [dict(id=t["object_id"], **inventory[t["object_id"]], source_id=t["source_id"],
                    reconstruction_role=("interaction_support" if t["reason"]=="interaction_support" else
                                         "transfer_endpoint" if t["reason"]=="transfer_endpoint" else "active"),
                    support_basis=t["evidence"].get("support_basis"),
                    mask_index=i, reason=t["reason"], interaction=t["evidence"]["interaction"],
                    transfer_role=t["evidence"]["transfer_role"],
                    consistent_frames=t["evidence"]["consistent_frames"]) for i, t in enumerate(kept)]
    final_ids = [o["id"] for o in objects]
    for obj in objects:
        # The raw role hypotheses remain in inventory. Export direction only
        # through transfer_role to avoid conflicting annotations.
        obj["roles"] = [r for r in obj["roles"] if r not in ("source", "destination")]
    missing = [k for k in inventory if k not in final_ids and plans[k]["status"] == "NO_BOX"]
    report = dict(version=VERSION, transfers=events, video=meta["video"], audit_sha256=row["audit_sha256"],
                  support_only=bool(objects) and all(o["reconstruction_role"]=="interaction_support" for o in objects),
                  semantic_result_id=meta["semantic_result_id"], verification_status=row["status"],
                  model=row.get("model"), width=meta["width"], height=meta["height"], fps=meta["fps"],
                  nb2_primary=meta["primary"], inventory=inventory, tracks=tracks, objects=objects,
                  instance_ids=final_ids, missing_boxes=missing,
                  status="OK" if kept else "NO_KEEP")
    payload = dict(instance_masks_packed=masks[selected], instance_hand_near=near[selected],
                   orig_frame_indices=indices, target_mask=target)
    return report, payload


def run(source, verification, out, repair=None):
    """Process exactly the NB2b batch, so LIMIT never silently expands the dataset."""
    rows = verification["clips"] if isinstance(verification, dict) else read_report(verification)["clips"]
    pending = {r["video"]: r for r in rows}
    if not rows or len(pending) != len(rows):
        raise ValueError("Empty or duplicate verification batch")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    seen = set()
    tmp = out / "object_inventory.partial"
    with ZipFile(tmp, "w") as archive:
        for stem, data in audits(source):
            video = stem + ".mp4"
            if video in seen:
                raise ValueError("Duplicate audit: " + video)
            seen.add(video)
            row = pending.pop(video, None)
            if row is None:
                continue
            try:
                if row["status"] in ("ERROR", "DRY_RUN"):
                    raise ValueError("Verification " + row["status"])
                if hashlib.sha256(data).hexdigest() != row["audit_sha256"]:
                    raise ValueError("Wrong NB2 audit for this verification (SHA-256 mismatch)")
                with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
                    meta = json.loads(str(arrays["__meta_json__"].item()))
                    report, payload = fuse(meta, arrays, row, repair)
            except (KeyError, ValueError, IndexError, TypeError, StopIteration, BadZipFile) as exc:
                reports.append(dict(video=video, status="ERROR", error=f"{type(exc).__name__}: {exc}"))
                continue
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **payload, __meta_json__=json.dumps(report, ensure_ascii=False))
            archive.writestr("inventory/"+stem+".npz", buffer.getvalue())
            reports.append(report)
        reports.extend(dict(video=k, status="ERROR", error="Missing NB2 audit") for k in pending)
        summary = dict(version=VERSION, counts=dict(Counter(r["status"] for r in reports)),
                       roles=dict(Counter(o["reconstruction_role"] for r in reports for o in r.get("objects",[]))),
                       repairs=dict(Counter(t["repair"]["status"] for r in reports
                                            for t in r.get("tracks", []) if "repair" in t)),
                       decisions=dict(Counter(t["decision"] for r in reports for t in r.get("tracks", []))),
                       clips=reports)
        archive.writestr("inventory_report.json", json.dumps(summary, ensure_ascii=False, indent=2))
    tmp.replace(out / "object_inventory.zip")
    save(out / "inventory_report.json", summary)
    return summary
