"""CPU analysis of a verified NB0 dataset. No model calls on matching cached clips."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .scene_graph import SCHEMA, SYSTEM, request, validate


def sample_indices(n, start, stop, budget):
    if not 0 <= start < stop <= n or not 3 <= budget <= 16:
        raise ValueError("Expected valid NB0 frame range and 3..16 samples")
    # Reserve a little context, prioritizing the first/last and interior target frames.
    margin = min(budget // 4, max(0, (budget - 3) // 2))
    left, right = min(margin, start), min(margin, n-stop)
    count = min(stop-start, budget-left-right)
    ids = set(np.linspace(start, stop-1, count).round().astype(int).tolist())
    for offset in range(1, budget+1):
        for idx in (start-offset, stop+offset-1):
            if len(ids) < budget and 0 <= idx < n:
                ids.add(idx)
    return sorted(ids)


def extract(video, row, budget):
    n, a, b = (int(row[k]) for k in ("output_frames", "target_first_frame", "target_stop_frame"))
    wanted = set(sample_indices(n, a, b, budget))
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        for i in range(n):
            if not cap.grab():
                raise ValueError("Video shorter than NB0 manifest")
            if i not in wanted:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode frame {i}")
            h, w = image.shape[:2]
            if max(h, w) > 960:
                scale = 960 / max(h, w)
                image = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])
            if not ok:
                raise ValueError("JPEG encoding failed")
            frames.append(dict(frame=i, target=a <= i < b, width=image.shape[1], height=image.shape[0],
                               original_width=w, original_height=h, jpeg=buf.tobytes()))
        if cap.grab():
            raise ValueError("Video longer than NB0 manifest")
    finally:
        cap.release()
    return frames


def preview(path, frames, graph):
    colors = [(59, 230, 255), (235, 135, 245), (255, 210, 65), (135, 245, 110)]
    tiles = []
    for frame in frames:
        image = cv2.imdecode(np.frombuffer(frame["jpeg"], np.uint8), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        scale = min(480/w, 360/h)
        image = cv2.resize(image, (round(w*scale), round(h*scale)))
        tile = np.full((392, 480, 3), 22, np.uint8)
        for i, obj in enumerate(graph["objects"]):
            color = colors[i % len(colors)]
            for box in obj["anchors"]:
                if box["frame"] == frame["frame"]:
                    x, y, u, v = (round(box[k]*scale) for k in ("x1", "y1", "x2", "y2"))
                    cv2.rectangle(image, (x, y), (u, v), color, 2)
                    cv2.putText(image, obj["id"], (min(x, image.shape[1]-48), max(17, y-5)),
                                cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)
        tile[32:32+image.shape[0], :image.shape[1]] = image
        label = "TARGET" if frame["target"] else "context"
        cv2.putText(tile, f"{label}    f{frame['frame']}", (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    .6, (130, 235, 155) if frame["target"] else (175, 175, 175), 1, cv2.LINE_AA)
        tiles.append(tile)
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    if not cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)])):
        raise OSError("Cannot write preview")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def load_rows(root):
    with (root/"targets.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"output_frames", "target_first_frame", "target_stop_frame"} <= rows[0].keys():
        raise ValueError("Use targets.csv from the padded/full-capable NB0")
    seen = set()
    for row in rows:
        name = Path(row["file"]).name
        path = root/"target_clips"/name
        if (row["file"] != "target_clips/"+name or not path.is_file()
                or path.suffix.lower() != ".mp4" or path.stem.casefold() in seen):
            raise ValueError(f"Missing, duplicate or invalid input: {name}")
        seen.add(path.stem.casefold())
    return rows


def run(root, output, client, model="claude-haiku-5-5", budget=8, use_caption=True,
        limit=None, refresh=False):
    root, output = Path(root), Path(output)
    rows = load_rows(root)
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be positive or None")
    if type(budget) is not int or not 3 <= budget <= 16:
        raise ValueError("Use 3..16 frames")
    rows = rows[:limit]
    output.mkdir(parents=True, exist_ok=True)
    results = []
    tokens = Counter()
    print(f"{len(rows)} clips | {model} | up to {budget} images per clip", flush=True)
    for row in rows:
        video = root/row["file"]
        dest = output/(video.stem+".json")
        summary = dict(video=video.name, status="ERROR", cached=False)
        started = time.monotonic()
        fatal = False
        try:
            frames = extract(video, row, budget)
            caption = row.get("target_caption", "") if use_caption else ""
            meta = [{k: v for k, v in f.items() if k != "jpeg"} for f in frames]
            config = dict(version="6.1", model=model, manifest=row, frames=meta,
                          use_caption=use_caption, budget=budget)
            digest = hashlib.sha256(json.dumps([config, SYSTEM, SCHEMA], sort_keys=True).encode())
            for f in frames:
                digest.update(f["jpeg"])
            key = digest.hexdigest()
            data = None
            if not refresh and dest.is_file():
                try:
                    old = json.loads(dest.read_text(encoding="utf8"))
                    if (old["fingerprint"] == key and isinstance(old.get("warnings"), list)
                            and isinstance(old.get("usage"), dict)):
                        graph, warnings = validate(old["scene"], frames)
                        data = old
                        summary["cached"] = True
                except (ValueError, TypeError, KeyError):
                    pass
            if data is None:
                response = request(client, model, frames, caption)
                usage = dict(input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens)
                tokens.update(usage)
                if response.stop_reason != "end_turn":
                    raise ValueError(f"Claude stopped: {response.stop_reason}")
                raw = json.loads("".join(b.text for b in response.content if b.type == "text"))
                graph, warnings = validate(raw, frames)
                data = dict(**config, fingerprint=key, scene=graph, warnings=warnings,
                            usage=usage, response_model=response.model)
                save(dest, data)
            preview(output/(video.stem+".jpg"), frames, graph)
            summary.update(status="REVIEW" if data["warnings"] else "OK", action=graph["action"],
                           objects=[o["name"] for o in graph["objects"]], support=graph["support"],
                           warnings=data["warnings"], fingerprint=key, usage=data["usage"])
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            # Never serialize service exceptions, request bodies, credentials or tracebacks.
            summary["reason"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            if status:
                summary["http_status"] = status
            fatal = status in (400, 401, 402, 403, 404, 429) or type(exc).__name__ in (
                "APIConnectionError", "APITimeoutError", "TypeError")
        summary["seconds"] = round(time.monotonic()-started, 2)
        results.append(summary)
        print(f"[{len(results)}/{len(rows)}] {video.name} {summary['status']}",
              "cached" if summary["cached"] else "", summary.get("reason", ""), flush=True)
        report = dict(planned=len(rows), counts=dict(Counter(r["status"] for r in results)),
                      tokens_this_run=dict(tokens), clips=results)
        save(output/"semantic_report.json", report)
        if fatal:
            raise RuntimeError(f"Stopped after service/config error ({status}). See semantic_report.json.")
    if all(r["status"] == "ERROR" for r in results):
        raise RuntimeError("No usable scene. See semantic_report.json")
    return report
