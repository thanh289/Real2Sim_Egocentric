"""Offline P6.1 integration checks with actual MP4s and a fake Messages API."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np

from real2sim_ego.semantics import run, sample_indices, _windows
from real2sim_ego.anchor_review import crops, apply_checks
from real2sim_ego.scene_graph import validate


def scene():
    def obj(i):
        return dict(id=f"o{i}", name=f"item {i}", appearance="green", roles=["held"],
                    physical_type="Rigid", confidence="high",
                    anchors=[dict(frame=2, x1=1, y1=2, x2=60, y2=40)])

    def edge(src, dst):
        return dict(subject=src, object_id=dst, verb="holds", confidence="high")

    return dict(action="transfer", setting="indoors", support="none_visible",
                support_evidence="suspended", requires_lift="unknown", requires_placement="no",
                objects=[obj(1), obj(2)], confidence="high", uncertainties=[],
                phases=[dict(first=2, last=2, action="hold",
                             relations=[edge("left_hand", "o1"), edge("right_hand", "o2")]),
                        dict(first=7, last=7, action="transfer",
                             relations=[edge("left_hand", "o1"), edge("right_hand", "o1"),
                                        edge("right_hand", "o2")])])


def reply(data):
    return NS(content=[NS(type="text", text=json.dumps(data))], stop_reason="end_turn",
              usage=NS(input_tokens=12, output_tokens=45), model="fake")


class TestSemantics(unittest.TestCase):
    def test_sampling(self):
        for n, a, b in [(1, 0, 1), (500, 0, 500), (100, 0, 1), (100, 99, 100), (99, 43, 53)]:
            for budget in range(3, 17):
                ids = sample_indices(n, a, b, budget)
                self.assertEqual(len(set(ids)), min(n, budget))
                self.assertTrue({a, b-1} <= set(ids))
                self.assertTrue(0 <= min(ids) <= max(ids) < n)
                windows = _windows(ids, a, b)
                self.assertTrue(all((a <= t < b) == (a <= center < b)
                                    for t, center in windows.items()))
        ids = sample_indices(100, 15, 85, 8)
        self.assertEqual(sum(15 <= i < 85 for i in ids), 6)
        self.assertLess(ids[0], 13)
        self.assertGreater(ids[-1], 86)

    def test_timeline(self):
        frames = [dict(frame=i, target=i > 0, width=64, height=48) for i in (0, 2, 4, 5, 7)]
        raw = scene()
        raw["phases"][0].update(first=0, last=5)
        raw["phases"][1].update(first=5, last=9)
        raw["phases"].reverse()
        graph, warnings = validate(raw, frames)
        self.assertEqual([(p["first"], p["last"]) for p in graph["phases"]], [(2, 4), (7, 7)])
        self.assertTrue(any("overlap" in w for w in warnings))
        self.assertEqual(raw["phases"][0]["last"], 9)
        for p in raw["phases"]:
            p.update(first=9, last=0)
        graph, warnings = validate(raw, frames)
        self.assertFalse(graph["phases"])
        self.assertTrue(warnings)
        self.assertEqual(len(graph["objects"]), 2)

    def test_crop(self):
        graph = scene()
        graph["objects"][0]["anchors"][0].update(x1=150, y1=100, x2=170, y2=120)
        graph["objects"][1]["anchors"] = []
        jpg = cv2.imencode(".jpg", np.zeros((240, 320, 3), np.uint8))[1].tobytes()
        frames = [dict(frame=2, target=True, width=320, height=240, jpeg=jpg)]
        regions = crops(graph, frames)
        check = dict(id="o1", evidence="test", verdict="visible", x1=160, y1=160, x2=224, y2=224)
        self.assertFalse(apply_checks(graph, regions, dict(checks=[check])))
        self.assertEqual(graph["objects"][0]["anchors"][0]["x1"], 152)
        check.update(x1=0, y1=0, x2=5, y2=5)
        self.assertTrue(apply_checks(graph, regions, dict(checks=[check])))
        self.assertEqual(graph["objects"][0]["anchors"][0]["x1"], 152)
        check.update(verdict="wrong")
        self.assertTrue(apply_checks(graph, regions, dict(checks=[check])))
        self.assertEqual(graph["objects"][0]["anchors"], [])

    def test_relations(self):
        frames = [dict(frame=i, target=i in (2, 7), width=64, height=48) for i in (0, 2, 7)]
        graph, warnings = validate(scene(), frames)
        self.assertFalse(warnings)
        self.assertEqual(graph["objects"][0]["physical_type"], "rigid")
        self.assertEqual(len(graph["phases"][1]["relations"]), 3)
        for mutate in (lambda s: s["objects"][1].update(id="o1"),
                       lambda s: s["phases"][0]["relations"][0].update(object_id="o9")):
            data = scene()
            mutate(data)
            with self.assertRaises(ValueError):
                validate(data, frames)
        data = scene()
        data["objects"][0]["anchors"][0]["x2"] = 999
        graph, warnings = validate(data, frames)
        self.assertTrue(warnings)
        self.assertEqual(graph["objects"][0]["anchors"], [])

    def test_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"out"
            (root/"target_clips").mkdir()
            with (root/"targets.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["file", "output_frames", "target_first_frame", "target_stop_frame",
                                 "target_caption"])
                for name in ("alpha", "beta"):
                    file = f"target_clips/{name}.mp4"
                    writer.writerow([file, 10, 2, 8, "test caption 938"])
                    video = cv2.VideoWriter(str(root/file), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
                    for i in range(10):
                        video.write(np.full((48, 64, 3), i*20, np.uint8))
                    video.release()
            client = Mock()
            create = client.messages.create
            create.side_effect = [reply({}), reply(scene()), reply(scene())]
            self.assertEqual(run(root, out, client)["counts"], {"ERROR": 1, "OK": 1})
            self.assertTrue((out/"alpha.invalid.json").is_file())
            report = run(root, out, client)
            self.assertEqual(create.call_count, 3)
            self.assertEqual(report["tokens_this_run"]["input_tokens"], 12)
            self.assertTrue(report["clips"][1]["cached"])
            self.assertIsNotNone(cv2.imread(str(out/"alpha.jpg")))
            self.assertIn("test caption 938", str(create.call_args.kwargs))
            self.assertNotIn("alpha.mp4", str(create.call_args.kwargs))
            create.side_effect = None
            create.return_value = reply(scene())
            run(root, out, client, use_caption=False, limit=1)
            self.assertEqual(create.call_count, 4)
            self.assertNotIn("test caption 938", str(create.call_args.kwargs))
            (out/"alpha.json").write_text("broken")
            run(root, out, client, use_caption=False, limit=1)
            self.assertEqual(create.call_count, 5)
            raw = scene()
            raw["objects"][0]["confidence"] = "low"
            raw["phases"][0]["last"] = 7
            crop = dict(id="o1", verdict="wrong", evidence="background", x1=0, x2=0, y1=0, y2=0)
            create.side_effect = [reply(raw), reply(dict(checks=[crop]))]
            report = run(root, out, client, refresh=True, limit=1)
            self.assertEqual(report["counts"], {"REVIEW": 1})
            self.assertEqual(report["tokens_this_run"]["input_tokens"], 24)
            self.assertEqual(run(root, out, client, limit=1)["tokens_this_run"], {})
            result = json.loads((out/"alpha.json").read_text())
            self.assertEqual(result["raw_scene"], raw)
            self.assertFalse(result["scene"]["objects"][0]["anchors"])
            run(root, out, client, limit=1, verify_boxes=False)
            self.assertTrue(json.loads((out/"alpha.json").read_text())["scene"]["objects"][0]["anchors"])
            err = RuntimeError("secret-value")
            err.status_code = 401
            create.side_effect = err
            with self.assertRaises(RuntimeError):
                run(root, out, client, refresh=True)
            self.assertEqual(create.call_count, 8)
            self.assertNotIn("secret-value", (out/"semantic_report.json").read_text())


if __name__ == "__main__":
    unittest.main()
