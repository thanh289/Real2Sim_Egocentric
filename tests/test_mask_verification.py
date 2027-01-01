"""Offline verification tests using a fake model and synthetic NB2 audit."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import cv2
import numpy as np

from real2sim_ego import mask_verification as mv


def answer(label="M1", obj="o7", **override):
    row = dict(mask_id=label, object_id=obj, verdict="match", confidence="high", transfer_role="none",
               evidence_frame=2, evidence="Held by the left hand", missing_parts="")
    return dict(row, **override)


class Verification(unittest.TestCase):
    def setUp(self):
        self.meta = dict(video="example.mp4", width=160, height=120, primary=None,
                         action="hold", semantic_result_id="abc", objects=[
                             dict(id="o7", name="cup", roles=["held"], physical_type="rigid",
                                  status="NO_BOX", reason="weak_or_missing_contact"),
                             dict(id="p5", status="SUPPORTED", reason="motion")],
                         supported=["p5"], instance_ids=["p5"])
        self.candidates, self.inventory, flagged = mv.plan(self.meta)
        self.assertTrue(flagged)
        self.assertEqual(list(self.inventory), ["o7"])

    def check_rows(self, *rows):
        return mv.decide(dict(results=list(rows), transfers=[]), self.meta, self.candidates,
                         self.inventory, {k: [2] for k in self.candidates})

    def test_conservative(self):
        for row in [answer(confidence="low"), answer(verdict="partial", missing_parts="handle"),
                    answer(obj="", verdict="uncertain")]:
            self.assertEqual(self.check_rows(row)["results"][0]["decision"], "REVIEW")
        self.assertEqual(self.check_rows(answer(obj="", verdict="wrong"))["results"][0]["decision"],
                         "REJECT")
        self.meta["supported"] = []
        self.assertFalse(self.check_rows(answer())["verified"])

    def test_invalid_and_conflicting(self):
        for rows in [[], [answer(), answer()], [answer(obj="p5")], [answer(evidence_frame=3)],
                     [answer(label="M2")], [answer(verdict="partial")]]:
            with self.assertRaises(ValueError):
                self.check_rows(*rows)
        self.candidates["M2"] = "p6"
        self.meta["supported"].append("p6")
        self.assertFalse(self.check_rows(answer(), answer("M2"))["verified"])

    def test_short_lived_and_padding(self):
        packed = np.zeros((2, 10, 1, 1), np.uint8)
        packed[0, :8] = 1
        packed[1, 8:] = 1
        target = np.array([False] + [True]*8 + [False])
        self.assertEqual(mv.sample(packed, target, 2), [4, 8])

    def test_transfer_requires_ordered_visible_evidence(self):
        rows = [answer("M1", "o7", transfer_role="source"),
                answer("M2", "o8", transfer_role="destination")]
        shown = {"M1": [2, 4], "M2": [2, 8]}
        inventory = {"o7": {"roles": ["container"]}, "o8": {"roles": ["container"]}}
        event = dict(source_mask="M1", destination_mask="M2", pickup=2, carrying=4, release=8)
        def events(**changes):
            return mv.confirmed_transfers([dict(event, **changes)], rows, shown, inventory)
        self.assertEqual(events(), [event])
        self.assertFalse(events(release=2))
        self.assertFalse(events(carrying=5))
        self.assertFalse(events(source_mask="M2"))
        self.assertFalse(events(destination_mask="M3"))
        inventory["o7"]["roles"].append("destination")
        self.assertFalse(events())

    def test_redundancy_needs_sustained_overlap_and_supported_reference(self):
        packed = np.full((2, 6, 1, 1), 255, dtype=np.uint8)
        packed[0, :2] = 0
        target = np.arange(6) >= 2
        candidates = {"M1": "review", "M3": "supported"}
        def check(supported):
            return mv.redundant_reviews(packed, target, candidates, supported)
        self.assertEqual(check(["supported"])["M1"]["representative"], "M3")
        self.assertFalse(check(["review", "supported"]))
        self.assertFalse(check([]))
        packed[0, 3:] = 0
        self.assertFalse(check(["supported"]))

    def test_non_text_response(self):
        client = Mock()
        client.messages.create.return_value = Mock(
            stop_reason="end_turn", content=[SimpleNamespace(type="other")])
        with self.assertRaisesRegex(ValueError, "no text block"):
            mv.request(client, "fake", {}, {})

    def test_leader_avoids_foreground(self):
        frame = np.zeros((100, 120, 3), np.uint8)
        masks = np.zeros((2, 100, 120), np.uint8)
        masks[0, 40:60, 20:100] = 1
        masks[1, 10:90, 20:100] = 1
        with patch.object(cv2, "circle") as dot:
            mv.render(frame, masks, ["M1", "M2"], 12)
        for call in dot.call_args_list:
            _, (x, y), _, color, _ = call.args
            if color != (15, 15, 255):
                self.assertFalse(masks[0, y-36, x-120])
                self.assertTrue(masks[1, y-36, x-120])

    def test_zip_cache_and_mapping(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit = root/"audit"
            audit.mkdir()
            video = cv2.VideoWriter(str(root/"example.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                    15, (160,120))
            for i in range(4):
                video.write(np.full((120,160,3), 30*i, np.uint8))
            video.release()
            masks = np.zeros((1,2,120,160), np.uint8)
            masks[:, :, 40:80, 60:90] = 1
            np.savez(audit/"example.npz", __meta_json__=json.dumps(self.meta),
                     target_mask=[False, True], orig_frame_indices=[0,2],
                     instance_masks_packed=np.packbits(masks, axis=-1))
            with ZipFile(root/"input.zip", "w") as z:
                z.write(audit/"example.npz", "audit/example.npz")
            client = Mock()
            client.messages.create.return_value = Mock(
                stop_reason="end_turn", content=[
                    SimpleNamespace(type="other"),
                    SimpleNamespace(type="text", text='{"transfers":[], "results":'),
                    SimpleNamespace(type="text", text=json.dumps([answer()])+"}")],
                usage=Mock(input_tokens=10, output_tokens=20))
            for source in [root/"input.zip", audit]:
                row = mv.run(source, root, root/"out", client, "fake")["clips"][0]
                self.assertEqual(row["verified"]["o7"]["mask_index"], 0)
                self.assertEqual(row["verified"]["o7"]["source_id"], "p5")
            self.assertTrue(row["cached"])
            client.messages.create.assert_called_once()
            with ZipFile(root/"mask_verification_json.zip") as z:
                self.assertEqual(set(z.namelist()), {"verification_report.json", "example.json"})
            with ZipFile(root/"mask_verification.zip") as z:
                self.assertIn("example_2.jpg", z.namelist())
            client.messages.create.return_value = SimpleNamespace()
            error = mv.run(audit, root, root/"out", client, "fake", refresh=True)["clips"][0]
            self.assertEqual(error["error"], "AttributeError")
            self.assertIn(":request", error["location"])
            self.assertIn("stop_reason", error["detail"])


if __name__ == "__main__":
    unittest.main()
