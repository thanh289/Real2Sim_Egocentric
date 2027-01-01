"""Offline P6.2.4 integration with a real temporary video and a fake SAM2 predictor."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import cv2
import numpy as np

from real2sim_ego import multi_object, object_inventory
from real2sim_ego.mask_repair import RepairEngine, boundary_evidence, compare, motion_pattern
from real2sim_ego.mask_verification import plan


class Predictor:
    def __init__(self, masks):
        self.masks = masks
        self.seeds = []

    def init_state(self, video_path, offload_video_to_cpu):
        assert len(list(Path(video_path).glob("*.jpg"))) == len(self.masks)
        return {}

    def reset_state(self, state):
        state.clear()

    def add_new_points_or_box(self, state, frame_idx, obj_id, box, points, labels):
        assert labels.tolist()[:2] == [1, 0]
        assert len(points) == len(labels)
        self.seeds.append(frame_idx)

    def propagate_in_video(self, state, start_frame_idx, reverse):
        import torch
        times = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, len(self.masks))
        for i in times:
            yield i, [1], torch.from_numpy(self.masks[i])[None, None]


class RepairTest(unittest.TestCase):
    def setUp(self):
        shape = (9, 64, 96)
        raw, left, right = (np.zeros(shape, bool) for _ in range(3))
        raw[:, 20:44, 32:60] = True
        left[:, 26:38, 10:24] = True
        right[:, 26:38, 60:72] = True
        self.new = raw.copy()
        self.new[:, 29:35, 24:32] = True
        self.raw, self.left, self.right = raw, left, right
        self.track = dict(id="x", name="item", roles=["held"], physical_type="rigid",
                          tier="candidate", reason="hand_contact", expected=[[1, 7, "left_hand"]],
                          via=[], prompts=[dict(t=3, box=[32,20,60,44])])
        self.arr, self.meta = multi_object.evaluate(
            [self.track], [(self.track, self.track["prompts"][0], raw)], (left,right),
            np.array([False]+[True]*7+[False]), np.arange(9))
        self.meta.update(width=96, height=64, fps=15, video="trial.mp4", semantic_result_id="abc")
        self.arr.update(left_masks_packed=np.packbits(left, axis=-1),
                        right_masks_packed=np.packbits(right, axis=-1))
        candidates, inventory, _ = plan(self.meta)
        self.verdict = dict(source_id="x", mask_id="M1", object_id="x", verdict="match",
                            confidence="high", evidence_frame=3)
        self.row = dict(candidates=candidates, inventory=inventory, status="OK",
                        video="trial.mp4", semantic_result_id="abc", audit_sha256="sample",
                        results=[self.verdict], visible_frames={"M1": [3]})

    def retry(self, proposal):
        predictor = Predictor(proposal)
        with TemporaryDirectory() as d:
            root = Path(d)
            writer = cv2.VideoWriter(str(root/"trial.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (96,64))
            for _ in range(9):
                writer.write(np.zeros((64,96,3), np.uint8))
            writer.release()
            with ZipFile(root/"preview.zip", "w") as z:
                engine = RepairEngine(root, predictor=predictor, device="cpu", diagnostics=z)
                report, payload = object_inventory.fuse(self.meta, self.arr, self.row, engine)
                self.assertEqual(len(z.namelist()), 2)
            self.assertEqual(len(set(predictor.seeds)), 2)
            self.assertTrue(all(1 <= t <= 7 for t in predictor.seeds))
            json.dumps(report)
            return report["tracks"][0], payload

    def test_other_hand_cannot_hide_gap(self):
        baseline, _ = object_inventory.fuse(self.meta, self.arr, self.row)
        t = baseline["tracks"][0]
        self.assertEqual(t["evidence"]["near_frames"], {"left": 0, "right": 7})
        self.assertEqual(t["decision"], "REPAIR")
        original = self.arr["instance_masks_packed"].copy()
        t, payload = self.retry(self.new)
        self.assertEqual(t["decision"], "KEEP")
        self.assertEqual(t["repair"]["status"], "ACCEPTED")
        self.assertEqual(t["evidence"]["consistent_frames"]["left"], 7)
        np.testing.assert_array_equal(original, self.arr["instance_masks_packed"])
        np.testing.assert_array_equal(payload["instance_masks_packed"][0], np.packbits(self.new, axis=-1))

    def test_reject_no_gain_and_runaway(self):
        for proposal in [self.raw, np.ones_like(self.raw)]:
            t, payload = self.retry(proposal)
            self.assertEqual(t["repair"]["status"], "REJECTED")
            self.assertEqual(t["decision"], "REPAIR")
            self.assertEqual(len(payload["instance_masks_packed"]), 0)

    def test_trim_attached_background_opposite_hand(self):
        spill = self.new.copy()
        spill[:, 12:21, 44:58] = True
        t, payload = self.retry(spill)
        self.assertEqual(t["decision"], "KEEP")
        self.assertGreater(t["repair"]["attempts"][0]["visual"]["trimmed_pixels"], 0)
        np.testing.assert_array_equal(payload["instance_masks_packed"][0], np.packbits(self.new, axis=-1))

    def test_thin_crossing_requires_image_and_motion_evidence(self):
        old = np.zeros_like(self.raw)
        old[:, 30:33, 40:80] = True
        new = old.copy()
        new[:, 30:33, 20:40] = True
        other = np.zeros_like(old)
        other[:, 20:45, 10:40] = True
        target = self.arr["target_mask"]
        frames = np.repeat(new[..., None], 3, axis=-1).astype(np.uint8)*230
        before = dict(matched_frames=2, temporal_iou=.4, area_jumps=0, visible_frames=7)
        after = dict(before, matched_frames=6, matched_pairs=5, motion_agreement=.8,
                     hand_overlap=0., reasons=[])
        def evaluate(rgb, tool=True):
            visual = boundary_evidence(rgb, old, new, target, other, tool)
            return compare(old, new, before, after, target, other, visual)
        self.assertEqual(evaluate(frames)["reasons"], [])
        self.assertIn("overlaps_other_object", evaluate(frames, False)["reasons"])
        self.assertIn("overlaps_other_object", evaluate(frames*0)["reasons"])
        after["motion_agreement"] = .1
        self.assertIn("weak_occlusion_evidence", evaluate(frames)["reasons"])

    def test_blob_covering_other_object_remains_contamination(self):
        old = self.raw
        new = old.copy()
        new[:, 26:38, 20:32] = True
        frames = np.repeat(new[..., None], 3, axis=-1).astype(np.uint8)*230
        metrics = boundary_evidence(frames, old, new, self.arr["target_mask"], new, True)
        self.assertEqual(metrics["possible_occlusion_pixels"], 0)

    def test_spurious_contact_from_disconnected_patch(self):
        bad = self.raw.copy()
        bad[:, 29:35, 24:27] = True
        t, _ = self.retry(bad)
        result = t["repair"]["attempts"][0]["comparison"]
        self.assertGreater(result["contact_gain"], 0)
        self.assertIn("disconnected_extension", result["reasons"])
        self.assertEqual(t["decision"], "REPAIR")

    def test_fragmented_tool(self):
        self.track.update(roles=["tool"], expected=[[1, 7, "right_hand"]],
                          issues=["weak_review_evidence"])
        self.track["prompts"][0]["temporal_iou"] = .3
        self.row["inventory"] = plan(self.meta)[1]
        self.verdict.update(confidence="medium")
        result, _ = object_inventory.fuse(self.meta, self.arr, self.row)
        self.assertEqual(result["tracks"][0]["reason"], "fragmented_tool")

    def test_endpoint_survives_failed_optional_repair(self):
        self.verdict["transfer_role"] = "destination"
        t, payload = self.retry(self.raw)
        self.assertEqual(t["repair"]["status"], "REJECTED")
        self.assertEqual(t["decision"], "KEEP")
        np.testing.assert_array_equal(payload["instance_masks_packed"][0], np.packbits(self.raw, axis=-1))

    def test_stationary_endpoint_without_contact(self):
        self.track.update(roles=["container", "destination"], expected=[])
        self.row["inventory"] = plan(self.meta)[1]
        self.arr["instance_hand_near"][:] = 0
        self.verdict.update(transfer_role="destination", confidence="medium")
        report, _ = object_inventory.fuse(self.meta, self.arr, self.row)
        self.assertEqual(report["objects"][0]["interaction"], "transfer")
        self.assertEqual(report["objects"][0]["transfer_role"], "endpoint")
        self.assertNotIn("destination", report["objects"][0]["roles"])
        self.track.update(roles=["container"])
        self.verdict.pop("transfer_role")
        self.row["inventory"] = plan(self.meta)[1]
        self.assertFalse(object_inventory.fuse(self.meta, self.arr, self.row)[0]["objects"])

    def test_motion_and_missing_seeds(self):
        moving = np.stack([np.roll(img, t*2, axis=1) for t,img in enumerate(self.left)])
        motion = motion_pattern(self.arr["instance_masks_packed"][0], (moving,self.right),
                                np.ones((9,2)), self.arr["target_mask"])
        self.assertEqual(motion, {"left":"hand_moves_past", "right":"little_motion"})
        self.arr["left_masks_packed"][:] = 0
        result, _ = object_inventory.fuse(self.meta, self.arr, self.row, RepairEngine("unused"))
        self.assertEqual(result["tracks"][0]["repair"]["status"], "NO_SEED")


if __name__ == "__main__":
    unittest.main()
