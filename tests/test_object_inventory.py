"""Offline NB2 -> verification -> inventory. No GPU or model access."""
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from real2sim_ego import multi_object as multi, object_inventory as inv
from real2sim_ego.io_schema import save_stage_npz
from real2sim_ego.mask_verification import plan


def item(key, side, roles, x, reason="hand_contact"):
    return dict(id=key, name="item "+key, roles=roles, physical_type="rigid",
                tier="candidate", reason=reason, via=[],
                expected=[[1, 5, side]] if side else [],
                prompts=[dict(t=3, box=[x, 8, x+10, 20])] if x is not None else [])


def answer(label, source, obj, verdict="match", confidence="high"):
    return dict(source_id=source, object_id=obj, verdict=verdict, confidence=confidence,
                evidence_frame=3, mask_id=label, missing_parts="handle" if verdict == "partial" else "")


class TestInventory(unittest.TestCase):
    def setUp(self):
        def mask(x):
            pixels = np.zeros((7, 32, 65), bool)
            pixels[:, 8:20, x:x+10] = True
            return pixels

        self.left = item("a", "left_hand", ["held"], 10)
        self.right = item("b", "right_hand", ["target"], None)
        self.proposal = item("p", None, ["other"], 44, "egohos")
        self.proposal["tier"] = "review"
        tracks = [(o, o["prompts"][0], mask(x)) for o, x in [(self.left, 10), (self.proposal, 44)]]
        self.arr, self.meta = multi.evaluate(
            [self.left, self.right, self.proposal], tracks, (mask(0), mask(54)),
            np.array([0, 1, 1, 1, 1, 1, 0], bool), np.arange(7))
        self.meta.update(video="demo.mp4", width=65, height=32, fps=15, semantic_result_id="scene")
        candidates, inventory, _ = plan(self.meta)
        self.row = dict(video="demo.mp4", audit_sha256="test", semantic_result_id="scene",
                        inventory=inventory, candidates=candidates, status="OK",
                        visible_frames={"M1": [3], "M2": [3]},
                        results=[answer("M1", "a", "a", confidence="medium"), answer("M2", "p", "b")])

    def fuse(self):
        return inv.fuse(self.meta, self.arr, self.row)[0]

    def test_two_hands_and_identity(self):
        result = self.fuse()
        self.assertEqual(result["instance_ids"], ["a", "b"])
        self.assertEqual(result["objects"][1]["source_id"], "p")
        self.assertEqual(result["objects"][1]["consistent_frames"], dict(left=0, right=5))
        self.assertEqual(result["missing_boxes"], [])
        self.right["expected"] = [[1, 5, "left_hand"]]
        self.assertEqual(self.fuse()["instance_ids"], ["a"])
        self.assertEqual(self.fuse()["missing_boxes"], ["b"])

    def test_repair_gap_and_partial(self):
        self.arr["instance_hand_near"][0, 1:6] = 0
        self.row["results"][1] = answer("M2", "p", "b", "partial")
        result = self.fuse()
        self.assertEqual([t["decision"] for t in result["tracks"]], ["REPAIR"]*2)
        self.assertEqual(result["status"], "NO_KEEP")

    def test_direction_is_separate_from_inclusion(self):
        self.row["results"][0].update(transfer_role="source", confidence="high")
        self.row["results"][1].update(transfer_role="destination")
        self.row["visible_frames"] = {"M1": [1, 3], "M2": [3, 5]}
        old = self.fuse()
        self.assertEqual([o["transfer_role"] for o in old["objects"]], ["endpoint", "endpoint"])
        self.row["transfers"] = [dict(source_mask="M1", destination_mask="M2",
                                      pickup=1, carrying=3, release=5)]
        new = self.fuse()
        self.assertEqual([o["transfer_role"] for o in new["objects"]], ["source", "destination"])
        self.assertEqual(old["instance_ids"], new["instance_ids"])

    def test_support_and_false_positive(self):
        self.right["roles"] = ["support", "target"]
        self.row["inventory"] = plan(self.meta)[1]
        self.row["results"][0] = answer("M1", "a", "", "wrong")
        result = self.fuse()
        self.assertEqual([t["decision"] for t in result["tracks"]], ["REJECT", "CONTEXT"])

    def test_support_only_with_matched_phase_and_uncertain_direction(self):
        self.left.update(roles=["target","support"],status="REVIEW",issues=["possible_support"])
        self.meta["supported"] = ["p"]
        self.row["inventory"] = plan(self.meta)[1]
        self.row["results"][0].update(transfer_role="endpoint")
        self.row["results"][1] = answer("M2","p","","wrong")
        result = self.fuse()
        self.assertTrue(result["support_only"])
        self.assertEqual(result["instance_ids"],["a"])
        support = result["objects"][0]
        self.assertEqual(support["reconstruction_role"],"interaction_support")
        self.assertEqual(support["support_basis"],"phase_contact")
        self.assertEqual(support["transfer_role"],"none")
        self.assertIn("b",result["missing_boxes"])
        self.left["issues"].append("mostly_hand")
        self.assertEqual(self.fuse()["status"],"NO_KEEP")

    def test_reidentified_support_needs_binding_and_repeated_contact(self):
        self.right.update(roles=["target","support"],status="REVIEW",prompts=[dict(t=2,box=[44,8,54,20])])
        self.row["inventory"] = plan(self.meta)[1]
        result = self.fuse()
        self.assertEqual(result["instance_ids"],["a","b"])
        self.assertFalse(result["support_only"])
        self.assertEqual(result["objects"][1]["source_id"],"p")
        self.assertEqual(result["objects"][1]["reconstruction_role"],"interaction_support")
        self.right["prompts"][0]["box"] = [15,8,25,20]
        self.assertEqual(self.fuse()["instance_ids"],["a"])
        self.right["prompts"][0]["box"] = [44,8,54,20]
        self.arr["instance_hand_near"][1,2:5] = False
        self.assertEqual(self.fuse()["instance_ids"],["a"])
        self.arr["instance_hand_near"][1,:,1] = True
        self.right["expected"] = [[1,5,"left_hand"]]
        self.assertEqual(self.fuse()["instance_ids"],["a"])
        self.right["expected"] = []
        self.assertEqual(self.fuse()["instance_ids"],["a"])

    def test_tool_on_support_needs_spatial_contact_and_kept_actor(self):
        self.left.update(roles=["support"],status="REVIEW",issues=["possible_support","indirect_only"],
                         expected=[],via=[[1,4,"b"]])
        self.meta["supported"] = ["p"]
        self.row["inventory"] = plan(self.meta)[1]
        self.row["results"][0]["confidence"] = "high"
        self.assertEqual(self.fuse()["instance_ids"],["b"])
        arr = self.arr["instance_masks_packed"]
        near = np.unpackbits(arr[1],axis=-1,count=65)
        arr[1] = np.packbits(np.roll(near,-24,axis=-1),axis=-1)
        result = self.fuse()
        self.assertEqual(result["instance_ids"],["a","b"])
        self.assertEqual(result["objects"][0]["support_basis"],"object_contact")
        self.row["results"][1] = answer("M2","p","","wrong")
        self.assertEqual(self.fuse()["status"],"NO_KEEP")

    def test_support_rejects_occlusion_background_and_weak_identity(self):
        self.left["roles"] = ["target","support","environment"]
        self.row["inventory"] = plan(self.meta)[1]
        self.assertEqual(self.fuse()["instance_ids"],["b"])
        self.left["roles"] = ["support","target"]
        self.row["inventory"] = plan(self.meta)[1]
        for verdict in ("partial","wrong","uncertain"):
            self.row["results"][0] = answer("M1","a","a" if verdict=="partial" else "",verdict)
            self.assertEqual(self.fuse()["instance_ids"],["b"])
        self.row["results"][0] = answer("M1","a","a")
        self.left["prompts"][0]["hand_overlap"] = .7
        self.assertEqual(self.fuse()["instance_ids"],["b"])

    def test_unknown_and_ambiguous(self):
        self.row["results"][1] = answer("M2", "p", "", "uncertain")
        self.assertEqual(self.fuse()["tracks"][1]["decision"], "REVIEW")
        self.row["results"][1] = answer("M2", "p", "a")
        self.arr["instance_hand_near"][1, :, 0] = 1
        self.assertEqual(self.fuse()["instance_ids"], [])

    def test_redundant_and_skipped(self):
        self.proposal["status"] = "REVIEW"
        self.meta["supported"] = ["a"]
        self.row["redundant_reviews"] = {"M2": dict(representative="M1")}
        self.row["visible_frames"].pop("M2")
        self.row["results"].pop()
        self.assertEqual(self.fuse()["tracks"][1]["decision"], "DUPLICATE")
        self.proposal.update(status="DUPLICATE", duplicate_of="a")
        self.right["status"] = "CONTEXT"
        candidates, inventory, _ = plan(self.meta)
        self.row.update(status="SKIPPED", candidates=candidates, inventory=inventory)
        self.assertEqual(self.fuse()["objects"][0]["reason"], "nb2_clean_unverified")

    def test_dependency_and_motion(self):
        self.proposal.update(linked_to="a", linked_frames=3)
        self.row["results"][0] = answer("M1", "a", "", "wrong")
        self.assertEqual(self.fuse()["tracks"][1]["reason"], "missing_interaction_partner")
        self.left["prompts"][0].update(motion_agreement=.1, temporal_iou=.1)
        self.row["results"][0] = answer("M1", "a", "a")
        self.assertEqual(self.fuse()["tracks"][0]["reason"], "unstable_track")

    def test_rescued_track_still_checks_overlap(self):
        self.proposal.update(status="REVIEW", issues=["weak_review_evidence"])
        self.meta["supported"] = ["a"]
        self.assertEqual(self.fuse()["tracks"][1]["reason"], "corroborated_review")
        masks = self.arr["instance_masks_packed"]
        masks[1] = masks[0]
        result = self.fuse()
        self.assertEqual(result["instance_ids"], ["a"])
        self.assertEqual(result["tracks"][1]["duplicate_of"], "a")

    def test_batch_roundtrip_and_stale_audit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = save_stage_npz(root/"audit/demo.npz", self.arr, self.meta)
            self.row["audit_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            self.row["results"][0] = answer("M1", "a", "", "wrong")
            with ZipFile(root/"verification.zip", "w") as z:
                z.writestr("verification_report.json", json.dumps(dict(clips=[self.row])))
            with ZipFile(root/"source.zip", "w") as z:
                z.write(path, "audit/demo.npz")
            out = root/"out"
            result = inv.run(root/"source.zip", root/"verification.zip", out)
            self.assertEqual(result["counts"], {"OK": 1})
            with ZipFile(out/"object_inventory.zip") as z:
                with np.load(io.BytesIO(z.read("inventory/demo.npz")), allow_pickle=False) as fp:
                    meta = json.loads(str(fp["__meta_json__"].item()))
                    self.assertEqual(meta["instance_ids"], ["b"])
                    self.assertEqual(meta["objects"][0]["mask_index"], 0)
                    np.testing.assert_array_equal(fp["instance_masks_packed"][0],
                                                  self.arr["instance_masks_packed"][1])
            self.row["audit_sha256"] = "incorrect"
            result = inv.run(root, dict(clips=[self.row, dict(video="absent.mp4")]), out)
            self.assertEqual(result["counts"], {"ERROR": 2})
            with ZipFile(out/"object_inventory.zip") as z:
                self.assertEqual(z.namelist(), ["inventory_report.json"])


if __name__ == "__main__":
    unittest.main()
