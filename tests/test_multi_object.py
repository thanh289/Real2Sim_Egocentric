"""CPU tests for P6.2. No weights, network access or credentials required."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock
from zipfile import ZipFile

import cv2
import numpy as np

from real2sim_ego import multi_object as multi
from real2sim_ego.io_schema import load_stage_npz, save_stage_npz
from real2sim_ego.stages import stage2_sam2 as masks, stage2_sam2_moge as stage
from real2sim_ego.scene_graph import select_objects


def scene():
    frames = [dict(frame=i, target=True, width=160, height=128) for i in (3, 9)]
    objects = []
    for i, x in enumerate((20, 100, 10), 1):
        boxes = [dict(frame=f, x1=x, y1=40, x2=x+30, y2=80) for f in (3, 9)]
        objects.append(dict(id=f"o{i}", roles=["held"] if i < 3 else ["support"],
                            confidence="high", name=f"item {i}", appearance="test",
                            physical_type="rigid", anchors=boxes))
    edges = [dict(subject=src, object_id=dst, verb=verb, confidence="high") for src, dst, verb in
             [("left_hand", "o1", "holds"), ("right_hand", "o2", "holds"), ("o1", "o3", "stabilizes")]]
    graph = dict(objects=objects, phases=[dict(action="carry", first=3, last=9, relations=edges)],
                 uncertainties=[], search_points=[], action="carry", setting="indoors", confidence="high",
                 support="uncertain", support_evidence="uncertain", requires_lift="unknown",
                 requires_placement="unknown")
    return dict(result_id="sample", manifest=dict(output_frames="12", target_first_frame="2",
                target_stop_frame="10", file="target_clips/trial.mp4"), frames=frames, scene=graph,
                selection=select_objects(graph, frames))


def mask(x):
    a = np.zeros((6, 64, 80), bool)
    a[:, 20:40, x:x+15] = True
    return a


class Predictor:
    """Mimic the SAM2 video API while checking reverse propagation and state isolation."""
    def init_state(self, video_path, offload_video_to_cpu):
        return {}

    def reset_state(self, state):
        state.clear()

    def add_new_points_or_box(self, state, frame_idx, obj_id, box):
        assert not state
        state["x"] = 10 if box[0] < 30 else 50

    def propagate_in_video(self, state, start_frame_idx, reverse):
        import torch
        seq = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, 6)
        for t in seq:
            yield t, [1], torch.from_numpy(mask(state["x"])[t][None, None])


class MultiTest(unittest.TestCase):
    def setUp(self):
        self.indices = np.arange(0,12,2)
        self.plans, self.target = multi.proposals(scene(), self.indices, (64,80))
        self.hands = (mask(0), mask(65))

    def test_mapping(self):
        self.assertEqual(self.plans[2]["tier"], "context")
        self.assertFalse(self.plans[2]["prompts"])
        first, last = self.plans[0]["prompts"]
        self.assertEqual(first["box"], [10,20,25,40])
        self.assertEqual([first["t"], last["t"]], [1,4])
        with self.assertRaises(ValueError):
            multi.proposals(scene(), self.indices[:-1], (64,80))

    def test_review_and_duplicates(self):
        a, b = self.plans[:2]
        a["tier"] = "review"
        b["expected"] = a["expected"]
        for p in b["prompts"]:
            p["box"] = [15, 20, 30, 40]
        b["physical_type"] = "deformable"
        tracks = [(p, seed, mask(15)) for p in (a,b) for seed in p["prompts"]]
        arrays, report = multi.evaluate(self.plans, tracks, self.hands, self.target, self.indices)
        self.assertEqual(report["supported"], ["o2"])
        self.assertEqual(a["status"], "DUPLICATE")
        self.assertIsNone(report["primary"])
        self.assertEqual(a["seed_agreement"], 1)
        self.assertTrue(multi.unpack(arrays, report, "o1", 80).any())

    def test_reject_hand_and_disconnected(self):
        tracks = [(p,p["prompts"][0],m) for p,m in zip(self.plans,[self.hands[0], mask(30)])]
        arrays, report = multi.evaluate(self.plans, tracks, self.hands, self.target, self.indices)
        self.assertFalse(report["supported"])
        self.assertIsNone(report["primary"])
        self.assertIn("mostly_hand", self.plans[0]["issues"])
        self.assertIn("no_sustained_hand_evidence", self.plans[1]["issues"])

    def test_tool_contact(self):
        a,b = self.plans[:2]
        b.update(reason="object_contact", expected=[], via=[[2,8,"o1"]])
        b["prompts"][0]["box"] = [30,20,45,40]
        tracks = [(a,a["prompts"][0],mask(15)), (b,b["prompts"][0],mask(30))]
        _, report = multi.evaluate(self.plans, tracks, self.hands, self.target, self.indices)
        self.assertEqual(report["supported"], ["o1","o2"])
        self.assertEqual(b["linked_to"], "o1")
        self.assertEqual(report["primary"], "o1")

    def test_no_seeds(self):
        arrays, report = multi.evaluate([], (), self.hands, self.target, self.indices)
        self.assertEqual(arrays["instance_masks_packed"].shape, (0,6,64,10))
        self.assertIsNone(report["primary"])
        with TemporaryDirectory() as tmp:
            multi.audit_image(Path(tmp)/"empty.jpg", np.zeros((6,64,80,3),np.uint8),
                              self.hands, arrays, report)

    def test_integration(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            videos, source, out = root/"target_clips", root/"stage1", root/"stage2"
            videos.mkdir()
            source.mkdir()
            video = cv2.VideoWriter(str(videos/"trial.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (80,64))
            for i in range(12):
                video.write(np.full((64,80,3),i*10,np.uint8))
            video.release()
            save_stage_npz(source/"trial.npz", dict(orig_frame_indices=self.indices),
                           dict(height=64,width=80,video_name="trial",left_init_frame_idx=0))
            data = scene()
            with (root/"targets.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f,fieldnames=data["manifest"])
                writer.writeheader()
                writer.writerow(data["manifest"])
            archive = root/"semantics.zip"
            with ZipFile(archive, "w") as z:
                z.writestr("trial.json", json.dumps(data))
                z.writestr("semantic_report.json", json.dumps(dict(clips=[
                    dict(video="trial.mp4",status="REVIEW",result_id="sample")])))
            with self.assertRaises(ValueError):
                multi.Scenes(archive).load(Path("trial.mp4"), {})
            argv = ["stage2", "--semantics", str(archive), "--video_dir", str(videos),
                    "--stage1_dir", str(source), "--out_dir", str(out), "--device", "cpu"]
            mod = Mock()
            mod.SAM2VideoPredictor.from_pretrained.return_value.to.return_value.eval.return_value = Predictor()
            geom = dict(T_world_from_cam=np.tile(np.eye(4),(6,1,1)), depth_maps=np.ones((6,64,80)),
                        valid_depth_masks_bool=np.ones((6,64,80), bool), intrinsics_px=np.eye(3),
                        table_inliers_0=np.ones((64,80)), camera_inliers=np.zeros(6),
                        camera_error_px=np.zeros(6), camera_ratio=np.zeros(6))
            with patch.object(sys,"argv",argv), patch.dict(sys.modules,{"sam2.sam2_video_predictor": mod}), \
                    patch.object(masks,"run_sam2_hands_bidirectional",return_value=self.hands), \
                    patch.object(stage,"load_moge2_model"), patch.object(stage,"camera_path"), \
                    patch.object(stage,"run_moge2_table_and_elevation",
                                 return_value=(geom,np.zeros((64,80,3)),None)):
                stage.main()
                arrays, meta = load_stage_npz(out/"trial.npz")
                report = meta["multi_object"]
                self.assertEqual(report["supported"], ["o2","o1"])
                # The left hand occludes part of o1, o2 has the cleaner mask.
                self.assertEqual(report["primary"], "o2")
                self.assertTrue((arrays["instance_hand_near"] == np.eye(2)[:,None,:]).all())
                self.assertTrue(np.array_equal(arrays["obj_masks_packed"], arrays["instance_masks_packed"][1]))
                self.assertTrue((out/"audit/trial.jpg").exists())
                self.assertTrue((out/"audit/trial.npz").exists())
                stage.main()
                self.assertEqual(json.loads((out/"stage2_report.json").read_text())["counts"], {"RESUMED":1})
                segmentation = root/"segmentation"
                with self.assertRaisesRegex(ValueError, "fresh OUT_DIR"):
                    masks.main()
                with patch.object(sys, "argv", argv+["--out_dir",str(segmentation)]), \
                        patch.dict(sys.modules, {"moge": None, "real2sim_ego.utils.moge": None,
                                                "real2sim_ego.stages.stage2_sam2_moge": None}):
                    masks.main()
                    path = segmentation/"audit/trial.npz"
                    def counts():
                        return json.loads((segmentation/"stage2_report.json").read_text())["counts"]
                    self.assertEqual(counts(), {"OK":1})
                    audit, info = load_stage_npz(path)
                    self.assertEqual(info["supported"], report["supported"])
                    for key in ("left_masks_packed", "right_masks_packed", "instance_masks_packed",
                                "instance_hand_near", "orig_frame_indices", "target_mask"):
                        np.testing.assert_array_equal(audit[key], arrays[key])
                    self.assertNotIn("depth_maps", audit)
                    self.assertFalse((segmentation/"trial.npz").exists())
                    masks.main()
                    self.assertEqual(counts(), {"RESUMED":1})
                    path.write_bytes(b"incomplete")
                    masks.main()
                    self.assertEqual(counts(), {"OK":1})
                    self.assertEqual(load_stage_npz(path)[1]["video"], "trial.mp4")


if __name__ == "__main__":
    unittest.main()
