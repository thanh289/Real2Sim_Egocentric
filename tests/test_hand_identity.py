"""Offline P6.2.1 hand and object regressions using generated observations."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import cv2
import numpy as np

from real2sim_ego import hand_identity as hi, multi_object as multi
from real2sim_ego.io_schema import load_stage_npz
from real2sim_ego.stages import stage1_egohos as stage1


def region(x, width=14):
    m = np.zeros((64,96),np.uint8)
    m[14:46,x:x+width] = 1
    return m


class HandTest(unittest.TestCase):
    def setUp(self):
        self.target = np.array([False, True, True, True, True, True, False])
        self.meta = dict(height=64,width=96)
        self.left, self.right = region(68), region(8)  # crossed from viewer's perspective
        self.tracks = [np.repeat(m[None],7,axis=0).astype(bool) for m in (self.left,self.right)]
        self.samples = [hi.collect_seed(i,self.left,self.right) for i in range(7)]
        self.arrays = hi.rank_seeds(self.samples,self.target)

    def test_selection(self):
        self.samples[0] = hi.collect_seed(0,region(0,42),region(64))
        arrays = hi.rank_seeds(self.samples,self.target)
        l,r = arrays["hand_seed_pairs"][0]
        self.assertEqual(l,r)
        self.assertTrue(self.target[l])
        x,_ = hi.seed_inputs(arrays,self.meta,(l,r))
        np.testing.assert_array_equal(x["left_hand_mask_init"],self.left)
        np.testing.assert_array_equal(x["right_hand_mask_init"],self.right)

    def test_retry(self):
        l,r = self.tracks
        propagate = Mock(side_effect=[(l.copy(),l.copy()),(l,r)])
        result,report = hi.recover(self.arrays,self.meta,self.target,propagate)
        self.assertEqual(report["selected"],1)
        self.assertEqual(report["attempts"][0]["duplicate_frames"],5)
        self.assertFalse(hi.overlap(result).any())
        self.assertEqual(propagate.call_count,2)
        json.dumps(report)

    def test_swapped(self):
        l,r = self.tracks
        result,report = hi.recover(self.arrays,self.meta,self.target,lambda *_: (r,l))
        self.assertTrue(report["attempts"][0]["swap_suspected"])
        np.testing.assert_array_equal(result[0], l)

    def test_unresolved(self):
        l,_ = self.tracks
        hands, report = hi.recover(self.arrays,self.meta,self.target,lambda *_:(l.copy(),l.copy()))
        self.assertLessEqual(len(report["attempts"]),3)
        self.assertTrue(report["suppressed"])
        self.assertFalse(hi.overlap(hands).any())

    def test_single(self):
        samples = [hi.collect_seed(i,self.left,region(0,0)) for i in range(7)]
        arrays = hi.rank_seeds(samples,self.target)
        propagate = Mock(return_value=(self.tracks[0],np.zeros_like(self.tracks[0])))
        _,report = hi.recover(arrays,self.meta,self.target,propagate)
        self.assertEqual(report["final_visible"],[5,0])
        self.assertEqual(propagate.call_count,1)

    def test_stage1(self):
        frames = np.zeros((7,64,96,3), np.uint8)
        adapter = Mock()
        adapter.predict_frame.return_value = self.left,self.right,region(22)
        with tempfile.TemporaryDirectory() as temp, patch.object(stage1,"read_video_frames",
                                                              return_value=(frames,15.,list(range(7)))):
            path = Path(temp)/"example.npz"
            stage1.process_video_stage1(Path("example.mp4"),path,adapter,15,960,1,10,
                                       dict(target_first_frame="1",target_stop_frame="6"))
            arrays,meta = load_stage_npz(path)
            self.assertEqual(meta["hand_seed_version"],"6.2.1")
            self.assertEqual(len(arrays["hand_seed_pairs"]),3)
            plans = [dict(id="o1",tier="review",prompts=[],expected=[])]
            multi.add_contact_prompts(plans,arrays,self.tracks,np.arange(7),self.target,frames)
            self.assertEqual(plans[1]["reason"],"egohos")
            self.assertTrue(self.target[plans[1]["prompts"][0]["t"]])
            json.dumps(plans)

    def test_single_seed_and_primary(self):
        plans,tracks = [],[]
        for key,role,x,kind in [("a","target",22,"deformable"),("b","other",54,"rigid")]:
            seed = dict(t=2,box=[x,14,x+14,46])
            plan = dict(id=key,roles=[role],physical_type=kind,tier="review",
                        reason="review",prompts=[seed],expected=[])
            plans.append(plan)
            tracks.append((plan,seed,np.repeat(region(x)[None],7,axis=0).astype(bool)))
        arrays,report = multi.evaluate(plans,tracks,self.tracks,self.target,np.arange(7))
        self.assertEqual(report["semantic_primary"],"a")
        self.assertEqual(report["supported"],["a"])
        self.assertIsNone(report["primary"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"preview.mp4"
            frames = np.zeros((7,64,96,3),np.uint8)
            self.assertEqual(multi.audit_video(path,frames,self.tracks,arrays,report,15),path.name)
            cap = cv2.VideoCapture(str(path))
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),7)
            cap.release()


if __name__ == "__main__":
    unittest.main()
