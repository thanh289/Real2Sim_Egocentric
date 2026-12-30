"""CPU regressions for sharded retries and the HaWoR camera-space cache."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from real2sim_ego import batch
from real2sim_ego.io_schema import save_stage_npz
from real2sim_ego.stages import stage3_hand_4d as s3


def test_recover():
    def decode(trans, root, pose, betas):
        assert root.shape == (1, 2, 3)
        assert pose.shape == (1, 2, 15, 3)
        values = trans[:, :, None].repeat(1, 1, 778, 1)
        values[:, :, 1, 0] += .01
        return {"vertices":values}

    fake = SimpleNamespace(get_mano_faces=lambda:[[0,1,2]], run_mano=decode, run_mano_left=decode,
                           rotation_matrix_to_angle_axis=lambda x:x[...,0])
    with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
            "scripts.scripts_test_video.hawor_video":fake}), patch.object(
            s3, "_mano_verts_to_21_joints", side_effect=lambda v, path:v[:,:21]):
        root = Path(tmp)
        try:
            s3._recover_cam_space(root,root,{},5,5)
        except batch.NoValidHand:
            pass
        else:
            raise AssertionError("Missing track should not create a fake hand")
        mano = root/"_DATA/data_left/mano_left/MANO_LEFT.pkl"
        mano.parent.mkdir(parents=True)
        mano.touch()
        folder = root/"cam_space/0"
        folder.mkdir(parents=True)
        payload = dict(init_root_orient=np.zeros((1,2,3,3)).tolist(),
                       init_hand_pose=np.zeros((1,2,15,3,3)).tolist(),
                       init_trans=[[[0,0,.5],[0,0,.6]]], init_betas=np.zeros((1,2,10)).tolist())
        (folder/"1_3.json").write_text(json.dumps(payload))
        result = s3._recover_cam_space(root,root,{0:[[1,3]]},5,5)
        assert result["left_valid"].tolist() == [False,True,False,True,False]
        assert not result["right_valid"].any()
        assert np.isclose(result["left_joints_cam"][3,0,2],.6)
        assert result["faces_left"].tolist() == [[0,2,1]]


def test_resume():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        clips = [Path(f"{i}.mp4") for i in range(8)]
        args = SimpleNamespace(shard_id=0, num_shards=2, overwrite=False)
        calls = []
        def worker(vid, row):
            calls.append(vid.stem)
            if vid.stem == "2":
                raise batch.NoValidHand("no track")
            if vid.stem == "3":
                raise RuntimeError("CUDA out of memory")
            if vid.stem == "4":
                raise ValueError("bad clip")
            arrays = {}
            for side in ("left","right"):
                arrays[side+"_valid"] = np.array([side=="left"])
                arrays[side+"_joints_world"] = np.ones((1,21,3))
                arrays[side+"_verts_world"] = np.ones((1,778,3))
            save_stage_npz(root/(vid.stem+".npz"),arrays,{"video_name": vid.stem})
        for shard in range(2):
            args.shard_id = shard
            batch.run_batch(clips[shard::2],worker,3,args,root)
        (root/"6.npz").write_bytes(b"broken")
        calls.clear()
        args.shard_id = 0
        batch.run_batch(clips[::2],worker,3,args,root)
        assert calls == ["2","4","6"]
        batch.merge(root,3,2)
        results = json.loads((root/"stage3_report.json").read_text())
        assert results["counts"] == {"OK":4,"ERROR":1,"NO_VALID_HAND":1,"OOM":1,"RESUMED":1}
        assert not (root/"2.npz").exists()


if __name__ == "__main__":
    test_recover()
    test_resume()
    print("Batch checks passed")
