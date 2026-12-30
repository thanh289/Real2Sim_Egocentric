"""NB3 input selection and real two-process resume, CPU only."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from real2sim_ego import nb3
from real2sim_ego.io_schema import save_stage_npz


def test_nb3():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        videos = root/"data/target_clips"
        stage2 = root/"input/stage2"
        stage3 = root/"stage3"
        videos.mkdir(parents=True)
        stage2.mkdir(parents=True)
        for i in range(4):
            (videos/f"{i}.mp4").touch()
        for i in range(2):
            (stage2/f"{i}.npz").touch()
            data = {}
            for side in ("left","right"):
                data[side+"_valid"] = np.ones(3,bool)
                data[side+"_verts_world"] = np.ones((3,778,3))
                data[side+"_joints_world"] = np.ones((3,21,3))
            save_stage_npz(stage3/f"{i}.npz", data, dict(video_name=str(i)))
        other = root/"older/stage2"
        other.mkdir(parents=True)
        (other/"unrelated.npz").touch()
        with patch.object(sys,"argv",["nb3","--input_root",str(root),"--out_dir",str(stage3)]):
            nb3.main()
        report = json.loads((stage3/"stage3_report.json").read_text())
        assert report["counts"] == {"RESUMED":2,"MISSING_INPUT":2}
        (other/"0.npz").touch()
        try:
            nb3.resolve_inputs(root)
        except ValueError as exc:
            assert "--stage2_dir" in str(exc)
        else:
            raise AssertionError("Ambiguous input should require an explicit path")
        assert nb3.resolve_inputs(root,stage2_dir=stage2)[3] == 2


if __name__ == "__main__":
    test_nb3()
    print("NB3 checks passed")
