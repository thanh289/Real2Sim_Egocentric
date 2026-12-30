"""CPU regression for the visual-only MANO layer. No GL context or MANO files."""
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from real2sim_ego.stages.stage5_mujoco_export import generate_mujoco_mjcf_xml, set_mujoco_frame_state
from real2sim_ego.utils.hand_skin import skin_arrays, visual_model


def test_skin():
    rng = np.random.default_rng(3)
    raw = rng.normal(size=(3,21,3))*.03
    raw[:,0] = 0
    v = np.array([[0,0,.02],[.02,0,0],[0,.02,0],[-.02,-.02,-.02]])
    verts = np.tile(v, (3,1,1))
    verts[2] = np.nan
    rot = np.array([[0.,1,0],[-1,0,0],[0,0,1]])
    fitted = raw @ rot + np.array([0.,.1,.2])
    a = dict(left_valid=np.ones(3, bool), right_valid=np.zeros(3, bool),
             left_joints_world=raw, right_joints_world=raw,
             left_verts_world=verts, obj_pos_world=np.tile([0,0,.03],(3,1)),
             obj_quat_wxyz=np.tile([1,0,0,0],(3,1)))
    assert not skin_arrays(a,"left",fitted)
    a["faces_left"] = np.array([[2,1,0],[3,0,1],[1,2,3],[2,0,3]])
    a.update(skin_arrays(a,"left",fitted))
    a["left_joints_world"] = fitted
    assert np.allclose(a["left_skin_local"][:2], v @ rot, atol=1e-5)
    assert a["left_skin_valid"].tolist() == [True,True,False]
    a["left_skin_local"][1,0,2] += .01
    with TemporaryDirectory() as tmp:
        xml = Path(tmp)/"scene.xml"
        asset = dict(geom_kind="box", collision_half_extents=[.03]*3, visual_half_extents=[.03]*3)
        xml.write_text(generate_mujoco_mjcf_xml("test",asset,a["obj_pos_world"][0],
                       a["obj_quat_wxyz"][0], Path(tmp)),encoding="utf8")
        m = visual_model(xml,a)
        base = visual_model(xml,a,"skeleton")
        assert m.nskin == 1 and base.nskin == 0 and m.ngeom == base.ngeom
        assert np.array_equal(m.geom_contype,base.geom_contype)
        assert np.array_equal(m.geom_conaffinity,base.geom_conaffinity)
        d = mujoco.MjData(m)
        scene = mujoco.MjvScene(m,maxgeom=500)
        for t in (0,1,2,0):
            set_mujoco_frame_state(m,d,a,t)
            mujoco.mjv_updateScene(m,d,mujoco.MjvOption(),None,mujoco.MjvCamera(),
                                   mujoco.mjtCatBit.mjCAT_ALL,scene)
            assert m.geom("left_jgeom_00").rgba[3] == (t == 2)
            assert m.skin_rgba[0,3] == (t != 2)
            if t != 2:
                assert np.allclose(scene.skinvert.reshape(-1,3),
                                   a["left_skin_local"][t]+fitted[t,0],atol=1e-6)


if __name__ == "__main__":
    test_skin()
    print("Hand skin checks passed")
