"""Local P4 tests. No network or GPU required."""
import sys
from types import ModuleType
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.spatial.transform import Rotation
from real2sim_ego.utils.transport import classify_events, select_hands, release_test, resting_rotation


def test_transport():
    pos = np.zeros((22,3))
    pos[:,2] = .035
    pos[3:14,0] = np.arange(11)*.018
    pos[14:,0] = .18
    hands = np.repeat(pos[:,None],2,axis=1)
    valid = np.ones((len(pos),2), bool)
    conf = valid.astype(np.uint8)
    assert select_hands(pos,hands,valid,conf,15)[0].all()
    hands[:,0] = 0
    active, counts = select_hands(pos,hands,valid,conf,15)
    assert not active[:,0].any() and active[:,1].all()
    assert conf.all() and counts[1]>counts[0]
    r = np.tile(np.eye(3),(len(pos),1,1))
    asset = dict(geom_kind="ellipsoid",collision_half_extents=[.032,.04,.035])
    events = [dict(grasp_frame=0, transport_frame=5, place_frame=17)]
    pos[2,2] += .03  # one noisy sample is not a lift
    classify_events(pos,r,active,events,asset,15)
    assert events[0]["motion_type"]=="sliding"
    pos[7:12,2] += .016
    classify_events(pos,r,active,events,asset,15)
    assert events[0]["lift_frame"]==7 and events[0]["active_hand"]=="right"


def test_gravity():
    import mujoco
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <geom type="plane" size="1 1 .01"/>
      <body><freejoint name="object_freejoint"/>
        <geom type="ellipsoid" size=".06 .05 .03"/>
      </body>
    </worldbody></mujoco>""")
    r = Rotation.from_euler("y",.55).as_matrix()
    asset = dict(geom_kind="ellipsoid",collision_half_extents=[.06,.05,.03])
    def check(r):
        z = np.linalg.norm(r[2]*asset["collision_half_extents"])
        q = np.roll(Rotation.from_matrix(r).as_quat(),1)
        return release_test(model,[0,0,z],q)
    assert not check(r)["physics_stable"]
    assert check(resting_rotation(r,asset))["physics_stable"]


def test_compat():
    from real2sim_ego.utils.spa_compat import load_predictor,write_video
    tv = ModuleType("torchvision")
    tv.io = ModuleType("torchvision.io")
    predictor = ModuleType("models.SpaTrackV2.models.predictor")
    predictor.Predictor = object
    with patch.dict(sys.modules,{"torchvision":tv,"torchvision.io":tv.io,predictor.__name__:predictor}):
        assert load_predictor() is object and tv.io.write_video is write_video
        tv.io.write_video = object
        load_predictor()
        assert tv.io.write_video is object
    with TemporaryDirectory() as d:
        path = Path(d)/"probe.mp4"
        write_video(path,np.zeros((3,32,32,3),np.uint8),15)
        assert path.stat().st_size>100


if __name__=="__main__":
    test_transport()
    test_gravity()
    test_compat()
    print("P4 checks passed")

