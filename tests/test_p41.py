"""P4.1 checks without tracker weights or GPU."""
import numpy as np
from scipy.spatial.transform import Rotation
from real2sim_ego.utils.spa_memory import resize_rgbd, run_profiles
from real2sim_ego.utils.release import clear_rim
from real2sim_ego.utils.transport import validate_releases
from real2sim_ego.utils.placement import settle


def test_memory():
    import torch
    frames = np.zeros((3,72,96,3),np.uint8)
    depth = np.ones((3,72,96))
    poses = np.tile(np.eye(4),(3,1,1))
    intr = np.tile(np.eye(3),(3,1,1))
    intr[:,0,2] = 47.5
    valid = depth>0
    seeds = np.tile([47.5,35.5],(256,1))
    rgbd = depth,intr,poses,valid
    frames2,uv,(d,k,p,v),ratio,offset = resize_rgbd(frames,seeds,rgbd,64)
    assert frames2.shape==(3,48,64,3) and d.shape==v.shape==(3,48,64)
    assert np.allclose((uv-offset)/ratio,seeds) and np.allclose(k[:,0,2],31.5)
    assert np.array_equal(p,poses) and intr[0,0,2]==47.5
    diag = {}
    def fake(frames,queries,*args):
        if len(queries)>64:
            raise torch.cuda.OutOfMemoryError("simulated")
        return len(queries)
    assert run_profiles(fake,frames,seeds,valid,~valid,"fake","cpu",rgbd,diag)==64
    assert [s["status"] for s in diag["spa_attempts"]]==["oom","oom","ok"]


def test_release():
    import mujoco
    n = 6
    p = np.tile([0.,0.,.05],(n,1))
    r = np.tile(np.eye(3),(n,1,1))
    asset = dict(geom_kind="open_box",collision_half_extents=[.1,.1,.05])
    hand = np.zeros((n,21,3))
    hand[:,:,0] = np.linspace(.17,.05,21)
    hand[:,:,2] = .055
    valid = np.ones(n,bool)
    hold = np.array([1,1,0,0,0,0])
    events = [dict(grasp_frame=0,place_frame=2,release_frame=5)]
    out = clear_rim(hand,hand,valid,hold,p,r,asset,events)
    assert np.array_equal(out[:2],hand[:2])
    assert np.allclose(np.linalg.norm(np.diff(out,axis=1),axis=2),.006)
    assert (np.maximum(out[2:,:,0],out[2:,:,2])>.106).all()
    # A lost contact flag while carrying should not let a finger cross the wall.
    dropped = hold.copy()
    dropped[1] = 0
    corrected = clear_rim(hand,hand,valid,dropped,p,r,asset,events)
    assert corrected[1,:,0].min()>.11 and dropped[1]==0
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><geom type="plane" size="1 1 .01"/>
    <body><freejoint name="object_freejoint"/><geom type="sphere" size=".05"/></body>
    </worldbody></mujoco>""")
    p[-2,0] = -.07
    arrays = dict(obj_pos_world=p,obj_rot_world=r,obj_quat_wxyz=np.tile([1.,0.,0.,0.],(n,1)))
    checks = validate_releases(model,arrays,dict(events=events,fps=15))
    assert checks["physics_checks"][0]["physics_stable"] and not checks["physics_stable"]
    r[2] = Rotation.from_euler("x",60,degrees=True).as_matrix()
    settle(p,r,p.copy(),hold==0,events,asset,15)
    assert events[0]["rest_limited"] and events[0]["rest_adjustment_deg"]<=36.01


if __name__=="__main__":
    test_memory()
    test_release()
    print("P4.1 checks passed")
