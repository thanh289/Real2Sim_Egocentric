"""Regression checks for NB4 event selection and motion measurements."""
import numpy as np
from real2sim_ego.utils.motion_quality import hand_motion
from real2sim_ego.utils.transport import classify_events


def test_lift():
    p = np.zeros((70,3))
    p[:,2] = .04
    p[11:18,0] = np.linspace(0,.2,7)
    p[18:,0] = .2
    p[12:14,2] += [.017,.014]
    p[61:64,2] += .016
    events = [dict(grasp_frame=4,transport_frame=11,place_frame=65)]
    classify_events(p,np.tile(np.eye(3),(70,1,1)),np.ones((70,2)),events,
                    dict(geom_kind="ellipsoid",collision_half_extents=[.04]*3),15)
    assert events[0]["lift_frame"]==12


def test_smoothness():
    x = np.zeros((10,21,3))
    x[4:,8,0] = .07
    x[7:,:,0] += 5
    a = dict(obj_pos_world=np.zeros((10,3)))
    for side in ("left","right"):
        a[side+"_valid"] = (np.arange(10)!=6)
        a[side+"_joints_world"] = x
    report = hand_motion(a,[dict(grasp_frame=1,place_frame=4,task_end_frame=9)],15)
    for phase in report["left"].values():
        assert phase["wrist"]["max_step_mm"]==0
        assert phase["fingertips"]["peak_frame"]==4
        assert np.isclose(phase["fingertips"]["max_step_mm"],70)
        assert phase["fingertips"]["peak_joint"]==8


if __name__=="__main__":
    test_lift()
    test_smoothness()
    print("P5.0 checks passed")
