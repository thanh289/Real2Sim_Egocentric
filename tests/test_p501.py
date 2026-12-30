"""CPU-only regression tests for NB4 tracking and transport."""
import numpy as np
from scipy.spatial.transform import Rotation
from real2sim_ego.config import load_config
from real2sim_ego.utils.tracking_quality import assess, prefer_spa
from real2sim_ego.utils.transport import select_hands


def test_rotation():
    pos = np.tile([0., 0., .1], (7, 1))
    r = Rotation.from_euler("z", np.array([0, 50, 50, 6, 48, 48, 48])[:, None], degrees=True).as_matrix()
    diag = dict(sources=np.array(["initial", "kabsch", "mask_centroid", "kabsch",
                                  "kabsch", "mask_centroid", "hand_transport"]),
                inliers=np.array([0, 6, 0, 30, 7, 0, 0]),
                ratio=np.ones(7), rmse_mm=np.zeros(7))
    fixed, stats = assess(pos, r, diag, np.ones(7), [.1]*3, "open_box", 15)
    assert stats["repaired_frames"] == [1, 2, 4, 5, 6]
    assert np.allclose(fixed, Rotation.from_euler("z", np.array([0,2,4,6,6,6,6])[:, None], degrees=True).as_matrix())
    assert np.isclose(stats["max_speed_deg_s"], 750)
    diag["inliers"][:] = 30
    fast, stats = assess(pos, r, diag, np.ones(7), [.1]*3, "open_box", 15)
    assert np.allclose(fast, r) and not stats["repaired_frames"]
    assert prefer_spa(stats, dict(stats, score=stats["score"]+.1))[0]
    for change in [dict(rotation_jumps=list(range(5))), dict(below_table_fraction=.4),
                   dict(kabsch_fraction=.01), dict(score=stats["score"]+.01)]:
        challenger = dict(stats, score=stats["score"]+.1)
        challenger.update(change)
        assert not prefer_spa(stats, challenger)[0]


def test_rigid_fit():
    from types import SimpleNamespace
    from real2sim_ego.stages.stage4_asset_track_opt import estimate_object_6dof_trajectory
    asset = SimpleNamespace(center_world_0=np.array([.1, .1, 1.]), rot_world_0=np.eye(3))
    seeds = np.array([(i,j) for i in (4,10,16) for j in (4,10,16)], float)
    tracks = np.stack([seeds, seeds + [2,0]])
    tracks[1,-1] = [29,29]
    mask = np.ones((2,32,32), bool)
    diag = {}
    pos, _, _ = estimate_object_6dof_trajectory(
        asset, tracks, np.ones((2,9), bool), mask, ~mask, mask.astype(float), mask,
        np.stack([np.diag([100.,100.,1.])]*2), np.stack([np.eye(4)]*2),
        diagnostics=diag)
    assert np.allclose(pos[1], [.12,.1,1.])
    assert np.isclose(diag["ratio"][1], 8/9) and diag["rmse_mm"][1] < 1e-4


def test_secondary():
    p = np.zeros((20,3))
    p[:,0] = np.arange(len(p))*.02
    palms = np.repeat(p[:,None], 2, axis=1)
    valid = np.ones((20,2), bool)
    c = valid.astype(np.uint8)
    for n in (2,3,4):
        palms[:,0] = 0
        palms[3:3+4*n:4,0,0] = .06
        selected, counts = select_hands(p, palms, valid, c, 15)
        assert counts == [n,17], counts
        assert selected[:,1].all() and not selected[:,0].any()
    palms[:,0] = p
    c[6:,0] = 0
    assert np.array_equal(select_hands(p, palms, valid, c, 15)[0], c)


if __name__ == "__main__":
    assert load_config().stage4_asset_track_opt.tracker_backend == "flow_moge"
    test_rotation()
    test_rigid_fit()
    test_secondary()
    print("P5.0.1 checks passed")
