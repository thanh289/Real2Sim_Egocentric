"""P3 regression tests, CPU only. Run as a script or via pytest."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
from real2sim_ego.utils.placement import segment, settle, report


def test_release_and_regrasp():
    p = np.zeros((27,3))
    p[:,2] = .06
    p[4:10,2] += .09
    p[8:,0] = .18
    p[19:,2] += .08
    palms = np.repeat(p[:,None],2,axis=1)
    palms[11:19,:,2] += .08
    flags = np.ones((len(p),2),np.uint8)
    asset = dict(geom_kind="open_box",collision_half_extents=[.12,.15,.06])
    def run(seen):
        return segment(p,flags,palms,flags.astype(bool),asset["collision_half_extents"],
                       "open_box",15,seen)
    active, states, rest, events = run(None)
    assert len(events)==2 and events[0]["place_frame"]==10
    assert events[1]["task_end_frame"] is None
    assert rest[10:19].all() and not active[10:19].any()
    assert flags.all() and active[19:].all() and states[19]=="TRANSPORT"
    assert not run(np.zeros(len(p),bool))[2].any()
    r = Rotation.from_euler("ZYX",[.6,.2,.1]).as_matrix()[None].repeat(len(p),0)
    out = p.copy()
    settle(out,r,p,rest,events,asset)
    assert np.allclose(r[14],Rotation.from_euler("z",.6).as_matrix())
    assert np.allclose(out[19:],p[19:]) and r[19,2,2]<.99
    q = report(out,r,p,events,asset,np.full(len(p),"mask_centroid"))
    assert q["placement_success"] is None and q["rotation_fallback_ratio"]==1
    palms[:] = p[:,None]
    assert not run(None)[2].any()  # No independent motion or contact loss.


def test_tracker_api():
    import torch
    from real2sim_ego.stages.stage4_asset_track_opt import track_points_2d_spatracker_or_flow
    class Fake:
        def eval(self):
            return self

        def to(self,device):
            assert device=="cuda:1"  # Upstream to() returns None.

        def __call__(self,video,**kw):
            assert video.shape==(3,3,8,8) and kw["queries"].shape==(2,3)
            assert kw["depth"].shape==(3,8,8) and kw["extrs"].shape==(3,4,4)
            return (None,)*5+(torch.ones(3,2,3),torch.ones(3,2,1),None,None)
    provider = SimpleNamespace(Predictor=SimpleNamespace(from_pretrained=lambda name:Fake()))
    mask = np.ones((3,8,8),bool)
    info = {}
    with patch.dict(sys.modules,{"models.SpaTrackV2.models.predictor":provider}), \
         patch.object(torch.cuda,"device",return_value=nullcontext()), \
         patch.object(torch.cuda,"is_bf16_supported",return_value=False):
        tracks, vis = track_points_2d_spatracker_or_flow(
            np.zeros((3,8,8,3),np.uint8),np.ones((2,2)),mask,~mask,
            "spatracker_v2","test","cuda:1",info,
            (mask.astype(float),np.tile(np.eye(3),(3,1,1)),np.tile(np.eye(4),(3,1,1)),mask))
    assert info["tracker"]=="spatracker_v2" and tracks.shape==(3,2,2) and vis.all()


if __name__=="__main__":
    test_release_and_regrasp()
    test_tracker_api()
    print("P3 checks passed")
