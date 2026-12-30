import numpy as np
import torch
from real2sim_ego.utils.spa_ba import bundle_adjust

def test_ba():
    import unittest
    import sys
    from types import SimpleNamespace
    from unittest.mock import patch
    from real2sim_ego.utils.spa_ba import install
    try:
        import pycolmap
    except ImportError:
        raise unittest.SkipTest("Optional SpaTracker dependency pycolmap not installed")
    module = SimpleNamespace(ba_pycolmap=None)
    with patch.dict(sys.modules,{"models.SpaTrackV2.models.tracker3D.TrackRefiner":module}):
        install()
        assert module.ba_pycolmap is bundle_adjust
    rng = np.random.default_rng(1)
    pts = rng.uniform(-.5,.5,(80,3))
    pts[:,2] += 3.
    cam = np.tile(np.eye(4),(4,1,1))
    cam[:,0,3] = np.arange(4)*.18
    k = np.tile([[300.,0.,160.],[0.,305.,120.],[0.,0.,1.]],(4,1,1))
    def project(p,c):
        uv = (p-c[:,None,:3,3])@k.transpose(0,2,1)
        return uv[:,:,:2]/uv[:,:,2:]
    uv = project(pts,cam)
    noisy = pts+rng.normal(0,.012,pts.shape)
    x,K,C,M,U = [torch.tensor(a,dtype=torch.float32) for a in
                 (noisy[None,None],k[None],cam[None],np.ones((1,4,80)),uv[None])]
    c,p,intr = bundle_adjust(x,K,C,M,U,[240,320])
    err = np.abs(project(p.numpy(),c.numpy())-uv).mean()
    print('BA mean error px:',err)
    assert err<.01 and torch.allclose(c[0],C[0,0]) and torch.equal(K[0],intr)
    c,p,_ = bundle_adjust(x,K,C,M*0,U,[240,320])
    assert torch.equal(p,x[0,0]) and torch.equal(c,C[0])

if __name__=="__main__":
    test_ba()
