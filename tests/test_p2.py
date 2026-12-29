"""CPU regression tests for NB4 refinement and collision geometry."""
import tempfile
import numpy as np
import torch

from real2sim_ego.utils.grasp import BONES, refine, stabilize, surface
from real2sim_ego.utils.mesh_ops import build_tabletop_object_asset


def test_assets():
    xy = np.mgrid[-1:1:61j, -1:1:61j].reshape(2, -1).T
    radius = np.linalg.norm(xy, axis=1)
    fruit = np.c_[xy*.04, .04*(1+np.sqrt(np.maximum(0,1-radius**2)))]
    box = np.c_[xy*[.16,.11], np.where(abs(xy).max(1)>.8,.10,.01)]
    with tempfile.TemporaryDirectory() as d:
        assert build_tabletop_object_asset(fruit[radius<=1], d).geom_kind == 'ellipsoid'
        assert build_tabletop_object_asset(box, d).geom_kind == 'open_box'
    sdf = surface('open_box', [.16,.11,.05], None, 'cpu')
    center, floor, wall = sdf(torch.tensor([[0.,0.,0.],[0.,0.,-.047],[.157,0.,0.]]))
    assert center > .03 and floor < 0 and wall < 0


def test_pose():
    asset = dict(geom_kind='box', collision_half_extents=[.04,.04,.04])
    p = np.zeros((8,3))
    p[:,2] = .032
    r = np.tile(np.eye(3),(8,1,1))
    active = np.zeros((8,2),bool)
    active[:2,0] = True
    p,r = stabilize(p,r,active,asset,15)
    assert np.allclose(p[:,2], .04)
    joints = np.random.default_rng(1).normal(0,.003,(8,21,3)) + [.04,0,.045]
    valid = np.arange(8)!=3
    out = refine(joints,valid,active[:,0],p,r,asset,'cpu',steps=15)
    assert np.array_equal(out[3],joints[3])
    assert out[valid,:,0].mean()>joints[valid,:,0].mean()
    a,b = np.array(BONES).T
    def lengths(x):
        return np.linalg.norm(x[:,a]-x[:,b],axis=-1)
    np.testing.assert_allclose(lengths(joints),lengths(out),atol=1.e-6)


if __name__ == '__main__':
    test_assets()
    test_pose()
    print('P2 checks passed')
