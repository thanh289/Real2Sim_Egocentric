"""Controlled projection, topology and proxy tests for NB2d."""
import json
import unittest

import numpy as np
import trimesh

from real2sim_ego.scene_assets import _backing, _primitives, _select
from real2sim_ego.utils.cloud_quality import component_labels
from real2sim_ego.utils.surface_repair import _small_gaps, split_regions, trim_pinches


K = np.array([[500.,0.,40.],[0.,500.,40.],[0.,0.,1.]])
CAMERA = np.eye(4)
CAMERA[2,3] = 1.
Y,X = np.mgrid[:80,:80]
MASK = (X>5)&(X<75)&(Y>5)&(Y<75)


def select(mask, depth, pitch=.002, sampled=None, grade="mesh_candidate"):
    y,x = np.where(mask if sampled is None else sampled)
    z = depth[y,x]
    points = np.column_stack([(x-40)*z/500,(y-40)*z/500,z-1])
    rgb = np.full(points.shape,[20,100,180],np.uint8)
    info = dict(physical_type="rigid",geometry_grade=grade,reasons=[])
    mesh,result = _select(points,rgb,component_labels(points,pitch),pitch,CAMERA,K,mask,info,{})
    json.dumps(result,allow_nan=False)
    return mesh,result


class RepairTests(unittest.TestCase):
    def test_pinched_vertex_is_trimmed_without_coincident_walls(self):
        vertices = np.array([[0,0,0],[1,0,0],[0,-1,0],[-1,0,0],[0,1,0]],float)*.01
        mesh = trimesh.Trimesh(vertices=vertices,faces=[[0,1,2],[0,3,4]],
                               vertex_colors=np.full((5,3),75,np.uint8),process=False)
        self.assertEqual(_backing(mesh,CAMERA,.002)[1],"nonmanifold_boundary")
        fixed,n = trim_pinches(mesh)
        self.assertEqual(n,1)
        self.assertEqual(fixed.body_count,2)
        self.assertTrue((fixed.visual.vertex_colors[:,:3]==75).all())
        shell, reason = _backing(fixed,CAMERA,.002)
        self.assertIsNone(reason)
        self.assertTrue(shell.is_volume)
        self.assertEqual(len(np.unique(shell.vertices,axis=0)),len(shell.vertices))
        self.assertGreater(fixed.area/mesh.area,.97)

    def test_enclosed_micro_gap_only(self):
        keep = np.array([False,True,True,True])
        adjacent = np.array([[1,2,3],[0,-1,-1],[0,-1,-1],[0,-1,-1]])
        allowed = np.ones(4,bool)
        self.assertTrue(_small_gaps(keep,allowed,adjacent).all())
        allowed[0] = False
        self.assertFalse(_small_gaps(keep,allowed,adjacent)[0])
        adjacent[0,1] = -1
        self.assertFalse(_small_gaps(keep,~keep,adjacent)[0])

    def test_recover_nonuniform_sampling(self):
        sample = MASK & ((X<30)|((X%4==0)&(Y%4==0)))
        mesh,report = select(MASK,np.ones_like(X,float),.004,sample)
        self.assertTrue(mesh.is_volume)
        self.assertEqual(report["kind"],"rigid_shell")
        self.assertEqual(report["selected"],"adaptive")
        before = report["attempts"][0]["main_fit"]
        self.assertLess(before["mask_coverage"],.55)
        chosen = next(a for a in report["attempts"] if a["method"]==report["selected"])
        self.assertGreater(chosen["main_fit"]["mask_coverage"],.9)

    def test_noisy_recess_and_closed_export(self):
        r = ((X-40)**2+(Y-40)**2)/32**2
        depth = 1.-r*.02+np.random.default_rng(3).normal(0,.003,X.shape)
        mesh,report = select(r<1,depth)
        self.assertTrue(mesh.is_volume)
        self.assertEqual(report["baseline_result"],"nonmanifold_boundary")
        self.assertEqual(report["kind"],"rigid_shell")
        choice = next(a for a in report["attempts"] if a["method"]==report["selected"])
        self.assertEqual("check_extra_openings" in report["reasons"],mesh.euler_number<2)
        self.assertLess(choice["topology"]["excess_holes"],report["attempts"][0]["topology"]["excess_holes"])
        self.assertTrue(any(a["trimmed_vertices"]>0 for a in report["attempts"]))
        self.assertTrue(any(a["restored_faces"]>0 for a in report["attempts"]))
        self.assertGreater(mesh.vertices[np.linalg.norm(mesh.vertices[:,:2],axis=1)<.007,2].min(),-.012)
        self.assertTrue((mesh.visual.vertex_colors[:,:3]==[20,100,180]).all())

    def test_depth_cliff_and_mask_void_survive(self):
        depth = np.ones_like(X,float)
        depth[:,40:] += .05
        mesh,report = select(MASK,depth)
        self.assertEqual(report["kind"],"surface_proxy")
        self.assertEqual(mesh.body_count,2)
        self.assertLess(np.ptp(mesh.triangles[:,:,2],axis=1).max(),.001)
        aperture = MASK & ~((Y==39)&(X==39))
        mesh,report = select(aperture,np.ones_like(depth))
        self.assertTrue(mesh.is_volume)
        self.assertEqual(mesh.euler_number,0)
        self.assertEqual(report["mask_holes"],1)
        self.assertNotIn("check_extra_openings",report["reasons"])

    def test_thin_parts_are_separate_and_tapered(self):
        x = np.repeat(np.linspace(-.1,.1,80),8)
        theta = np.tile(np.arange(8)*np.pi/4,80)
        r = .004+.05*(x+.1)
        p = np.column_stack([x,r*np.sin(theta),r*np.cos(theta)])
        mesh,kinds = _primitives(p,np.full(p.shape,75,np.uint8),np.zeros(len(p),int),.002)
        self.assertEqual(kinds,["tapered_shaft"])
        self.assertTrue(mesh.is_volume)
        narrow = mesh.vertices[mesh.vertices[:,0]<-.07,1]
        wide = mesh.vertices[mesh.vertices[:,0]>.07,1]
        self.assertGreater(np.ptp(wide),1.5*np.ptp(narrow))
        mask = (Y==40)&(X!=40)
        pts = np.column_stack([(np.arange(80)-40)/500,np.zeros((80,2))])
        labels = split_regions(pts,np.zeros(80,int),CAMERA,K,mask)
        self.assertNotEqual(labels[39],labels[41])
        self.assertEqual(labels[40],-1)

    def test_proxy_grade_cannot_be_promoted_by_repair(self):
        mesh,report = select(MASK,np.ones_like(X,float),grade="proxy_only")
        self.assertEqual(report["kind"],"surface_proxy")
        self.assertFalse(mesh.is_watertight)


if __name__=="__main__":
    unittest.main()
