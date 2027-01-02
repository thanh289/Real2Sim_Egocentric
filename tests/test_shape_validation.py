"""Independent views, measurable gains, and conservative promotion of visual geometry."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import trimesh

from real2sim_ego.shape_completion import _similarity, square_crop, native_crops, compare_surface
from real2sim_ego.shape_validation import raster_depth, evaluate, choose, rebuild
from real2sim_ego.stages.stage2e_completion import _select_visual
from test_scene_geometry import example


def rectangle(left, right, z):
    return trimesh.Trimesh(np.array([[left,-.2,z],[right,-.2,z],[right,.2,z],[left,.2,z]]),
                           [[0,1,2],[0,2,3]],process=False)


def setup_views():
    K = np.array([[100.,0,50],[0,100.,40],[0,0,1]])
    mask = np.zeros((81,101),bool)
    mask[20:61,20:81] = True
    return dict(cam=np.stack([np.eye(4)]*2),K=np.stack([K]*2),
                mask=np.stack([mask]*2),depth=np.stack([mask*1.]*2),
                hidden=np.zeros((2,81,101),bool),frame=np.array([4,10]))


class ValidationTests(unittest.TestCase):
    def test_similarity_rotation_and_reflection(self):
        src = np.random.default_rng(100).normal(size=(80,3))
        R = cv2.Rodrigues(np.array([.25,.38,-.19]))[0]
        dst = src@R.T*.41+[1.,2.,3.]
        Q,s,t = _similarity(src,dst,.44)
        np.testing.assert_allclose(Q,R,atol=1e-7)
        np.testing.assert_allclose(t,[1,2,3])
        self.assertAlmostEqual(s,.41)
        Q,s,_ = _similarity(src,-dst,.44)
        self.assertGreater(np.linalg.det(Q),.99)
        self.assertGreater(s,0.)

    def test_alpha_and_native_rgb(self):
        mask = np.zeros((24,36),bool)
        mask[5:18,9:26] = True
        image = np.zeros((24,36,3),np.uint8)
        image[~mask] = [255,0,0]
        image[mask] = [0,180,230]
        crop = square_crop(image,mask)
        self.assertFalse(crop[:,:,0].any())
        self.assertTrue(((crop[:,:,3]>0)&(crop[:,:,3]<255)).any())
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            writer = cv2.VideoWriter(str(p/"test.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),15,(72,48))
            writer.write(np.zeros((48,72,3),np.uint8))
            writer.write(np.full((48,72,3),198,np.uint8))
            writer.release()
            info = {}
            native_crops(p/"test.mp4",{1:[(p/"crop.png",mask,info,None,[])]})
            self.assertEqual(info["crop_resolution"],[72,48])
            self.assertGreater(cv2.imread(str(p/"crop.png"))[256,256,0],180)

    def test_held_pixels_and_depth_cannot_change_training_cloud(self):
        frames,d,_,K,masks,hands,row,idx,target = example()
        def split():
            return rebuild(row,frames,masks,hands,hands,(d,K),idx,target,5)
        a = split()
        held = a["held"]
        frames[held] = 0
        masks[:,held] = False
        d[held] = .5
        K[held] *= .5
        b = split()
        self.assertFalse(set(a["data"]["orig_frame_indices"]) & set(idx[held]))
        for k in ("xyz_local","view_scores","rgb","T_ref_world_from_world","T_world_from_local"):
            np.testing.assert_allclose(a["data"][k],b["data"][k],equal_nan=True)

    def test_raster_keeps_nearest_face_and_ignores_occlusion(self):
        views = setup_views()
        mesh = rectangle(-.3,.3,1.)
        front = rectangle(-.1,.1,.8)
        both = trimesh.util.concatenate([front,mesh])
        z = raster_depth(both,np.eye(4),views["K"][0],(81,101))
        self.assertAlmostEqual(z[40,50],.8)
        self.assertAlmostEqual(z[40,25],1.)
        self.assertFalse(np.isfinite(z[1,0]))
        self.assertGreater(evaluate(both,views,.003)[0]["front_conflict"],.1)
        views["hidden"][:,:,40:60] = True
        views["mask"][views["hidden"]] = False
        views["depth"][views["hidden"]] = 0
        self.assertAlmostEqual(evaluate(mesh,views,.003)[0]["score"],1.)

    def test_selection_and_rejection_on_transfer(self):
        views = setup_views()
        control = rectangle(-.3,.1,1.)
        better = rectangle(-.3,.3,1.)
        pts = np.array([[x,y,1.] for x in np.linspace(-.25,.08,16) for y in np.linspace(-.15,.15,8)])
        m = dict(xyz=pts,extra=np.empty((0,3)),pitch=.005,cam=np.eye(4),
                 mask=views["mask"][0],hidden=views["hidden"][0],K=views["K"][0])
        fits = dict(control=compare_surface(control,m),multiview=compare_surface(better,m))
        scores = dict(control=evaluate(control,views,.005),multiview=evaluate(better,views,.005))
        self.assertEqual(choose(scores,fits)[0],"multiview")
        self.assertEqual(choose({k:v[:1] for k,v in scores.items()},fits)[0],"NB2d")
        self.assertEqual(choose(dict(scores,multiview=scores["control"]),fits)[0],"NB2d")
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            np.savez_compressed(p/"validation.npz",**views)
            np.savez_compressed(p/"observations.npz",pitch=.005)
            np.savez_compressed(p/"published.npz",**m)
            better.export(p/"multiview.ply")
            control.export(p/"control.ply")
            item = dict(protocol="holdout",models={},control_fit=fits["control"],multiview=fits["multiview"],
                        views=[0,1],contributors=[1],crop_frame=0,T_local_from_fit=np.eye(4).tolist(),
                        baseline_fit=dict(fits["control"],status="measured"),selected="NB2d")
            item["T_local_from_fit"][0][3] = .3
            _select_visual(p,item)
            self.assertEqual(item["decision"],"published_fit_regression")
            item["T_local_from_fit"][0][3] = 0.
            _select_visual(p,item)
            self.assertEqual(item["selected"],"multiview")
            self.assertTrue((p/"selected.ply").is_file())
            item["crop_frame"] = 4
            with self.assertRaisesRegex(ValueError,"Overlapping"):
                _select_visual(p,item)
