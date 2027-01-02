"""Offline NB2c tests with known RGB-D scenes, synthetic MP4 and real bundle layout."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

from real2sim_ego.io_schema import save_stage_npz, load_stage_npz
from real2sim_ego.scene_geometry import reconstruct, _align
from real2sim_ego.stages import stage2c_clouds as stage
from real2sim_ego.utils.cloud_registration import register, keyframes
from real2sim_ego.utils.cloud_quality import density_filter, fuse, _decision
from real2sim_ego.utils.scene_checks import check_camera


def example():
    n,h,w = 7,192,288
    frames = np.repeat(np.random.default_rng(7).integers(0,255,(1,h,w,3),np.uint8),n,axis=0)
    masks = np.zeros((2,n,h,w),bool)
    masks[0,:,65:125,62:122] = True
    masks[1,:,65:125,175:230] = True
    idx = np.arange(n)*2
    target = np.array([False]+[True]*5+[False])
    excluded = np.zeros((n,h,w),bool)
    depth = np.ones((n,h,w), np.float32)
    depth[masks[0]] = .78
    depth[masks[1]] = .84
    K = np.tile(np.array([[250.,0,w/2],[0,250.,h/2],[0,0,1]],np.float32),(n,1,1))
    objects = [dict(id="a",name="block",physical_type="rigid",mask_index=0),
               dict(id="b",name="sheet",physical_type="deformable",mask_index=1)]
    meta = dict(video="clip.mp4", width=w,height=h,fps=15.,instance_ids=["a","b"],
                semantic_result_id="scene",nb2_primary=None, status="OK", objects=objects,tracks=[])
    return frames, depth, depth>0, K, masks, excluded, meta, idx, target


class GeometryTest(unittest.TestCase):
    def test_two_objects_without_plane(self):
        args = example()
        arr, meta = reconstruct(*args)
        self.assertIsNone(meta["support_plane"])
        self.assertEqual(meta["trusted_frames"],5)
        rigid = meta["objects"][0]
        self.assertGreater(rigid["aligned_views"],1)
        # Identical images provide no additional surface evidence.
        self.assertEqual(rigid["fused_views"],1)
        self.assertEqual(rigid["fusion"]["decision"],"no_useful_views")
        self.assertEqual(meta["objects"][1]["fused_views"],1)
        self.assertEqual(rigid["geometry_grade"],"mesh_candidate")
        self.assertEqual(meta["objects"][1]["geometry_grade"],"proxy_only")
        self.assertEqual(set(arr["scene_labels"]),{-1,0,1})
        self.assertNotIn(meta["anchor_index"], (0,6))
        np.testing.assert_allclose(arr["T_world_from_local"][:,2,3],[.78,.84],atol=.001)
        self.assertLess(arr["T_world_from_local"][0,0,3],arr["T_world_from_local"][1,0,3])
        self.assertTrue(np.isnan(arr["observed_centers_world"][:,0]).all())
        self.assertEqual(arr["offsets"][-1],len(arr["rgb"]))
        json.dumps(meta,allow_nan=False)

    def test_supported_plane_requires_contact(self):
        args = example()
        args[1][:,65:125,62:122] = np.linspace(.90,1.,60)[None,:,None]
        _, meta = reconstruct(*args,max_views=1)
        self.assertEqual(meta["support_plane"]["near_ids"],["a"])
        _, meta = reconstruct(*args,support=False)
        self.assertIsNone(meta["support_plane"])

    def test_disjoint_unlocalized_views_are_not_combined(self):
        args = example()
        args[0][:] = 0
        args[4][0,3:] = False
        args[4][1,:4] = False
        arr, meta = reconstruct(*args)
        self.assertEqual(meta["trusted_frames"],1)
        self.assertCountEqual([o["status"] for o in meta["objects"]],["WORLD","CAMERA_ONLY"])
        self.assertEqual(len(set(arr["scene_labels"])),2)
        self.assertTrue(np.isnan(arr["T_world_from_cam"][~arr["camera_valid"]]).all())
        self.assertTrue(np.isnan(arr["T_world_from_local"]).any())
        self.assertTrue((arr["sample_counts"].sum(1) > 0).all())
        self.assertTrue(np.isnan(arr["observed_centers_world"][:,~arr["camera_valid"]]).all())

    def test_invalid_depth_and_late_visibility(self):
        args = example()
        args[4][0,:3] = False
        args[1][args[4][1]] = np.nan
        arr,meta = reconstruct(*args)
        self.assertGreaterEqual(meta["objects"][0]["ref_index"],3)
        self.assertEqual(meta["objects"][1]["status"],"NO_DEPTH")
        self.assertEqual(meta["objects"][1]["geometry_grade"],"insufficient")
        self.assertTrue(np.isfinite(arr["xyz_local"]).all())
        self.assertTrue(np.isfinite(arr["scene_xyz"]).all())

    def test_untextured_object_falls_back(self):
        args = example()
        args[0][args[4][0]] = 128
        arr,meta = reconstruct(*args)
        self.assertEqual(meta["objects"][0]["fused_views"],1)
        self.assertTrue(meta["objects"][0]["registrations"])

    def test_rigid_translation(self):
        frames,depth,valid,K,masks,*_ = example()
        def view(dx):
            mask = np.roll(masks[0,1],dx,axis=1)
            y,x = np.where(mask)
            xyz = np.column_stack(((x-144)/250,(y-96)/250,np.ones(len(x))))
            return dict(gray=np.roll(frames[1,:,:,0],dx,axis=1),mask=mask,depth=np.ones_like(depth[1]),
                        K=K[1],pose=np.eye(4),points=xyz)
        T, info = register(view(5),view(0))
        self.assertEqual(info["reason"],"accepted")
        np.testing.assert_allclose(T[:3,3],[-.02,0.,0.],atol=.002)
        T, info = register(view(60),view(0),[view(dx) for dx in (48,36,24,12)])
        self.assertEqual(info["reason"],"accepted")
        np.testing.assert_allclose(T[:3,3],[-.24,0.,0.],atol=.002)

    def test_wide_flat_surface_is_connected_after_subsampling(self):
        h,w = 576,768
        mask = np.zeros((1,1,h,w),bool)
        mask[0,0,160:460,40:400] = True
        K = np.array([[[600.,0,w/2],[0,600.,h/2],[0,0,1]]])
        depth = np.ones((1,h,w),np.float16)
        depth[mask[0]] = .8
        meta = dict(video="plane.mp4",objects=[dict(id="x",physical_type="rigid")])
        arr,report = reconstruct(np.zeros((1,h,w,3),np.uint8),depth,depth>0,K,mask,
                                 np.zeros_like(depth,bool),meta,np.array([0]),np.array([True]))
        obj = report["objects"][0]
        self.assertEqual(obj["quality_flags"],[])
        self.assertGreater(obj["surface"]["largest_fraction"],.99)
        self.assertGreater(obj["surface"]["coverage"],.98)
        self.assertLessEqual(len(arr["xyz_local"]),12000)

    def test_depth_drift_and_rejection(self):
        args = example()
        args[1][3] *= 1.10
        args[1][4] *= 2
        original = args[1].copy()
        arr, meta = reconstruct(*args, max_views=1)
        self.assertAlmostEqual(arr["depth_scale"][3], 1/1.10, places=3)
        self.assertFalse(arr["camera_valid"][4])
        self.assertTrue(arr["camera_valid"][5])
        np.testing.assert_allclose(args[1],original)

    def test_empty_scene(self):
        args = list(example())
        args[4] = args[4][:0]
        args[6].update(objects=[], instance_ids=[])
        arr, meta = reconstruct(*args)
        self.assertEqual(meta["objects"],[])
        self.assertEqual(arr["offsets"].tolist(),[0])
        self.assertEqual(set(arr["scene_labels"]),{-1})

    def test_multiple_local_surfaces(self):
        args = example()
        depth = args[1]
        depth[:,:,150:] = 1.3
        depth[:,65:125,62:122] = np.linspace(.90,1.,60)[None,:,None]
        depth[:,65:125,175:230] = np.linspace(1.17,1.3,60)[None,:,None]
        _,meta = reconstruct(*args,max_views=1)
        self.assertEqual(len(meta["support_planes"]),2)
        self.assertCountEqual([p["near_ids"] for p in meta["support_planes"]],[["a"],["b"]])
        self.assertTrue(all(0 < p["confidence"] <= 1 for p in meta["support_planes"]))
        json.dumps(meta,allow_nan=False)
        # One instant of near-contact must not produce a support constraint.
        depth[2:,65:125,62:122] = .72
        _,meta = reconstruct(*args,max_views=1)
        self.assertEqual([p["near_ids"] for p in meta["support_planes"]],[["b"]])

    def test_fragmentation_and_occlusion_are_local(self):
        args = example()
        args[4][0,:,:,80:104] = False
        args[5][:,65:125,80:104] = True
        arr, meta = reconstruct(*args, max_views=1)
        a,b = meta["objects"]
        self.assertEqual(a["quality"], "limited")
        self.assertIn("fragmented",a["quality_flags"])
        self.assertIn("possible_occlusion",a["quality_flags"])
        self.assertGreater(a["point_count"],100)
        self.assertEqual(b["quality"],"single_view")
        self.assertEqual(b["quality_flags"],[])
        self.assertTrue(np.all(np.diff(arr["offsets"])>0))

    def test_consistency_only_for_rigid_objects(self):
        args = example()
        for i in (0,1):
            args[4][i,2:4,:95,:] = False
            args[4][i,2:4,100:,:] = False
        _, meta = reconstruct(*args,max_views=1)
        a,b = meta["objects"]
        self.assertIn("unstable_visible_size",a["quality_flags"])
        self.assertNotIn("unstable_visible_size",b["quality_flags"])

    def test_background_conflict_and_real_motion(self):
        _,depth,valid,K,_,blocked,_,idx,target = example()
        depth[:] = 1.
        poses = np.tile(np.eye(4),(7,1,1))
        poses[3,0,3] = .06
        geom = dict(T_world_from_cam=poses,intrinsics_px=K,camera_valid=np.ones(7,bool),
                    depth_residual=np.zeros(7))
        checks = check_camera(geom,depth,valid,blocked,target,1,idx)
        self.assertIn(int(idx[3]),checks["spike_frames"])
        self.assertFalse(checks["suspect_frames"])
        depth[3] = 1.2
        checks = check_camera(geom,depth,valid,blocked,target,1,idx)
        self.assertEqual([int(idx[3])],checks["suspect_frames"])
        self.assertFalse(geom["fusion_valid"][3])
        self.assertTrue(geom["camera_valid"][3])

    def test_keyframe_quality_and_direction(self):
        scores = np.array([1.,.99,.94,.1,.98])
        centers = np.tile([0.,0.,1.],(5,1))
        poses = np.tile(np.eye(4),(5,1,1))
        poses[2,0,3] = .4
        views = keyframes(np.arange(5),0,scores,centers,poses,3)
        self.assertEqual(views,[2,4])

    def test_retry_chain_and_gap(self):
        frames,depth,valid,_,masks,_,_,idx,_ = example()
        src, dst = dict(t=5),dict(t=1)
        usable = np.ones(7,bool)
        with patch("real2sim_ego.scene_geometry.register",side_effect=[
                (None,dict(reason="few_matches")), (np.eye(4),dict(reason="accepted")),
                (None,dict(reason="few_matches"))]) as matcher:
            T, info = _align(src,dst,masks[0],frames,valid,depth,usable,idx)
            np.testing.assert_allclose(T,np.eye(4))
            self.assertEqual(info["via"],[8,6,4])
            usable[3] = False
            T,info = _align(src,dst,masks[0],frames,valid,depth,usable,idx)
            self.assertIsNone(T)
            self.assertEqual(matcher.call_count,3)

    def test_isolated_outliers_and_surface_gain(self):
        grid = np.mgrid[-20:20,-20:20].reshape(2,-1).T
        pts = np.column_stack([grid*.002,np.ones(len(grid))])
        noisy = np.vstack([pts,[.1,.15,1.5]])
        keep = density_filter(noisy,.002)
        self.assertTrue(keep[:-1].all())
        self.assertFalse(keep[-1])
        mask = np.zeros((60,60),bool)
        mask[10:50,10:50] = True
        base = pts.copy()
        base[::2,2] += .003
        rgb = np.zeros_like(pts,dtype=np.uint8)
        ref = dict(points=base,rgb=rgb,t=0,pose=np.eye(4),mask=mask,target_mask=mask,
                   K=np.array([[500.,0.,30],[0.,500.,30],[0.,0.,1.]]),depth=np.ones_like(mask,float))
        aligned = [(t,pts,rgb,dict(tolerance_m=.01)) for t in (1,2)]
        xyz,color,report = fuse(ref,aligned,np.zeros(3),.004)
        self.assertEqual(report["decision"],"fused")
        self.assertLess(report["validation"]["fused_m"],report["validation"]["single_m"])
        self.assertEqual(len(color),len(xyz))
        bad = [(1,pts+[0,0,.1],rgb,dict(tolerance_m=.01))]
        _,_,report = fuse(ref,bad,np.zeros(3),.004)
        self.assertEqual(report["used_frames"],[0])

        # A conflicting parallel surface spoils the full set but not the two good views.
        bad_info = dict(tolerance_m=.024)
        comparison = {}
        valid = [(t,pts,rgb,dict(tolerance_m=.01)) for t in (1,2)]
        _,_,result = fuse(ref,valid+[(3,pts+[0,0,.013],rgb,bad_info)],
                          np.zeros(3),.004,comparison)
        self.assertEqual(result["used_frames"],[0,1,2])
        self.assertEqual(result["attempts"][0]["decision"],"regression")
        self.assertEqual(bad_info["fusion"],"pruned")
        self.assertEqual(set(comparison),{"single","candidate"})
        json.dumps(result,allow_nan=False)

    def test_adaptive_depth_requires_independent_gain(self):
        baseline = dict(depth_p90_m=.0002,precision=1.,coverage=.99,largest_fraction=.99)
        candidate = dict(baseline,depth_p90_m=.009,precision=.995)
        gain = dict(relative_gain=.32,improved=3,trials=4,single_m=.004,fused_m=.00272)
        def decision(values, validation):
            return _decision(baseline,values,validation,.003,1.)
        self.assertEqual(decision(candidate,gain)[0],"fused")
        self.assertEqual(decision(candidate,None)[0],"regression")
        self.assertEqual(decision(candidate,dict(gain,improved=1))[0],"regression")
        self.assertIn("silhouette_leak",decision(dict(candidate,precision=.92),gain)[1])
        self.assertIn("depth_disagreement",decision(dict(candidate,depth_p90_m=.025),gain)[1])

    def test_reference_prefers_complete_view_over_large_crop(self):
        frames,depth,valid,K,masks,hands,meta,idx,target = example()
        masks[0] = False
        masks[0,:,75:95,40:146] = True
        # An occluder hides most of the thin end, leaving a higher-area fragment.
        masks[0,2] = False
        masks[0,2,60:111,90:148] = True
        depth[:,60:130,35:150] = .78
        _,r = reconstruct(frames,depth,valid,K,masks,hands,meta,idx,target,max_views=1)
        self.assertNotEqual(r["objects"][0]["ref_index"],2)
        self.assertAlmostEqual(r["objects"][0]["reference"]["relative_span"],1.,places=2)

    def test_depth_provider_without_table_or_primary(self):
        import torch
        class Model:
            def infer(self, image):
                h, w = image.shape[1:]
                return dict(depth=torch.full((h,w),.75), mask=torch.ones(h,w),
                            intrinsics=torch.tensor([[1.,0.,.5],[0.,1.,.5],[0.,0.,1.]]))
        provider = stage.DepthProvider("cpu","fake")
        with patch("real2sim_ego.utils.moge.load_moge2_model",
                   return_value=Model()) as load:
            for _ in range(2):
                d, v, K = provider.infer(example()[0][:1])
                self.assertTrue(v.all())
                self.assertAlmostEqual(d[0,0,0],.75)
                self.assertAlmostEqual(K[0,0,2],144.)
            load.assert_called_once()


class Provider:
    model_id = "fake"
    def __init__(self):
        self.calls = 0

    def infer(self,frames):
        self.calls += 1
        return example()[1:4]


class BatchTest(unittest.TestCase):
    def test_parallel_cli_with_nb2_depth(self):
        frames, depth, valid, K, masks, hands, base, idx, target = example()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"out"
            rows = []
            for stem in ("one", "two"):
                meta = dict(base, video=stem+".mp4")
                if stem=="two":
                    meta.update(support_only=True,missing_boxes=["c"],
                                objects=[dict(o,reconstruction_role="interaction_support") for o in base["objects"]])
                writer = cv2.VideoWriter(str(root/meta["video"]), cv2.VideoWriter_fourcc(*"mp4v"), 30, (288,192))
                for frame in np.repeat(frames,2,axis=0):
                    writer.write(frame)
                writer.release()
                payload = dict(orig_frame_indices=idx, target_mask=target,
                               instance_masks_packed=np.packbits(masks,axis=-1))
                audit = save_stage_npz(root/"audit"/(stem+".npz"),dict(**payload,
                    left_masks_packed=np.packbits(hands,axis=-1),
                    right_masks_packed=np.packbits(hands,axis=-1)),meta)
                meta["audit_sha256"] = hashlib.sha256(audit.read_bytes()).hexdigest()
                rows.append(meta)
                save_stage_npz(root/"inventory"/(stem+".npz"),payload,meta)
                save_stage_npz(root/(stem+".npz"),dict(orig_frame_indices=idx,depth_maps=depth.astype(np.float16),
                    intrinsics_px=K,valid_depth_masks=np.packbits(valid,axis=-1)),dict(multi_object=meta))
            (root/"inventory_report.json").write_text(json.dumps(dict(clips=rows)),encoding="utf8")
            args = [sys.executable,"-B","-m","real2sim_ego.stages.stage2c_clouds",
                    "--videos",str(root),"--source",str(root),"--inventory_path",str(root),
                    "--out",str(out),"--device","cpu","--shards","2"]
            env = dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/"src"),OPENBLAS_NUM_THREADS="1")
            workers = [subprocess.Popen(args+["--shard",str(i)],env=env) for i in range(2)]
            self.assertEqual([p.wait(timeout=90) for p in workers],[0,0])
            summary = stage.finish(out,root,shards=2)
            self.assertEqual(summary["depth_sources"],{"NB2":2})
            self.assertEqual(summary["counts"],{"OK":1,"PARTIAL":1})
            self.assertEqual(summary["support_only_count"],1)
            self.assertEqual(summary["grade_counts"],{"mesh_candidate":2,"proxy_only":2})
            for stem in ("one","two"):
                arrays,meta = load_stage_npz(out/"scene3d"/(stem+".npz"))
                self.assertEqual(meta["video"],stem+".mp4")
                if stem=="two":
                    self.assertEqual(meta["status"],"PARTIAL")
                    self.assertEqual(meta["missing_boxes"],["c"])
                self.assertTrue(np.all(arrays["sample_counts"][:,target] > 0))
                with ZipFile(out/"scene3d"/(stem+"_ply.zip")) as archive:
                    self.assertEqual(set(archive.namelist()),{"scene.ply","local_0.ply","local_1.ply"})

    def test_zip_cache_resume_and_mismatches(self):
        frames, depth, valid, K, masks, hands, meta, idx, target = example()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"out"
            writer = cv2.VideoWriter(str(root/"clip.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),30,(288,192))
            for frame in np.repeat(frames,2,axis=0):
                writer.write(frame)
            writer.release()
            timeline = dict(orig_frame_indices=idx,target_mask=target)
            audit = save_stage_npz(root/"audit/clip.npz",dict(**timeline,
                 instance_masks_packed=np.packbits(masks,axis=-1),
                 left_masks_packed=np.packbits(hands,axis=-1),right_masks_packed=np.packbits(hands,axis=-1)),meta)
            meta["audit_sha256"] = hashlib.sha256(audit.read_bytes()).hexdigest()
            inv = save_stage_npz(root/"inventory/clip.npz",dict(**timeline,
                                 instance_masks_packed=np.packbits(masks,axis=-1)),meta)
            with ZipFile(root/"inv.zip","w") as z:
                z.writestr("inventory_report.json",json.dumps(dict(clips=[meta])))
                z.write(inv,"inventory/clip.npz")
            with ZipFile(root/"audit.zip","w") as z:
                z.write(audit,"stage2/audit/clip.npz")
            provider = Provider()
            def run(**kw):
                return stage.run(root,root/"audit.zip",root/"inv.zip",out,device="cpu",
                                 provider=provider,**kw)[0]
            self.assertEqual(run()["depth_source"],"MoGe-2")
            self.assertTrue(run()["resumed"])
            self.assertEqual(run(max_views=1)["depth_source"],"cache")
            self.assertEqual(provider.calls,1)
            summary = stage.finish(out,root/"inv.zip")
            self.assertEqual(summary["counts"],{"OK":1})
            with ZipFile(out/"scene3d/clip_ply.zip") as z:
                self.assertTrue(z.read("local_0.ply").startswith(b"ply"))
            with ZipFile(out/"scene_diagnostics.zip") as z:
                self.assertIn("clip.jpg",z.namelist())
            save_stage_npz(root/"clip.npz",dict(**timeline,depth_maps=depth,intrinsics_px=K,
                            valid_depth_masks=np.packbits(valid,axis=-1)),dict(multi_object=meta))
            prior = root/"prior"
            (out/"depth_cache").rename(prior)
            self.assertEqual(run(prior_dir=prior)["depth_source"],"prior_cache")
            self.assertEqual(run(legacy_dir=root)["depth_source"],"NB2")
            audit.write_bytes(b"wrong")
            row = stage.run(root,root,root/"inv.zip",out,device="cpu",provider=provider)[0]
            self.assertIn("SHA-256",row["error"])
            self.assertEqual(provider.calls,1)


if __name__ == "__main__":
    unittest.main()
