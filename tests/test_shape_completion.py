"""Synthetic occlusion, identity and CPU end-to-end tests for NB2e."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock
from zipfile import ZipFile

import cv2
import numpy as np
import trimesh

from real2sim_ego.io_schema import save_stage_npz
from real2sim_ego.completion_worker import _generate
from real2sim_ego.scene_geometry import reconstruct
from real2sim_ego.shape_completion import recover, fit_proposal, observed_mesh, compare_surface
from real2sim_ego.stages import stage2c_clouds, stage2d_assets, stage2e_completion as stage
from test_scene_geometry import example, Provider


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        args = example()
        self.frames,self.depth,_,_,self.masks,self.hands,_,_,_ = args
        self.data,self.meta = reconstruct(*args)
        self.meta.update(width=self.frames.shape[2])
        self.ref = self.meta["objects"][0]["ref_index"]
        self.gap = np.zeros(self.frames.shape[1:3],bool)
        self.gap[78:107,82:93] = True
        self.hands[self.ref] = self.gap
        self.frames[self.ref,self.gap] = [255,0,0]
        self.masks[0,self.ref,self.gap] = False
        self.depth[self.ref,self.gap] = .64
        self.data["ref_masks_packed"][0] = np.packbits(self.masks[0,self.ref],axis=-1)
        xyz = self.data["xyz_local"]
        # Remove the stripe from the original observations too.
        from real2sim_ego.shape_completion import project
        x,y,_,_ = project(xyz,self.data["T_world_from_local"][0],self.data["intrinsics_px"][self.ref],self.gap.shape)
        inside = self.gap[y,x] & (np.arange(len(xyz))<self.data["offsets"][1])
        self.data["offsets"][1:] -= inside.sum()
        for key in ("xyz_local","rgb"):
            self.data[key] = self.data[key][~inside]

    def recover(self,sparse=False):
        return recover(self.data,self.meta,0,self.frames,self.masks,self.hands,
                       None if sparse else self.depth)

    def test_measurements_only_and_positive_metric_scale(self):
        m,report,crop = self.recover()
        self.assertGreater(report["added_px"],.90*self.gap.sum())
        self.assertFalse((m["recovered"] & ~self.gap).any())
        self.assertFalse((crop[:,:,:3]==[255,0,0]).all(axis=2).any())
        self.assertNotIn(self.meta["objects"][0]["ref_frame"],report["contributors"])
        mesh,_ = observed_mesh(self.data,self.meta,0,m)
        self.assertIsNotNone(mesh)
        toy = trimesh.creation.box(extents=(1,1,.2))
        fit,near = fit_proposal(toy,m)
        self.assertGreater(np.linalg.det(np.array(fit["T_local_from_generated"])[:3,:3]),0)
        self.assertEqual(len(near),8)
        self.assertGreater(self.recover(True)[1]["added_px"],0)

    def test_do_not_invent_under_blank_background(self):
        self.hands[:] = False
        self.assertEqual(self.recover()[1]["added_px"],0)

    def test_preserve_detached_patch_without_spanning_gap(self):
        frames,d,valid,K,masks,hands,row,idx,target = args = example()
        data,meta = reconstruct(*args)
        meta.update(width=row["width"])
        obs,_,_ = recover(data,meta,0,frames,masks,hands,d)
        y,x = np.mgrid[74:105,127:131]
        obs["mask"][y,x] = True
        xyz = np.stack([(x-144)*.78/250,(y-96)*.78/250,np.full(x.shape,.78)],axis=-1)
        obs["extra"] = xyz.reshape(-1,3)-data["T_world_from_local"][0,:3,3]
        obs["extra_rgb"] = np.zeros_like(obs["extra"],dtype=np.uint8)
        mesh,info = observed_mesh(data,meta,0,obs)
        self.assertEqual(info["kind"],"surface_proxy")
        self.assertEqual(mesh.body_count,2)
        self.assertGreater(compare_surface(mesh,obs)["added_coverage"],.95)

    def test_gpu_retry_and_local_export(self):
        m,_,crop = self.recover()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez_compressed(folder/"observations.npz",**m)
            cv2.imwrite(str(folder/"crop.png"),cv2.cvtColor(crop,cv2.COLOR_RGBA2BGRA))
            cuda = MagicMock()
            cuda.OutOfMemoryError = MemoryError
            cuda.mem_get_info.return_value = (2**30,2**34)
            cuda.max_memory_allocated.return_value = 2**30
            cuda.max_memory_reserved.return_value = 2**31
            predict = MagicMock(side_effect=[MemoryError(),trimesh.creation.icosphere()])
            torch = SimpleNamespace(cuda=cuda,inference_mode=MagicMock())
            result = _generate(folder,"triposg",predict,torch)
            self.assertTrue(result["oom_retry"])
            self.assertEqual(result["peak_reserved_mib"],2048)
            self.assertEqual([c.args[1] for c in predict.call_args_list],[False,True])
            mesh = trimesh.load(folder/"triposg.ply",process=False)
            near = np.load(folder/"triposg_near_observation.npy")
            self.assertEqual(len(mesh.vertices),len(near))
            self.assertEqual(result["validation"],"in_sample_only")

    def test_other_view_veto_and_no_unregistered_view(self):
        other = next(t for t in range(1,6) if t!=self.ref)
        self.masks[0,other,self.gap] = False
        self.assertEqual(self.recover()[1]["added_px"],0)
        self.masks[0,other,self.gap] = True
        self.depth[other,self.gap] = 1.5
        self.assertEqual(self.recover()[1]["added_px"],0)
        self.data["T_ref_world_from_world"][0,np.arange(7)!=self.ref] = np.nan
        self.assertEqual(self.recover()[1]["added_px"],0)


class PipelineTest(unittest.TestCase):
    def test_stage_chain_and_missing_gpu_worker(self):
        frames,_,_,_,masks,hands,meta,idx,target = example()
        meta["objects"][0]["reconstruction_role"] = "interaction_support"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            writer = cv2.VideoWriter(str(root/"clip.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),30,(288,192))
            for frame in np.repeat(frames,2,axis=0):
                writer.write(frame)
            writer.release()
            timeline = dict(orig_frame_indices=idx,target_mask=target,
                            instance_masks_packed=np.packbits(masks,axis=-1))
            audit = save_stage_npz(root/"audit/clip.npz",dict(**timeline,
                    left_masks_packed=np.packbits(hands,axis=-1),right_masks_packed=np.packbits(hands,axis=-1)),meta)
            meta["audit_sha256"] = hashlib.sha256(audit.read_bytes()).hexdigest()
            save_stage_npz(root/"inventory/clip.npz",timeline,meta)
            (root/"inventory_report.json").write_text(json.dumps(dict(clips=[meta])))
            scene = root/"scene"
            stage2c_clouds.run(root,root,root,scene,device="cpu",provider=Provider())
            stage2c_clouds.finish(scene,root)
            stage2d_assets.run(scene,root/"assets")
            report = root/"assets/asset_report.json"
            args = (root,root,root,scene,report)
            work = root/"work"
            jobs = stage.prepare(*args,work,cache=scene/"depth_cache")
            self.assertEqual(jobs,["clip_0"])
            summary = stage.finish(work,root/"results",["triposr"])
            c = summary["clips"][0]
            self.assertEqual(c["cache"],"matched")
            first,second = c["objects"]
            self.assertEqual(first["reconstruction_role"],"interaction_support")
            self.assertEqual(first["selected"],"NB2d")
            self.assertEqual(first["baseline_fit"]["status"],"measured")
            self.assertEqual(first["baseline_fit"]["source"],"zip")
            self.assertEqual(first["protocol"],"holdout")
            self.assertTrue(set(c["holdout_frames"]).isdisjoint(first["views"]))
            self.assertEqual(len(first["validation_scores"]["control"]),2)
            self.assertGreater(first["baseline_fit"]["visible_coverage"],.95)
            self.assertEqual(first["models"]["triposr"]["status"],"NOT_RUN")
            self.assertEqual(second["skip"],"nonrigid_or_unknown")
            with ZipFile(root/"results/completion_diagnostics.zip") as z:
                self.assertIn("clip_0.jpg",z.namelist())
            with ZipFile(root/"results/proposals.zip") as z:
                self.assertIn("clip_0/observations.npz",z.namelist())
                self.assertIn("clip_0/selected.ply",z.namelist())
            (root/"expanded").mkdir()
            with ZipFile(root/"assets/assets/clip.zip") as z:
                for f in ("manifest.json","local_0.ply"):
                    (root/"expanded"/f).write_bytes(z.read(f))
            self.assertEqual(stage.prepare(*args,root/"sparse",assets_dir=root/"nothing"),jobs)
            item = json.loads((root/"sparse/prepared.json").read_text())["clips"][0]["objects"][0]
            self.assertEqual(item["baseline_fit"]["source"],"rebuilt")
            self.assertEqual(item["protocol"],"diagnostic_only")
            self.assertEqual(stage.prepare(*args,root/"loose",assets_dir=root/"expanded"),jobs)
            item = json.loads((root/"loose/prepared.json").read_text())["clips"][0]["objects"][0]
            self.assertEqual(item["baseline_fit"]["source"],"unpacked")
            (root/"clip.mp4").write_bytes(b"stale")
            self.assertFalse(stage.prepare(*args,root/"bad"))
            self.assertIn("SHA mismatch",(root/"bad/prepared.json").read_text())
