"""Synthetic RGB-D integration tests. No checkpoints, VLM or GPU."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
import trimesh

from real2sim_ego.io_schema import save_stage_npz
from real2sim_ego.scene_assets import build_asset
from real2sim_ego.scene_geometry import reconstruct
from real2sim_ego.stages.stage2d_assets import run
from real2sim_ego.utils.cloud_quality import _decision
from test_scene_geometry import example


def scene(args):
    data, meta = reconstruct(*args,max_views=1)
    meta.update(key="unit",status="OK",width=args[0].shape[2],instance_ids=["a","b"])
    return data,meta


class TrackTest(unittest.TestCase):
    def test_switch_prefers_verified_interval_and_preserves_role(self):
        args = example()
        frames,depth,_,_,masks,_,row,indices,_ = args
        row["objects"][0].update(reconstruction_role="interaction_support",source_id="x")
        row["tracks"] = [dict(source_id="x",decision="KEEP",verification=dict(
            verdict="match",confidence="high",evidence_frame=int(indices[4])))]
        masks[0,:4] = np.roll(masks[0,:4],-52,axis=2)
        frames[:4][masks[0,:4]] = [240,170,95]
        frames[4:][masks[0,4:]] = 20
        depth[masks[0]] = .78
        original = masks.copy()
        data,meta = scene(args)
        obj = meta["objects"][0]
        self.assertEqual(obj["reconstruction_role"],"interaction_support")
        self.assertEqual(obj["identity"]["excluded_frames"],indices[1:4].tolist())
        self.assertFalse(obj["identity"]["ambiguous"])
        self.assertGreaterEqual(obj["ref_index"],4)
        self.assertTrue((data["sample_counts"][0,:4]==0).all())
        self.assertTrue(np.isnan(data["observed_centers_world"][0,:4]).all())
        np.testing.assert_array_equal(original,masks)
        row["tracks"] = []
        _,meta = scene(args)
        self.assertIn("identity_uncertain",meta["objects"][0]["quality_flags"])
        self.assertEqual(meta["objects"][0]["geometry_grade"],"proxy_only")

    def test_color_change_alone_is_not_a_switch(self):
        args = example()
        args[0][3:][args[4][0,3:]] = [255,0,0]
        _,meta = scene(args)
        self.assertEqual(meta["objects"][0]["identity"]["excluded_frames"],[])

    def test_clean_alternative_and_unavoidable_split(self):
        args = example()
        mask = args[4][0]
        mask[:5,:,73:82] = False
        _,meta = scene(args)
        self.assertEqual(meta["objects"][0]["ref_index"],5)
        mask[5:,:,73:82] = False
        data,meta = scene(args)
        o = meta["objects"][0]
        self.assertGreater(o["surface"]["largest_fraction"],.70)
        self.assertIn("fragmented",o["quality_flags"])
        self.assertEqual(o["geometry_grade"],"proxy_only")
        mesh,info = build_asset(data,meta,0)
        self.assertEqual(info["kind"],"surface_proxy")
        self.assertEqual(mesh.body_count,2)
        self.assertLess(np.ptp(mesh.triangles[:,:,0],axis=1).max(),.02)

    def test_secondary_component_blocks_fusion(self):
        single = dict(components=1,largest_fraction=1.,depth_p90_m=.001,precision=1.,coverage=1.)
        split = dict(single,components=2,largest_fraction=.94)
        decision,why,_ = _decision(single,split,None,.002,1.5)
        self.assertEqual(decision,"regression")
        self.assertIn("fragmentation",why)


class AssetTest(unittest.TestCase):
    def test_recess_and_color_survive_backing(self):
        args = example()
        frames,depth,_,_,masks,*_ = args
        y,x = np.mgrid[:192,:288]
        radius = ((y-95)/35)**2+((x-92)/35)**2
        masks[0] = radius<1
        depth[:,radius<1] = (.85-.055*radius)[radius<1]
        frames[masks[0]] = [35,80,185]
        data,meta = scene(args)
        mesh,info = build_asset(data,meta,0)
        self.assertEqual(info["kind"],"rigid_shell")
        self.assertTrue(mesh.is_volume)
        self.assertTrue(mesh.is_winding_consistent)
        self.assertTrue((mesh.visual.vertex_colors[:,:3]==[35,80,185]).all())
        # Ray through the center of the recess must not hit a cap at rim depth.
        cam = mesh.vertices+np.asarray(info["T_world_from_local"])[:3,3]
        uv = cam[:,:2]/cam[:,2:]*250+[144,96]
        center = np.linalg.norm(uv-[92,95],axis=1)<4
        self.assertGreater(cam[center,2].min(),.84)
        self.assertLess(cam[:,2].min(),.80)
        self.assertGreater(info["cloud_coverage"],.94)

    def test_open_hole_and_nonrigid(self):
        args = example()
        args[4][0,:,84:106,81:103] = False
        data,meta = scene(args)
        shell,info = build_asset(data,meta,0)
        self.assertEqual(info["kind"],"rigid_shell")
        self.assertEqual(shell.euler_number,0)
        sheet,info = build_asset(data,meta,1)
        self.assertEqual(info["kind"],"surface_proxy")
        self.assertFalse(sheet.is_watertight)

    def test_collinear_segments_use_separate_primitives(self):
        data,meta = scene(example())
        y = np.r_[np.arange(60),np.arange(120,180)]*.00312
        points = np.column_stack([np.zeros_like(y),y-y.mean(),np.zeros_like(y)])
        data.update(xyz_local=points,rgb=np.full(points.shape,128,np.uint8),
                    offsets=np.array([0,len(points),len(points)]))
        meta["objects"][0]["geometry_grade"]="proxy_only"
        mesh, info = build_asset(data,meta,0)
        self.assertEqual(info["parts"],["cylinder","cylinder"])
        self.assertTrue(mesh.is_volume)
        self.assertEqual(mesh.body_count,2)
        self.assertTrue((abs(mesh.vertices[:,1])>.08).all())

    def test_no_depth_or_pose(self):
        args = example()
        args[1][args[4][0]] = np.nan
        data,meta = scene(args)
        self.assertIsNone(build_asset(data,meta,0)[0])
        data["T_world_from_local"][1]=np.nan
        self.assertIsNone(build_asset(data,meta,1)[0])

    def test_sparse_nonrigid_surface_is_not_invented(self):
        data,meta = scene(example())
        mask = np.zeros((192,288),np.uint8)
        mask[80:87,190:197] = 1
        data["ref_masks_packed"][1] = np.packbits(mask,axis=-1)
        mesh,info = build_asset(data,meta,1)
        self.assertIsNone(mesh)
        self.assertIn("sparse_triangles",info["reasons"])
        self.assertEqual(info["kind"],"skipped")

    def test_export_report_ply_and_stale_key(self):
        data,meta = scene(example())
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            out = base/"results"
            save_stage_npz(base/"scene3d/clip.npz",data,meta)
            report = dict(version=meta["version"],clips=[meta,dict(video="bad.mp4",status="ERROR")])
            index = base/"scene_report.json"
            index.write_text(json.dumps(report),encoding="utf8")
            result = run(base/"scene3d",out)
            self.assertEqual(result["counts"],{"EXPORTED":1,"UPSTREAM_ERROR":1})
            self.assertEqual(result["kinds"],{"rigid_shell":1,"surface_proxy":1})
            with ZipFile(out/"assets/clip.zip") as files:
                manifest = json.loads(files.read("manifest.json"))
                self.assertEqual([o["id"] for o in manifest["objects"]],["a","b"])
                asset = trimesh.load(io.BytesIO(files.read("local_0.ply")),file_type="ply",process=False)
                self.assertTrue(asset.is_volume)
                self.assertEqual(asset.visual.kind,"vertex")
            with ZipFile(out/"asset_diagnostics.zip") as diag:
                self.assertEqual(set(diag.namelist()),{"clip.jpg","asset_report.json"})
            meta["key"] = "stale"
            index.write_text(json.dumps(report),encoding="utf8")
            result = run(base,out,limit=1)
            self.assertEqual(result["counts"],{"ERROR":1})
            self.assertIn("Stale",result["clips"][0]["error"])


if __name__=="__main__":
    unittest.main()
