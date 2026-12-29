"""CPU regression tests including the static_pnp_v1 NB2 archive contract."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import sys
import numpy as np
import torch
import trimesh

from real2sim_ego.config import load_config
from real2sim_ego.io_schema import load_stage_npz, save_stage_npz
from real2sim_ego.utils.ego_motion import motion_seeds
from real2sim_ego.utils.interaction import convex_distance, classify
from real2sim_ego.stages import stage3_hand_4d as s3
from real2sim_ego.stages import stage4_asset_track_opt as s4
from real2sim_ego.stages import stage5_mujoco_export as s5


def test_odd():
    n,h,w = 7,241,321
    frames = np.zeros((n,h,w,3),np.uint8)
    masks = np.zeros((n,h,w),bool)
    g = dict(camera_inliers=np.ones(n), intrinsics_px=[np.eye(3)],
             T_world_from_cam=np.tile(np.eye(4),(n,1,1)),depth_maps=np.ones_like(masks,float))
    assert not list(motion_seeds(frames,masks,masks,masks,g))
    g["camera_inliers"][3] = 0
    with patch("cv2.calcOpticalFlowFarneback",side_effect=AssertionError):
        assert not list(motion_seeds(frames,masks,masks,masks,g))


def test_camera():
    from real2sim_ego.utils.ego_motion import camera_path
    import cv2
    n,h,w = 9,160,240
    bg = np.random.default_rng(4).integers(0,255,(h,w,3),np.uint8)
    frames = np.stack([np.roll(bg, -t, axis=1) for t in range(n)])
    poses = np.tile(np.diag([1.,-1.,-1.,1.]),(n,1,1))
    poses[:,2,3] = 1.
    g = dict(depth_maps=np.ones((n,h,w)),valid_depth_masks_bool=np.ones((n,h,w),bool),
             intrinsics_px=np.tile([[300.,0,120],[0,300,80],[0,0,1]],(n,1,1)),
             T_world_from_cam=poses.copy())
    solve = cv2.solvePnPRansac
    calls = []
    def drop(*args, **kwargs):
        calls.append(1)
        return (False,None,None,None) if len(calls)==3 else solve(*args,**kwargs)
    with patch("cv2.solvePnPRansac",side_effect=drop):
        camera_path(frames,np.zeros((n,h,w),bool),g,poses)
    assert g["camera_inliers"][3]==0 and g["camera_inliers"][4] > 10
    assert abs(g["T_world_from_cam"][-1,0,3]-8/300)<.01


def test_distance():
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"part.obj"
        trimesh.creation.box(extents=[.1]*3).export(path)
        other = Path(tmp)/"other.obj"
        trimesh.creation.box(extents=[.1]*3).apply_translation([.3,0,0]).export(other)
        sdf = convex_distance([str(path),str(other)],"cpu")
        assert np.allclose(sdf(torch.tensor([[.36,0.,0.]])).detach(),.01,atol=1e-6)
        p = torch.tensor([[.08,.09,0],[0,.04,0],[.08,.09,.06]],requires_grad=True)
        d = sdf(p)
        assert np.allclose(d.detach(), [.05,-.01,np.sqrt(.0026)],atol=1e-6),d
        d.sum().backward()
        assert torch.isfinite(p.grad).all()


def test_release():
    n = 15
    masks = np.zeros((n,240,320),bool)
    K = np.tile([[300.,0,160],[0,300,120],[0,0,1]],(n,1,1))
    obj = np.array([[.01*t,0,.8] for t in range(n)])
    j = np.repeat((obj*.7)[:,None,:],21,axis=1)
    j[10:,:,0] += .15
    for t in range(n):
        masks[t,105:135,145+4*t:175+4*t] = True
    valid = np.ones(n,bool)
    flag = classify(j,valid,obj,masks,valid,np.tile(np.eye(4),(n,1,1)),K)
    assert flag[4] == 1 and not flag[10:].any(),flag


def test_old_archive():
    # Mock the external model and decoder only. Run NB3 alignment, NB4 asset,
    # flow, optimization, MuJoCo distance measurement and filter/export.
    n,h,w = 9,240,320
    frames = np.zeros((n,h,w,3),np.uint8)
    masks = np.zeros((n,h,w),bool)
    masks[:,100:121,147:173] = True
    arm = np.zeros_like(masks)
    arm[:,121:,100:220] = True
    depth = np.full((n,h,w),.8,np.float32)
    depth[arm] = .53
    depth[:,121:149,142:179] = .76
    depth[masks] = .74
    K = np.tile([[300.,0,160],[0,300,120],[0,0,1]],(n,1,1))
    pose = np.tile(np.diag([1.,-1.,-1.,1.]),(n,1,1))
    pose[:,2,3] = .8
    corners = np.array([[-.03,.01,.70],[.03,.01,.70],[.03,.06,.70],[-.03,.06,.70]])
    verts = np.tile(corners[np.arange(778)%4],(n,1,1))
    hand = dict(left_verts_cam=verts, left_joints_cam=verts[:,:21].copy(),
                right_verts_cam=verts*0, right_joints_cam=verts[:,:21]*0,
                left_valid=np.ones(n,bool), right_valid=np.zeros(n,bool),
                faces_left=np.array([[0,1,2],[0,2,3]]),faces_right=np.empty((0,3),int))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        vid = root/"demo.mp4"
        vid.touch()
        a2 = root/"s2/demo.npz"
        a3 = root/"s3/demo.npz"
        a4 = root/"s4/demo.npz"
        save_stage_npz(a2,dict(
            obj_masks_packed=np.packbits(masks,-1),left_masks_packed=np.packbits(arm,-1),
            right_masks_packed=np.packbits(arm*False,-1), valid_depth_masks=np.packbits(depth>0,-1),
            depth_maps=depth.astype(np.float16), intrinsics_px=K, T_world_from_cam=pose,
            hand_contact=np.column_stack([np.ones(n),np.zeros(n)]), contact_flags=np.ones(n),
            camera_inliers=np.arange(n)),dict(camera_method="static_pnp_v1",width=w,height=h,
            video_name="demo",fps=15,frame0_obj_point_count=546))
        argv = ["stage3","--video_dir",str(vid),"--stage2_dir",str(a2.parent),"--out_dir",str(a3.parent)]
        with patch.object(sys,"argv",argv), patch.object(s3,"read_video_frames",return_value=(frames,15,None)), patch.object(s3,"run_hawor_camera_space",return_value=hand):
            s3.main()
        a,meta = load_stage_npz(a3)
        assert meta["camera_method"]=="static_pnp_v1"
        assert np.allclose(a["left_depth_stats"][:,4],.06,atol=.001)
        assert np.allclose(np.linalg.norm(a["left_joints_world"][:,0]-a["left_joints_world"][:,1],axis=1),.06)
        cfg = load_config()
        cfg.stage4_asset_track_opt.tracker_backend="flow_moge"
        cfg.stage5_mujoco.render_preview_mp4=False
        with patch.object(s4,"read_video_frames",return_value=(frames,15,None)):
            s4.process_video_stage4(vid,a2,a3,a4,root/"meshes",cfg,"cpu")
        s5.export_batch_stage5(a4.parent,root/"out",cfg)
        report = json.loads(next((root/"out").rglob("quality_report.json")).read_text())
        assert report["contact"]["left"]["grasp_frames"] == n,report
        assert report["contact"]["right"]["grasp_frames"] == 0
        assert report["contact"]["left"]["p95_gap_mm"] < 10,report


if __name__=="__main__":
    torch.set_num_threads(1)
    test_odd()
    test_camera()
    test_distance()
    test_release()
    test_old_archive()
    print("P1 checks passed")

