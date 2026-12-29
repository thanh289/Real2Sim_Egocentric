"""CPU regression checks for camera motion, object identity and contact."""
import cv2
import numpy as np
from real2sim_ego.utils.ego_motion import camera_path, motion_seeds, rank_track
from real2sim_ego.stages.stage4_asset_track_opt import optimize_hand_object_table_trajectories
from real2sim_ego.stages.stage5_mujoco_export import set_ego_camera
from real2sim_ego.config import load_config


def test_motion():
    n, h, w = 16, 240, 320
    rng = np.random.default_rng(10)
    bg = rng.integers(0, 255, (h,w,3), np.uint8)
    patch = rng.integers(0, 255, (36,36,3), np.uint8)
    frames = np.stack([np.roll(bg, -2*t, axis=1) for t in range(n)])
    left, right, static, moved = np.zeros((4,n,h,w), bool)
    for t in range(n):
        x = 100 + 4*t
        frames[t,100:136,x:x+36] = patch
        moved[t,100:136,x:x+36] = True
        right[t,136:180,x:x+36] = True
        static[t,80:110,60-2*t:90-2*t] = True
        left[t,110:155,60-2*t:90-2*t] = True
    K = np.array([[300.,0,160],[0,300,120],[0,0,1]])
    geom = dict(depth_maps=np.ones((n,h,w)), valid_depth_masks_bool=np.ones_like(left),
                intrinsics_px=np.tile(K,(n,1,1)), T_world_from_cam=np.tile(np.eye(4),(n,1,1)),
                image_hw=np.array([h,w]))
    camera_path(frames, left | right, geom)
    print("PnP",geom["camera_inliers"],geom["T_world_from_cam"][-1,:3,3])
    assert abs(geom["T_world_from_cam"][-1,0,3] - .1) < .015
    seeds = list(motion_seeds(frames,left,right,moved*.04,geom))
    assert any(moved[t,y,x] for _,t,x,y in seeds), seeds
    score, flags = rank_track(moved,left,right,geom)
    assert flags[:,1].all() and score > rank_track(static,left,right,geom)[0]
    import mujoco
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><camera name="ego"/></worldbody></mujoco>')
    data = mujoco.MjData(model)
    set_ego_camera(model,0,geom,n-1)
    mujoco.mj_forward(model,data)
    assert np.allclose(data.cam_xpos[0], geom["T_world_from_cam"][-1,:3,3])
    assert data.cam_xmat[0,8] < -.99


def test_grasp():
    n = 12
    center = np.tile([0.,0.,.2],(n,1))
    def pts(x, count):
        return center[:,None] + np.tile([x,0.,0.],(n,count,1))
    valid = np.ones(n,bool)
    def run(l,r):
        a,b,c = optimize_hand_object_table_trajectories(
            center, np.tile(np.eye(3),(n,1,1)), np.full(3,.04),
            pts(.07,21), pts(.07,778), l, pts(-.4,21), pts(-.4,778), r,
            valid, load_config(), geom_kind="ellipsoid", device="cpu")
        return .03 + b[l,0] - a[l,0]
    single = run(valid,~valid)
    both = run(valid,valid)
    first = np.arange(n)<6
    assert np.allclose(single,both,atol=.001)
    assert np.max(abs(single-.0075)) < .003
    assert np.max(abs(run(first,~first)-.0075)) < .003
    print("Fingertip sphere gap (mm)",(both-.0075)*1000)


if __name__ == "__main__":
    test_motion()
    test_grasp()
    print("P0 checks passed")
