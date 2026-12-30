"""Inference bridge for SpaTrackerV2's single-sequence BA on pycolmap 3.12.6."""
import sys
import numpy as np


def install():
    # Patch the reference held by TrackRefiner, not the global pycolmap API.
    path = "models.SpaTrackV2.models.tracker3D.TrackRefiner"
    module = sys.modules.get(path)
    if module is None:
        return
    import pycolmap as pc
    if not hasattr(pc, "Frame"):  # legacy SpaTracker environment
        return
    if pc.__version__ != "3.12.6":
        raise ImportError(f"Expected pycolmap 3.12.6, got {pc.__version__}. Rerun NB4 setup.")
    if not hasattr(module, "ba_pycolmap"):
        raise ImportError("SpaTracker TrackRefiner BA entry point changed")
    module.ba_pycolmap = bundle_adjust
    print('[P5.0] SpaTracker BA adapter active, pycolmap',pc.__version__)


def bundle_adjust(world_tracks, intrs, c2w_traj, visb, tracks2d, image_size,
                  cam_tracks_static=None, training=False, query_pts=None):
    """Refine poses and static points with fixed intrinsics and a fixed first pose."""
    import pycolmap as pc
    import torch
    if c2w_traj.shape[0]!=1 or training:
        raise ValueError("NB4 supports inference on one sequence per shard")
    count = c2w_traj.shape[1]
    points = world_tracks.detach().reshape(-1,3)
    poses = c2w_traj.detach().reshape(count,4,4)
    K = intrs.detach().reshape(count,3,3)
    def cpu(x):
        return x.detach().double().cpu().numpy()
    xyz = cpu(points)
    xy = cpu(tracks2d[..., :2]).reshape(count,len(xyz),2)
    mask = cpu(visb).reshape(count,len(xyz))>.5
    mask &= np.isfinite(xy).all(-1) & np.isfinite(xyz).all(-1) & (abs(xyz)<3000).all(-1)
    keep = np.flatnonzero(mask.sum(0)>=2)
    if len(keep)<50:
        return poses,points,K  # same minimum track count as upstream
    height,width = map(int,torch.as_tensor(image_size).reshape(-1).tolist())
    rec = pc.Reconstruction()
    config = pc.BundleAdjustmentConfig()
    observations = [pc.Track() for _ in keep]
    world_to_cam = np.linalg.inv(cpu(poses))
    for t,k in enumerate(cpu(K)):
        i = t+1
        cam = pc.Camera(camera_id=i,model="PINHOLE",width=width,height=height,
                        params=[k[0,0],k[1,1],k[0,2],k[1,2]])
        rig = pc.Rig(rig_id=i)
        rig.add_ref_sensor(cam.sensor_id)
        rec.add_camera(cam)
        rec.add_rig(rig)
        ids = np.flatnonzero(mask[t,keep])
        image = pc.Image(image_id=i,name=str(i),camera_id=i,keypoints=xy[t,keep[ids]])
        image.frame_id = i
        frame = pc.Frame(frame_id=i,rig_id=i)
        frame.add_data_id(image.data_id)
        w = world_to_cam[t]
        frame.rig_from_world = pc.Rigid3d(pc.Rotation3d(w[:3,:3]),w[:3,3])
        rec.add_frame(frame)
        rec.add_image(image)
        rec.register_frame(i)
        config.add_image(i)
        for j,index in enumerate(ids):
            observations[index].add_element(i,j)
    point_ids = [rec.add_point3D(xyz[j],track) for j,track in zip(keep,observations)]
    config.set_constant_rig_from_world_pose(1)
    # Remove the monocular scale ambiguity as well as the first-pose gauge.
    config.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    options = pc.BundleAdjustmentOptions()
    options.refine_sensor_from_rig = False
    options.refine_focal_length = options.refine_principal_point = options.refine_extra_params = False
    options.print_summary = False
    options.solver_options.max_num_iterations = 30
    summary = pc.create_default_bundle_adjuster(options,config,rec).solve()
    if not summary.IsSolutionUsable():
        raise RuntimeError("Unusable COLMAP solution")
    refined = cpu(poses).copy()
    for t in range(count):
        refined[t,:3] = rec.images[t+1].cam_from_world().inverse().matrix()
    updated = xyz.copy()
    updated[keep] = np.stack([rec.points3D[j].xyz for j in point_ids])
    if not np.isfinite(refined).all() or not np.isfinite(updated[keep]).all():
        raise ValueError("Nonfinite COLMAP output")
    return poses.new_tensor(refined),points.new_tensor(updated),K
