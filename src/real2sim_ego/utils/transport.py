"""NB4 transport evidence and independent release checks. SI units internally."""
import numpy as np
from scipy.spatial.transform import Rotation


def hand_name(confidence):
    return ("none","left","right","bimanual")[int(confidence[:,0].any())+2*int(confidence[:,1].any())]


def select_hands(pos, palms, valid, confidence, fps):
    """Only suppress a weak contact run when another hand explains transport."""
    out = confidence.copy()
    lag = max(1,round(.2*fps))
    dp = pos[lag:]-pos[:-lag]
    motion = np.linalg.norm(dp,axis=1)
    residual = np.linalg.norm(palms[lag:]-palms[:-lag]-dp[:,None],axis=2)
    usable = valid & (confidence>0)
    matched = (usable[lag:] & usable[:-lag] & (motion[:,None]>.035)
               & (residual < .70*motion[:,None]))
    # Consider separate holds independently so later re-grasps are preserved.
    for side in (0,1):
        edges = np.diff(np.r_[0, usable[:,side], 0])
        for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
            own = matched[a:max(a,b-lag),side].sum()
            # Compare overlapping holds, including their full transport duration.
            # A short genuine co-grasp or independent carry should survive.
            runs = np.diff(np.r_[0, usable[:,1-side], 0])
            for start,end in zip(np.flatnonzero(runs==1), np.flatnonzero(runs==-1)):
                if end <= a-2*lag or start >= b+2*lag:
                    continue
                other = matched[start:max(start,end-lag),1-side].sum()
                overlap = matched[max(0,a-lag):b+lag,1-side].sum()
                if overlap < max(2,lag) or own > .25*other:
                    continue
                if own and (own >= .5*overlap or own >= .5*max(1,b-a-lag)):
                    continue
                if own and (a < start-lag and matched[a:start-lag,side].any()
                            or b > end+lag and matched[end:b-lag,side].any()):
                    continue
                out[a:b,side] = 0
                break
    return out, matched.sum(0).tolist()


def classify_events(p, r, confidence, events, asset, fps):
    """Use bottom clearance after trajectory fitting, before enforcing rest."""
    from .grasp import support_height
    clearance = p[:,2]-support_height(r, asset)
    limit = float(np.clip(.30*min(asset["collision_half_extents"]),.006,.022))
    count = max(2,round(.13*fps))
    for e in events:
        start = e["grasp_frame"]
        end = e["place_frame"] if e["place_frame"] is not None else len(p)
        held = confidence[start:end].any(1)
        z = clearance[start:end]
        lift = None
        # Score whole sustained lift intervals. A late vertical wobble near
        # release should not outrank a carry across the table.
        above = held & (z>limit)
        boundaries = np.diff(np.r_[0,above,0])
        candidates = []
        pad = max(1,round(.15*fps))
        for first,last in zip(np.flatnonzero(boundaries==1),np.flatnonzero(boundaries==-1)):
            if last-first<count:
                continue
            t = start+int(first)
            previous = clearance[max(0,t-round(.5*fps)):t]
            if not previous.size or z[first:last].max()-previous.min()<=.5*limit:
                continue
            xy = p[max(start,t-pad):min(end,start+last+pad),:2]
            travel = float(np.linalg.norm(np.ptp(xy,axis=0)))
            score = travel + min(.05,float(np.median(z[first:last])))
            candidates.append((score,t,travel))
        if candidates:
            _,lift,travel = max(candidates,key=lambda v:v[0])
            e["lift_travel_mm"] = travel*1000
        else:
            e["lift_travel_mm"] = None
        if lift is not None:
            e["transport_frame"] = min(lift,e["transport_frame"])
        displacement = np.linalg.norm(p[start:end,:2]-p[start,:2],axis=1)
        sliding = (len(z)>0 and displacement.max()>.05 and np.mean(z<.005)>.8)
        mode = "pick_and_place" if lift is not None else ("sliding" if sliding else "uncertain")
        e.update(lift_frame=lift, lift_detected=lift is not None, motion_type=mode,
                 active_hand=hand_name(confidence[start:end]), lift_threshold_mm=limit*1000,
                 peak_clearance_mm=float(z.max()*1000) if len(z) else None)
    return clearance


def resting_rotation(current, asset):
    """Align the nearest stable support plane with the table by minimum rotation."""
    kind = asset["geom_kind"]
    up = current[2]
    if kind=="ellipsoid":
        h = np.asarray(asset["collision_half_extents"])
        # For spheres or a repeated shortest axis, preserve unconstrained rotation.
        axis = np.where(np.isclose(h,h.min(),rtol=1e-5),up,0.)
        if np.linalg.norm(axis)<1e-7:
            axis = np.eye(3)[h.argmin()]
        candidates = [axis/np.linalg.norm(axis)]
    elif kind=="extruded_mesh":
        import trimesh
        parts = [trimesh.load_mesh(f).convex_hull for f in asset["collision_mesh_paths"]]
        center = np.average([m.center_mass for m in parts],axis=0,weights=[m.volume for m in parts])
        hull = trimesh.util.concatenate(parts).convex_hull
        # The centre of mass must project inside a supporting triangle.
        normals = hull.face_normals
        height = ((hull.triangles[:,0]-center)*normals).sum(1)
        foot = center+height[:,None]*normals
        bary = trimesh.triangles.points_to_barycentric(hull.triangles,foot)
        candidates = -normals[np.all(bary>=-1e-6,axis=1)]
    else:
        return current
    if not len(candidates):
        return current
    target = candidates[np.argmax(np.asarray(candidates)@up)]
    v = current@target
    turn = np.cross(v,[0.,0.,1.])
    angle = np.arctan2(np.linalg.norm(turn),v[2])
    if angle>np.deg2rad(70):
        return current  # Never hide a large orientation error by flipping the object.
    return Rotation.from_rotvec(turn*angle/max(np.linalg.norm(turn),1e-10)).as_matrix()@current


def release_test(model, pos, quat, velocity=None):
    """Simulate one second from the specified free-joint velocity. Hands stay parked, object qpos is never replayed."""
    import mujoco
    data = mujoco.MjData(model)
    data.mocap_pos[:] = [0.,0.,5.]
    joint = model.joint("object_freejoint").id
    addr = model.jnt_qposadr[joint]
    q = data.qpos[addr:addr+7]
    q[:3] = pos
    quat = np.asarray(quat,dtype=float)
    q[3:] = quat/np.linalg.norm(quat)
    initial = q.copy()
    data.qvel[:] = 0.
    dof = model.jnt_dofadr[joint]
    if velocity is not None:
        data.qvel[dof:dof+6] = velocity
    peak = peak_angle = 0.
    steps = max(1,round(1./model.opt.timestep))
    for i in range(0,steps,5):
        mujoco.mj_step(model,data,nstep=min(5,steps-i))
        peak = max(peak,float(np.linalg.norm(q[:2]-initial[:2])*1000))
        angle = np.rad2deg(2*np.arccos(np.clip(abs(q[3:]@initial[3:]),0.,1.)))
        peak_angle = max(peak_angle,float(angle))
    speed = float(np.linalg.norm(data.qvel[dof:dof+3])*1000)
    spin = float(np.rad2deg(np.linalg.norm(data.qvel[dof+3:dof+6])))
    stable = (peak<=15 and peak_angle<=20 and speed<=10 and spin<=15
              and abs(float(q[2]-initial[2]))<=.005 and data.ncon>0)
    return dict(physics_stable=bool(stable), physics_settle_drift_mm=peak,
                physics_settle_rotation_deg=peak_angle, final_speed_mm_s=speed,
                final_spin_deg_s=spin)


def validate_releases(model, arrays, meta):
    checks = []
    for event in meta["events"]:
        t = event["release_frame"]
        if t is not None:
            check = release_test(model,arrays["obj_pos_world"][t],arrays["obj_quat_wxyz"][t])
            checks.append(dict(frame=t, mode="static", **check))
            if t>0:
                # Freejoint linear velocity is world-frame, angular velocity body-frame.
                p, r = arrays["obj_pos_world"], arrays["obj_rot_world"]
                vel = float(meta["fps"])*np.r_[p[t]-p[t-1],
                      Rotation.from_matrix(r[t-1].T@r[t]).as_rotvec()]
                moving = release_test(model,p[t],arrays["obj_quat_wxyz"][t],vel)
                checks.append(dict(frame=t, mode="moving", **moving,
                                   initial_speed_mm_s=float(1000*np.linalg.norm(vel[:3])),
                                   initial_spin_deg_s=float(np.degrees(np.linalg.norm(vel[3:])))))
    return dict(physics_checks=checks,
                physics_stable=all(c["physics_stable"] for c in checks) if checks else None,
                physics_settle_drift_mm=max((c["physics_settle_drift_mm"] for c in checks),default=None),
                physics_settle_rotation_deg=max((c["physics_settle_rotation_deg"] for c in checks),default=None))
