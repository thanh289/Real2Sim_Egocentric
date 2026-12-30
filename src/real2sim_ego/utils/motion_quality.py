"""World-frame motion diagnostics. No smoothing, interpolation or rejection."""
import numpy as np


def hand_motion(arrays, events, fps):
    n = len(arrays["obj_pos_world"])
    def summarize(joints, valid, ids, edges):
        # Never differentiate across a detection gap or between separate tasks.
        ok = valid[1:] & valid[:-1] & edges
        step = np.diff(joints[:,ids].astype(float),axis=0)
        speed = np.linalg.norm(step,axis=2)*fps
        acc = np.linalg.norm(np.diff(step,axis=0),axis=2)*fps**2
        jerk = np.linalg.norm(np.diff(step,n=2,axis=0),axis=2)*fps**3
        pairs = ok[1:] & ok[:-1]
        triples = pairs[1:] & pairs[:-1]
        def p95(x):
            return float(np.percentile(x,95)) if x.size else None
        out = dict(valid_steps=int(ok.sum()),p95_speed_m_s=p95(speed[ok]),
                   p95_accel_m_s2=p95(acc[pairs]),p95_jerk_m_s3=p95(jerk[triples]),
                   max_step_mm=None, peak_frame=None, peak_joint=None)
        if ok.any():
            t,j = np.unravel_index(np.where(ok[:,None],speed,-1).argmax(),speed.shape)
            out.update(max_step_mm=float(speed[t,j]*1000/fps),peak_frame=int(t+1),
                       peak_joint=int(ids[j]))
        return out

    masks = dict(task=np.zeros(n-1,bool),release=np.zeros(n-1,bool))
    for e in events:
        stop = e["task_end_frame"] if e["task_end_frame"] is not None else n-1
        masks["task"][e["grasp_frame"]:stop] = True
        if e["place_frame"] is not None:
            masks["release"][max(0,e["place_frame"]-1):stop] = True
    if not events:
        masks["task"][:] = True
    report = {}
    for side in ("left","right"):
        joints = arrays[side+"_joints_world"]
        valid = arrays[side+"_valid"].astype(bool) & np.isfinite(joints).all((1,2))
        report[side] = {name:dict(wrist=summarize(joints,valid,[0],edges),
                                  fingertips=summarize(joints,valid,[4,8,12,16,20],edges))
                        for name,edges in masks.items()}
    return report
