"""Offline pick/place segmentation. All distances in metres, indices inclusive."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def segment(pos, confidence, palms, valid, half, kind, fps, observed=None):
    """Separate grasp from contact. Require sustained support and independent hand motion."""
    n = len(pos)
    window = max(4, round(.33*fps))
    observed = np.ones(n, bool) if observed is None else np.asarray(observed, bool)
    held = confidence.any(1)
    active = confidence.copy()
    states = np.full(n, "RESTING", dtype="<U10")
    supported = np.zeros(n, bool)
    flat = kind in ("box", "open_box", "cylinder")
    z = pos[:,2] - half[2]
    events = []
    t = 0
    while t < n:
        if not held[t]:
            t += 1
            continue
        grasp = t
        states[max(0,t-window):t] = np.where(states[max(0,t-window):t]=="RESTING",
                                             "APPROACH", states[max(0,t-window):t])
        lift = transport = place = release = None
        while t < n:
            if t+window <= n and not held[t:t+window].any() and transport is None:
                break
            states[t] = "GRASPED"
            if lift is None and t+1<n and min(z[t:t+2])>.024 and held[t]:
                lift = t
            moved = np.linalg.norm(pos[t,:2]-pos[grasp,:2]) > .07
            if transport is None and (lift is not None or (held[t] and moved)):
                transport = t
            if transport is not None:
                states[t] = "TRANSPORT"
            if transport is not None and t>transport and t+window<=n:
                w = slice(t,t+window)
                # Centroid-only tracking can clamp Z to the half-height even in flight.
                # Do not infer release from the height alone.
                stable = (observed[w].sum() >= window*.6 and
                          np.linalg.norm(np.ptp(pos[w,:2],axis=0)) < .033 and
                          abs(np.median(z[w])) < .018 and np.ptp(z[w]) < .04 and
                          abs(z[t]) < .025)
                if stable:
                    separated = not held[w].any()
                    if flat and lift is not None:
                        # Both hands may still touch a rim after placing a container.
                        delta = palms[w] - pos[w,None]
                        use = valid[t] & valid[t+window-1] & held_sides(confidence[w])
                        drift = np.linalg.norm(delta[-1]-delta[0],axis=1)
                        separated |= bool(use.any() and np.all(drift[use]>.035))
                    if separated:
                        place = t
                        release = t+window-1
                        break
            t += 1
        if place is None:
            if transport is not None:
                events.append(dict(grasp_frame=grasp, lift_frame=lift, transport_frame=transport,
                                   place_frame=None, release_frame=None, task_end_frame=None))
            continue
        origin = np.median(pos[place:release+1],axis=0)
        t = release+1
        while t < n:
            # A second lift, slide or push ends the stationary interval.
            end = min(n,t+max(2,window//2))
            if (end-t>=2 and (np.all(z[t:end]>.027) or
                              np.all(np.linalg.norm(pos[t:end,:2]-origin[:2],axis=1)>.055))):
                break
            t += 1
        states[place:release] = "PLACED"
        states[release:t] = "RELEASED"
        supported[place:t] = True
        active[place:t] = 0
        events.append(dict(grasp_frame=grasp, lift_frame=lift, transport_frame=transport,
                           place_frame=place, release_frame=release, task_end_frame=release))
    return active, states, supported, events


def held_sides(confidence):
    return (confidence>0).any(0)


def settle(p, r, raw, supported, events, asset, fps=15.):
    """Blend a confirmed placement to a fixed support pose without changing the carry."""
    from .grasp import support_height
    for event in events:
        start, release = event["place_frame"], event["release_frame"]
        if start is None:
            continue
        stop = next(iter(np.flatnonzero(~supported[release:])+release),len(p))
        dest = np.median(raw[start:release+1],axis=0)
        target = r[start].copy()
        if asset["geom_kind"] in ("box","open_box","cylinder"):
            yaw = np.arctan2(target[1,0],target[0,0])
            target = Rotation.from_euler("z",yaw).as_matrix()
        else:
            from .transport import resting_rotation
            target = resting_rotation(target,asset)
        event["rest_adjustment_deg"] = float(np.rad2deg(Rotation.from_matrix(r[start].T@target).magnitude()))
        duration = (release-start)/fps
        # Ease out over the last half of the placement. Limit corrections
        # without hiding an unstable residual orientation from MuJoCo.
        requested = event["rest_adjustment_deg"]
        applied = min(requested,45.,180.*duration)
        if requested>applied:
            target = Slerp([0,1],Rotation.from_matrix([r[start],target]))(applied/requested).as_matrix()
        event.update(requested_rest_deg=requested, rest_adjustment_deg=applied,
                     rest_limited=bool(requested>applied), rest_mean_deg_s=applied/duration)
        x = np.clip(np.arange(stop-start)/(release-start),0.,1.)
        alpha = np.where(x<=.5, x, x+(x-.5)*(1-x)*2)
        r[start:stop] = Slerp([0,1],Rotation.from_matrix([r[start],target]))(alpha).as_matrix()
        floor = support_height(r[start:stop],asset)
        dest[2] = floor[-1]
        p[start:stop] = p[start]*(1-alpha[:,None])+alpha[:,None]*dest
        p[start:stop,2] = np.maximum(p[start:stop,2],floor)


def report(p, r, raw, events, asset, sources):
    from .grasp import support_height
    gap = float(p[-1,2]-support_height(r[-1:],asset)[0])
    tilt = float(np.rad2deg(np.arccos(np.clip(r[-1,2,2],-1.,1.))))
    end = events[-1]["release_frame"] if events else None
    drift = raw_drift = success = None
    if end is not None:
        drift = float(np.linalg.norm(p[end:]-p[end],axis=1).max())
        raw_drift = float(np.linalg.norm(raw[end:]-raw[end],axis=1).max())
        flat = asset["geom_kind"] in ("box","open_box","cylinder")
        success = abs(gap)<.005 and drift<.02 and (not flat or tilt<5.)
    return dict(placement_success=success, grasp_release_detected=end is not None,
                final_tilt_deg=tilt, final_bottom_gap_mm=1000*gap,
                post_place_drift_mm=None if drift is None else 1000*drift,
                raw_post_place_drift_mm=None if raw_drift is None else 1000*raw_drift,
                rotation_fallback_ratio=float(np.mean(sources[1:]!="kabsch")) if len(p)>1 else None)
