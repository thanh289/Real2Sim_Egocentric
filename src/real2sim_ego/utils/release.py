"""Keep a released hand outside the rim without attaching it to the object."""
import numpy as np
from scipy.spatial.transform import Rotation


def clear_rim(joints, original, valid, confidence, pos, rot, asset, events):
    if asset["geom_kind"] != "open_box":
        return joints
    from .grasp import BONES, walls
    result = joints.copy()
    half = np.asarray(asset["collision_half_extents"])
    up = np.array([0.,0.,1.])
    # Any convex combination of the outward and upper normals separates the
    # box from a hand above or outside the rim. All capsule endpoints must
    # clear the same plane, so the entire segment clears it as well.
    angles = np.linspace(0,np.pi/2,31)
    for event in events:
        # Brief contact dropouts can also occur while reaching or carrying.
        # Only correct actual wall crossings, leaving the grip detector unchanged.
        a,b = np.asarray(BONES).T
        end = event["place_frame"] if event["place_frame"] is not None else len(pos)
        for t in range(event["grasp_frame"],end):
            if not valid[t] or confidence[t]>0:
                continue
            local = (result[t]-pos[t])@rot[t]
            pts = local[a,None]+(local[b]-local[a])[:,None]*np.linspace(0,1,41)[None,:,None]
            if not any(np.any((np.abs(pts-c)<h).all(-1)) for c,h in walls(half)):
                continue
            sides = np.vstack([np.eye(3)[:2],-np.eye(3)[:2],up])
            sides = sides[(sides@local[0]) > .8*(abs(sides)@half)]
            if not len(sides):
                continue
            gaps = (abs(sides)@half)+.011-(local@sides.T).min(0)
            move = (gaps[:,None]*sides)@rot[t].T
            move[:,2] += np.maximum(0,.011-result[t,:,2].min()-move[:,2])
            result[t] += move[np.linalg.norm(move,axis=1).argmin()]

        start = event["place_frame"]
        if start is None:
            continue
        contact = np.flatnonzero((confidence[:start]>0)&valid[:start])
        if not len(contact) or contact[-1]<event["grasp_frame"]:
            continue
        k = contact[-1]
        wrist = (result[k,0]-pos[k])@rot[k]
        axis = int(np.argmax(abs(wrist[:2])/half[:2]))
        if abs(wrist[axis]) < half[axis]*.85:
            continue
        side = np.eye(3)[axis]*np.sign(wrist[axis])
        normals = np.cos(angles[:,None])*side+np.sin(angles[:,None])*up
        planes = np.abs(normals)@half
        turns = Rotation.from_rotvec(np.linspace(0,1.12,32)[:,None]*np.cross(up,side)).as_matrix()
        # Look ahead to avoid abrupt changes between sideways and upward motion.
        states, links, frames = [], [], []
        for t in range(start,len(pos)):
            if confidence[t]>0 or any(e["grasp_frame"]==t for e in events):
                break
            if not valid[t]:
                continue
            local = (original[t]-pos[t])@rot[t]
            if np.min(local@side)>half[axis]+.035 or local[:,2].min()>half[2]+.035:
                break
            # Rigid wrist rotation + minimal separating translation preserves bone lengths.
            poses = (local-local[0])@turns.transpose(0,2,1)+local[0]
            margins = poses@normals.T - planes
            margins[:,0] -= .003
            distance = np.maximum(.0085-margins.min(axis=1),0)
            shift = distance[...,None]*normals
            table = (poses@rot[t,2]).min(axis=1)[:,None]+pos[t,2]+shift@rot[t,2]
            shift += np.maximum(.011-table,0)[...,None]*rot[t,2]
            candidates = poses[:,None]+shift[:,:,None]
            motion = ((candidates-local)**2).sum(-1).mean(-1)
            length = np.linalg.norm(shift,axis=-1)
            cost = motion + .35*length**2 + 2000*np.maximum(0,length-.071)**2
            # Retain one separating plane for each wrist angle.
            ids = np.arange(len(turns)),cost.argmin(1)
            options = candidates[ids]@rot[t].T+pos[t]
            prev = states[-1] if states else result[k:k+1]
            transition = ((options[:,None]-prev)**2).sum(-1).mean(-1)
            transition *= 4./(t-(frames[-1] if frames else k))
            if states:
                transition += total[None,:]
            total = cost[ids]+transition.min(1)
            links.append(transition.argmin(1))
            states.append(options)
            frames.append(t)
        if frames:
            choice = total.argmin()
            for t, options, link in zip(frames[::-1],states[::-1],links[::-1]):
                result[t] = options[choice]
                choice = link[choice]
    return result
