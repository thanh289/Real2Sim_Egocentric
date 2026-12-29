"""Static landmark PnP and camera-compensated interaction proposals."""
import cv2
import numpy as np


def lift(uv, depth, K, pose):
    x, y = np.rint(uv).astype(int).T
    rays = (uv - K[:2, 2]) / K.diagonal()[:2]
    xyz = np.column_stack((rays, np.ones(len(x)))) * depth[y, x, None]
    return xyz @ pose[:3, :3].T + pose[:3, 3]


def camera_path(frames, hands, geom):
    """Keep world landmarks across frames, replenish only on trusted views."""
    depth = geom["depth_maps"]
    K = np.median(geom["intrinsics_px"], axis=0).astype(np.float64)
    poses = geom["T_world_from_cam"].copy()
    h, w = frames.shape[1:3]
    counts = np.zeros(len(frames), np.int32)
    uv = np.empty((0, 2), np.float32)
    xyz = np.empty((0, 3))
    for t, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        blocked = cv2.dilate(hands[t].astype(np.uint8), np.ones((35, 35), np.uint8))
        allowed = (blocked == 0) & geom["valid_depth_masks_bool"][t] & (depth[t] > .15)
        if t:
            poses[t] = poses[t-1]
        if t and len(uv):
            q, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, uv, None, winSize=(25, 25))
            rev, sb, _ = cv2.calcOpticalFlowPyrLK(gray, prev, q, None, winSize=(25, 25))
            x, y = np.rint(q).astype(int).T
            keep = (st[:, 0] > 0) & (sb[:, 0] > 0) & (np.linalg.norm(rev-uv, axis=1) < 1.5)
            keep &= (x >= 1) & (x < w-1) & (y >= 1) & (y < h-1)
            keep &= blocked[y.clip(0,h-1), x.clip(0,w-1)] == 0
            uv, xyz = q[keep], xyz[keep]
            if len(uv) >= 12:
                ok, r, p, ids = cv2.solvePnPRansac(
                    xyz, uv, K, None, iterationsCount=200, reprojectionError=4.,
                    confidence=.999, flags=cv2.SOLVEPNP_EPNP)
                if ok and len(ids) >= max(10, .35*len(uv)):
                    idx = ids.ravel()
                    r, p = cv2.solvePnPRefineLM(xyz[idx], uv[idx], K, None, r, p)
                    R = cv2.Rodrigues(r)[0].T
                    center = -R @ p.ravel()
                    if (np.linalg.norm(center-poses[t-1,:3,3]) < .22 and
                            np.trace(R.T @ poses[t-1,:3,:3]) > 2.75):
                        poses[t,:3,:3], poses[t,:3,3] = R, center
                        uv, xyz = uv[idx], xyz[idx]
                        counts[t] = len(idx)
        if len(uv) < 180 and (not t or counts[t] or len(uv) < 12):
            mask = allowed.astype(np.uint8)
            for pt in uv:
                cv2.circle(mask, tuple(np.rint(pt).astype(int)), 10, 0, -1)
            new = cv2.goodFeaturesToTrack(gray, 450-len(uv), .008, 11, mask=mask)
            if new is not None:
                pts = new[:, 0]
                xyz = np.vstack((xyz, lift(pts, depth[t], K, poses[t])))
                uv = np.vstack((uv, pts))
        prev = gray
    geom["camera_inliers"] = counts
    geom["T_world_from_cam"] = poses
    geom["intrinsics_px"][:] = K


def motion_seeds(frames, left, right, heights, geom):
    """Find moving regions next to each hand at their actual interaction frame."""
    T, h, w = heights.shape
    scale = .5
    size = (w//2, h//2)
    gray = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), size) for f in frames]
    yy, xx = np.indices(gray[0].shape)
    uv = np.column_stack((xx.ravel(), yy.ravel())) * 2
    candidates = [[], []]
    poses = geom["T_world_from_cam"]
    K = geom["intrinsics_px"][0]
    for t in range(3, T-3, 3):
        if not geom["camera_inliers"][t+1]:
            continue
        flow = cv2.calcOpticalFlowFarneback(gray[t], gray[t+1], None, .5, 4, 11, 4, 5, 1.2, 0)
        world = lift(uv, geom["depth_maps"][t], K, poses[t])
        nxt = (world - poses[t+1,:3,3]) @ poses[t+1,:3,:3]
        projected = nxt[:,:2] / nxt[:,2:].clip(.1) * K.diagonal()[:2] + K[:2,2]
        residual = np.linalg.norm(flow - ((projected-uv)*scale).reshape(flow.shape), axis=2)
        masks = [m[t,::2,::2].astype(np.uint8) for m in (left, right)]
        free = cv2.dilate(masks[0] | masks[1], np.ones((7,7),np.uint8)) == 0
        z = heights[t,::2,::2]
        moving = free & (z > .009) & (z < .25) & (residual > 1.5)
        dist = cv2.distanceTransform(moving.astype(np.uint8), cv2.DIST_L2, 5)
        for side, hand in enumerate(masks):
            if not hand.any():
                continue
            near = cv2.distanceTransform(1-hand, cv2.DIST_L2, 5)
            score = dist * residual.clip(0,22) * np.exp(-near/21) * (near < 45)
            y, x = np.unravel_index(score.argmax(), score.shape)
            if score[y,x] > 6:
                candidates[side].append((float(score[y,x]), t, 2*x, 2*y))
    for group in candidates:
        if group:
            best = max(group)
            yield best
            other = [c for c in group if abs(c[1]-best[1]) >= 12]
            if other:
                yield max(other)


def rank_track(masks, left, right, geom):
    """Score sustained hand contact during world-relative object displacement."""
    n = len(masks)
    centers = np.full((n,3), np.nan)
    contact = np.zeros((n,2), bool)
    for t, m in enumerate(masks):
        y, x = np.where(m & geom["valid_depth_masks_bool"][t])
        if len(x) < 25 or len(x) > .22*m.size:
            continue
        pts = np.column_stack((x,y))[::max(1,len(x)//500)]
        centers[t] = np.median(lift(pts, geom["depth_maps"][t],
                                    geom["intrinsics_px"][t], geom["T_world_from_cam"][t]), axis=0)
        border = cv2.dilate(m.astype(np.uint8), np.ones((15,15),np.uint8)) > 0
        contact[t] = [np.count_nonzero(border & hand[t]) >= 12 for hand in (left,right)]
    good = np.isfinite(centers[:,0])
    if good.sum() < 4:
        return 0., contact
    pos = centers[good]
    span = np.linalg.norm(np.percentile(pos,90,axis=0)-np.percentile(pos,10,axis=0))
    delta = np.linalg.norm(centers[3:] - centers[:-3], axis=1)
    motion = np.nan_to_num((delta-.012).clip(0,.08))
    support = (motion[:,None] * (contact[3:] | contact[:-3])).sum(axis=0)
    score = min(span,.35) * (support.max()+.005) * good.mean()
    return float(score * (1 if good[0] else .1)), contact
