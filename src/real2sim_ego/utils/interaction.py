"""Contact evidence in image and world space, plus convex collision distances."""
import numpy as np
import cv2
from scipy.ndimage import binary_closing, binary_opening, median_filter
from .hand_depth import project

TIPS = [4, 8, 12, 16, 20]


def classify(joints, valid, obj, masks, seen, poses, K):
    """0 = free, 1 = image-supported depth recovery, 2 = close 3D grasp."""
    n = len(obj)
    tips = joints[:, TIPS]
    delta = tips - obj[:,None]
    camera = poses[:,:3,3]
    cam = (tips - camera[:,None]) @ poses[:,:3,:3]
    separation = np.full(n, np.inf)
    for t in np.flatnonzero(valid):
        if not masks[t].any():
            continue
        uv = np.rint(project(cam[t], K[t])).astype(int)
        h,w = masks[t].shape
        x,y = uv.T
        use = (cam[t,:,2] > .05) & (x>=0) & (x<w) & (y>=0) & (y<h)
        if use.any():
            dist = cv2.distanceTransform((~masks[t]).astype(np.uint8), cv2.DIST_L2, 5)
            separation[t] = dist[y[use],x[use]].min()*960/w
    gap = np.linalg.norm(delta, axis=2).min(1)
    # Reject a departing hand even when its forearm still overlaps the mask.
    hand = np.median(tips, axis=1)
    dh = hand[np.minimum(np.arange(n)+2,n-1)] - hand[np.maximum(np.arange(n)-2,0)]
    do = obj[np.minimum(np.arange(n)+2,n-1)] - obj[np.maximum(np.arange(n)-2,0)]
    speed = np.linalg.norm(do,axis=1)
    together = (speed > .012) & ((dh*do).sum(1) > .25*speed**2)
    moving = median_filter(together.astype(int), size=3) > 0
    near = (separation < 32) & seen & valid
    supported = near & ((gap < .115) | ((gap < .38) & moving))
    # Close only internal gaps with occlusion or continuing fingertip support.
    closed = binary_closing(supported, structure=np.ones(4)) & valid
    supported |= closed & ((separation < 40) | ~masks.any(axis=(1,2)))
    supported = binary_opening(supported, structure=np.ones(2))
    return np.where(supported, np.where(gap < .115, 2, 1), 0).astype(np.uint8)


def convex_distance(paths, device):
    """Signed distance to each convex part. Exact exterior distances use faces and edges."""
    import torch
    import trimesh
    parts = []
    for path in paths:
        hull = trimesh.load_mesh(path, process=False).convex_hull
        def tensor(x):
            return torch.tensor(np.array(x), dtype=torch.float32, device=device)
        vertices = tensor(hull.vertices)
        tri = vertices[torch.as_tensor(hull.faces.copy(), dtype=torch.long, device=device)]
        normal = tensor(hull.face_normals)
        edges = tri.roll(-1,1)-tri
        inward = torch.cross(normal[:,None,:].expand_as(edges),edges,dim=-1)
        parts.append((tri, edges, normal, inward, (tri[:,0]*normal).sum(-1)))

    def distance(p, inside_only=False):
        # For interior penalties the nearest supporting plane suffices.
        import torch
        flat = p.reshape(-1,3)
        values = []
        for tri, edges, normal, inward, offset in parts:
            chunks = []
            for pts in flat.split(max(32, 160000//len(tri))):
                with torch.no_grad():
                    planes = pts @ normal.T - offset
                    face = planes.argmax(1)
                    if not inside_only:
                        diff = pts[:,None,None,:] - tri
                        valid = ((diff*inward).sum(-1) >= -1e-9).all(-1)
                        u = ((diff*edges).sum(-1)/edges.square().sum(-1).clamp_min(1e-16)).clamp(0,1)
                        edge_delta = diff - u[...,None]*edges
                        edge_sq, edge_id = edge_delta.square().sum(-1).min(-1)
                        best = torch.where(valid, planes.square(), edge_sq).argmin(1)
                        row = torch.arange(len(pts), device=device)
                        edge_pt = pts-edge_delta[row,best,edge_id[row,best]]
                        use_edge = ~valid[row,best] & (planes.amax(1)>0)
                d = (pts*normal[face]).sum(-1)-offset[face]
                if not inside_only:
                    plane_d = (pts*normal[best]).sum(-1)-offset[best]
                    d = torch.where(use_edge, (pts-edge_pt).norm(dim=-1),
                                    torch.where(d > 0, plane_d.abs(), d))
                chunks.append(d)
            values.append(torch.cat(chunks).reshape(p.shape[:-1]))
        return torch.stack(values).amin(0)
    return distance
