"""Post-fit refinement of the exported 21-joint skeleton, in metres."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .interaction import TIPS, convex_distance

BONES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
         (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
         (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]
PALM = [0,5,9,13,17]


def walls(half):
    """Non-overlapping floor and four walls, shared by MJCF and optimizer."""
    x,y,z = map(float,half)
    a = min(.004, .2*min(x,y,z))
    return [([0,0,a-z],[x,y,a])] + [
        part for sign in [-1,1] for part in (
            ([sign*(x-a),0,a],[a,y,z-a]),
            ([0,sign*(y-a),a],[x-2*a,a,z-a]))]


def surface(kind, half, paths, device):
    import torch
    h = torch.as_tensor(half,dtype=torch.float32,device=device)
    if kind == "extruded_mesh":
        if not paths:
            raise ValueError("Missing collision mesh")
        return convex_distance(paths,device)
    if kind == "open_box":
        components = torch.tensor(walls(half),dtype=h.dtype,device=device)

    def distance(p, inside_only=False):
        if kind == "ellipsoid":
            k = (p/h).norm(dim=-1)
            return (k-1)*torch.where(k>1e-6,k/(p/h.square()).norm(dim=-1).clamp_min(1e-6),h.min())
        if kind == "open_box":
            q = (p[...,None,:]-components[:,0]).abs()-components[:,1]
        elif kind == "cylinder":
            q = torch.stack((p[...,:2].norm(dim=-1)-h[0],p[...,2].abs()-h[2]),-1)
        else:
            q = p.abs()-h
        d = q.relu().norm(dim=-1)+q.amax(dim=-1).clamp_max(0)
        return d.amin(-1) if kind=="open_box" else d
    return distance


def support_height(r, asset):
    h = np.asarray(asset["collision_half_extents"])
    kind = asset["geom_kind"]
    if kind == "extruded_mesh":
        import trimesh
        vertices = np.concatenate([trimesh.load_mesh(f).vertices for f in asset["collision_mesh_paths"]])
    if kind == "ellipsoid":
        return np.linalg.norm(r[:,2]*h,axis=1)
    if kind == "extruded_mesh":
        return -(r[:,2] @ vertices.T).min(1)
    if kind == "cylinder":
        return np.linalg.norm(r[:,2,:2],axis=1)*h[0]+abs(r[:,2,2])*h[2]
    return abs(r[:,2])@h


def stabilize(pos, rot, active, asset, fps, legacy_rest=True):
    """Settle a released, nearly stationary object on its support plane."""
    p, r = pos.copy(), rot.copy()
    h = np.asarray(asset["collision_half_extents"])
    def support():
        return support_height(r, asset)
    # Limit isolated pose flips in noisy point tracks. Interpolate rotations on SO(3).
    for t in range(1,len(r)):
        rel = Rotation.from_matrix(r[t-1].T@r[t]).as_rotvec()
        limit = np.deg2rad(270)/max(fps,1.)
        if np.linalg.norm(rel)>limit:
            r[t] = r[t-1]@Rotation.from_rotvec(rel*limit/np.linalg.norm(rel)).as_matrix()
    contact = active.any(1) if legacy_rest else np.ones(len(p), bool)
    window = max(3,round(.27*fps))
    # Never flatten a free-flight interval, a moving object, or a brief dropout.
    for start in np.flatnonzero(contact[:-1] & ~contact[1:])+1:
        end = next(iter(np.flatnonzero(contact[start:])+start),len(p))
        if end-start < window:
            continue
        tail = p[end-window:end]
        if np.linalg.norm(np.ptp(tail,axis=0))>.06 or np.median(tail[:,2]) > max(h)+.055:
            continue
        begin = max(start,end-window)
        while begin>start and np.linalg.norm(p[begin-1]-np.median(tail,axis=0))<.05:
            begin -= 1
        angle = np.arctan2(r[begin,1,0],r[begin,0,0])
        rest = Rotation.from_euler('z',angle).as_matrix()
        alpha = np.minimum(1.,np.arange(1,end-begin+1)/window)
        r[begin:end] = Slerp([0,1],Rotation.from_matrix([r[begin],rest]))(alpha).as_matrix()
        dest = np.median(tail,axis=0)
        dest[2] = support()[-1 if end==len(p) else end-1]
        p[begin:end] = (1-alpha[:,None])*p[begin:end]+alpha[:,None]*dest
    p[:,2] = np.maximum(p[:,2],support())
    return p,r


def refine(joints, valid, confidence, pos, rot, asset, device, steps=100):
    """Bounded wrist and finger rotations preserve each segment length."""
    import torch
    if not valid.any() or not steps:
        return joints.copy()
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device=device)
    kind = asset["geom_kind"]
    half = np.asarray(asset["collision_half_extents"])
    sdf = surface(kind,half,asset.get("collision_mesh_paths"),device)
    idx = np.flatnonzero(valid)
    held = (confidence[idx]>0)
    contiguous = np.diff(idx)==1
    local = (joints[idx]-pos[idx,None])@rot[idx]
    # Reject discrete changes of contact side within one uninterrupted grasp.
    palm = local[:,PALM].mean(1)
    reference = local.copy()
    for t in range(1,len(idx)):
        if not (held[t] and held[t-1] and contiguous[t-1]):
            continue
        prev = reference[t-1,PALM].mean(0)
        jump = palm[t]-prev
        if np.linalg.norm(jump)>.065 and (np.dot(prev,palm[t])<0 or abs(jump[2])>.065):
            reference[t] -= jump
    if kind=="open_box":
        # Avoid switching through the floor of a container while holding its rim.
        reference[held,:,2] += np.maximum(0,-reference[held][:,PALM,2].mean(1))[:,None]
        # A palm approaching the outer rim cannot pass through the thin wall.
        # Choose the dominant outward normal once per uninterrupted approach.
        normals = np.zeros((len(idx),3))
        for start in np.flatnonzero(held & np.r_[True,~(held[:-1]&contiguous)]):
            end = start+1
            while end<len(idx) and held[end] and contiguous[end-1]:
                end += 1
            center = np.median(reference[start:min(start+4,end),PALM],axis=(0,1))
            axis = np.argmax(abs(center[:2])/half[:2])
            if abs(center[axis]) < .82*half[axis]:
                continue
            sign = np.sign(center[axis])
            normals[start:end,axis] = sign
            # Keep the palm outside. Tips can pass above the rim.
            depth = sign*reference[start:end,PALM,axis]
            reference[start:end,:,axis] += sign*np.maximum(0.,half[axis]+.008-depth.mean(1))[:,None]
        # Keep the initialization close to the observed wrist, even after
        # several consecutive frames of inconsistent wall assignments.
        delta = reference[:,:1]-local[:,:1]
        reference = local + delta / np.maximum(1.,np.linalg.norm(delta,axis=-1,keepdims=True)/.04)
        original_wrist = tensor(local[:,0])
        outward = tensor(normals)
        wall_at = (outward.abs()*tensor(half)).sum(-1)
    ref = tensor(reference)
    p,R = tensor(pos[idx]),tensor(rot[idx])
    mask = tensor(held)
    pairs = tensor(contiguous & held[1:] & held[:-1])
    n = len(idx)
    bones = torch.tensor(BONES,device=device)
    radii = tensor([.0105]+[.0075 if k in TIPS else .0065 for k in range(1,21)])
    bone_r = tensor([.0055 if a==0 else .0048 for a,b in BONES])
    weights = tensor(np.arange(1,8)/8)
    shift = torch.zeros((n,1,3),device=device,requires_grad=True)
    angles = torch.zeros((n,11,3),device=device,requires_grad=True)
    opt = torch.optim.Adam([dict(params=[shift],lr=.0025),dict(params=[angles],lr=.045)])
    def turn(v, q):
        # Unit quaternion parameterized by its imaginary-to-real ratio.
        u = .19*torch.tanh(q)
        a = torch.linalg.cross(u,v)
        return v+2*(a+torch.linalg.cross(u,a))/(1+u.square().sum(-1,keepdim=True))
    def pose():
        base = ref[:,:1]
        hand = turn(ref-base,angles[:,:1])+base
        fingers = hand[:,1:].reshape(n,5,4,3)
        root = fingers[:,:,:1]
        fingers = root + turn(fingers-root,angles[:,1:6,None])
        pip = fingers[:,:,1:2]
        distal = pip + turn(fingers[:,:,2:]-pip,angles[:,6:,None])
        return torch.cat([base,torch.cat([fingers[:,:,:2],distal],2).reshape(n,20,3)],1)+shift
    with torch.no_grad():
        distances = (sdf(ref[:,TIPS])-.0075).abs()
        # Pick persistent fingertip identities per continuous hold.
        chosen = distances.topk(2,largest=False).indices
        for start in np.flatnonzero(held & np.r_[True,~(held[:-1]&contiguous)]):
            end = start+1
            while end<n and held[end] and contiguous[end-1]:
                end+=1
            chosen[start:end] = distances[start:end].median(0).values.topk(2,largest=False).indices
        take = chosen[...,None].expand(-1,-1,3)
        anchor = ref[:,TIPS].gather(1,take)
        # Local contact normal from the initial surface, detached from the solve.
        eps = torch.eye(3,device=device)*.0005
        normal = torch.nn.functional.normalize(sdf(anchor[:,:,None]+eps)-sdf(anchor[:,:,None]-eps),dim=-1)
        target = anchor - normal*(sdf(anchor)-.0075)[...,None]
        # Carry an object-local point and normal over each stable segment.
        for t in range(1,n):
            if held[t] and held[t-1] and contiguous[t-1]:
                stay = (target[t]-target[t-1]).norm(dim=-1,keepdim=True)<.045
                target[t] = torch.where(stay, .85*target[t-1]+.15*target[t],target[t])
                normal[t] = torch.where(stay,normal[t-1],normal[t])
    contact_weight = 8 if kind == 'open_box' else 4
    for k in range(steps):
        opt.zero_grad()
        hand = pose()
        a,b = hand[:,bones[:,0]],hand[:,bones[:,1]]
        samples = a[:,:,None]+(b-a)[:,:,None]*weights[None,None,:,None]
        all_pts = torch.cat([hand,samples.flatten(1,2)],1)
        ds = sdf(all_pts,True)
        gap = torch.cat([ds[:,:21]-radii,ds[:,21:].reshape(n,-1,7).amin(-1)-bone_r],1)
        pen = (-gap+.0004).relu().square()
        if kind=="open_box":
            plane = (hand*outward[:,None]).sum(-1)-wall_at[:,None]
            # Fingers can curl over the top edge, but not tunnel through a side.
            clearance = torch.maximum(plane, hand[...,2]-float(half[2]))
            outside = (radii-clearance).relu().square().amax(1)*outward.abs().sum(1)
            pen = torch.cat((pen,outside[:,None]),1)
        collision = pen.amax(1)+pen.topk(6,dim=1).values.mean(1)+pen.mean(1)
        tips = hand[:,TIPS].gather(1,take)
        contact = (sdf(tips)-.0075).square().mean(1)
        move = tips-target
        align = (move*normal).sum(-1).square().mean(1)
        z = (hand*R[:,None,2]).sum(-1)+p[:,2,None]
        table = (radii-z).relu().square().amax(1)
        prior = (hand-ref).square().mean((1,2)) + .00008*angles.square().mean((1,2))
        if kind == "open_box":
            prior = prior + 4*(hand[:,0]-original_wrist).norm(dim=-1).sub(.055).relu().square()
        loss = (65*collision+35*table+mask*(contact_weight*contact+.45*align)+prior).mean()
        if n>1:
            slip = (tips[1:]-tips[:-1]).square().mean((1,2))
            smooth = (shift[1:]-shift[:-1]).square().mean((1,2))
            loss = loss + ((1.2*slip+smooth)*pairs).mean()
        loss.backward()
        if k==int(.75*steps):
            for group in opt.param_groups:
                group["lr"] *= .2
        opt.step()
    result = joints.copy()
    result[idx] = (pose().detach() @ R.transpose(1,2)+p[:,None]).cpu().numpy()
    if not np.isfinite(result[idx]).all():
        raise ValueError("Non-finite refined hand pose")
    return result

