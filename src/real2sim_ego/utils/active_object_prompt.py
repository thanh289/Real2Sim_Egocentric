"""Motion- & 3D-elevation-grounded Frame-0 active-object prompt discovery for SAM 2 instance tracking.

Solves all three failure modes of raw semantic `EgoHOS` object masks:
1. Touching-object merge: EgoHOS merges touching fruits (`2 corns + orange + pepper`) into one blob.
2. Idle resting hand: EgoHOS highlights stationary objects casually touched by the non-working hand.
3. Brown-on-brown objects & uneven desk lighting (e.g. brown cardboard box on sunlit/shadowed wooden
   table): combines spatially-varying normalized-convolution `local_table_lab(y, x)`, cast-shadow
   suppression, MoGe-2 Frame-0 3D tabletop elevation (`z_world_0`), AND MoGe-2 3D height disappearance
   (`z_world_0 -> z_world_t ~ 0`) across chained-homography warps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class Frame0ObjectPrompt:
    pos_points_xy: np.ndarray        # (K_pos, 2) float32 `[x, y]` positive clicks on Frame 0
    neg_points_xy: np.ndarray        # (K_neg, 2) float32 `[x, y]` negative clicks on adjacent static clutter
    box_xyxy: Optional[np.ndarray]   # (4,) float32 `[x1, y1, x2, y2]` tight candidate box on Frame 0
    candidate_mask_0: np.ndarray     # (H, W) bool coarse moved-object region at Frame 0
    score_map_0: np.ndarray          # (H, W) float32 diagnostic heatmap at Frame 0


def _filter_ego_arms_only(hand_mask: np.ndarray) -> np.ndarray:
    """Keep workspace-level hand/arm components (`area >= 250` and `y_bot >= 0.26 * H`),
    preserving hands above long sleeves/wristwatches while discarding tiny far-background coworker blobs.
    """
    H, W = hand_mask.shape
    u8 = (hand_mask > 0).astype(np.uint8)
    u8_bridged = cv2.dilate(u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(u8_bridged, connectivity=8)
    keep_bridged = np.zeros((H, W), dtype=bool)
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        y_top = int(stats[cid, cv2.CC_STAT_TOP])
        y_bot = y_top + int(stats[cid, cv2.CC_STAT_HEIGHT])
        if area >= 250 and y_bot >= int(H * 0.26):
            keep_bridged |= (labels == cid)
    return (hand_mask > 0) & keep_bridged


def _distal_hand_tips_mask(ego_arm_mask: np.ndarray) -> np.ndarray:
    """Keep the distal hand/fingertip portion of an ego arm (excluding lower-border forearm/shirt)."""
    H, _ = ego_arm_mask.shape
    out = ego_arm_mask.copy()
    out[int(H * 0.85) :, :] = False
    return out


def _smooth_local_table_lab(lab0: np.ndarray, table_ref_mask: np.ndarray) -> np.ndarray:
    """Compute spatially-varying bare-table LAB color field `(H, W, 3)` via normalized Gaussian
    convolution over confirmed bare-table pixels.

    Accurately models strong window glare on one side of a wooden desk vs darker shade on the other!
    """
    w = table_ref_mask.astype(np.float32)
    if np.count_nonzero(table_ref_mask) < 50:
        med = np.array([165.0, 134.0, 152.0], dtype=np.float32)
        return np.broadcast_to(med, lab0.shape).copy()

    global_med = np.median(lab0[table_ref_mask], axis=0).astype(np.float32)
    w_blur = cv2.GaussianBlur(w, (0, 0), sigmaX=65.0, sigmaY=65.0)
    out = np.empty_like(lab0, dtype=np.float32)
    for c in range(3):
        num = cv2.GaussianBlur(lab0[..., c] * w, (0, 0), sigmaX=65.0, sigmaY=65.0)
        out[..., c] = np.where(w_blur > 0.03, num / np.maximum(w_blur, 1e-4), global_med[c])
    return out


def _warp_frames_to_ref_chained(
    frames_rgb: np.ndarray,
    fg_exclude_masks: np.ndarray,
    z_world_maps: Optional[np.ndarray] = None,
    stride: int = 2,
) -> List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]:
    """Warp sampled frames `(t, rgb_warped, fg_warped, valid_fov, z_warped)` into Frame-0 coordinates
    via incremental frame-to-frame homography chaining + direct Frame-0 anchor refinement.
    """
    T, H, W, _ = frames_rgb.shape
    grays = [cv2.cvtColor(frames_rgb[t], cv2.COLOR_RGB2GRAY) for t in range(T)]

    desk_band = np.zeros((H, W), dtype=bool)
    desk_band[int(H * 0.24) : int(H * 0.84), int(W * 0.02) : int(W * 0.98)] = True

    bg_mask_0 = ((~fg_exclude_masks[0]) & desk_band).astype(np.uint8) * 255
    p0_anchor = cv2.goodFeaturesToTrack(grays[0], maxCorners=450, qualityLevel=0.01, minDistance=12, mask=bg_mask_0)

    H_0_from_t = np.eye(3, dtype=np.float64)
    ones_u8 = np.ones((H, W), dtype=np.uint8) * 255
    warped_list: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]] = []

    for t in range(1, T):
        bg_prev = ((~fg_exclude_masks[t - 1]) & desk_band).astype(np.uint8) * 255
        p_prev = cv2.goodFeaturesToTrack(grays[t - 1], maxCorners=400, qualityLevel=0.01, minDistance=12, mask=bg_prev)
        H_prev_from_t = np.eye(3, dtype=np.float64)
        if p_prev is not None and len(p_prev) >= 12:
            p_curr, st, _ = cv2.calcOpticalFlowPyrLK(
                grays[t - 1], grays[t], p_prev, None, winSize=(25, 25), maxLevel=4
            )
            good = st.reshape(-1) == 1
            if np.count_nonzero(good) >= 10:
                src = p_curr[good].reshape(-1, 2)
                dst = p_prev[good].reshape(-1, 2)
                u = np.clip(np.rint(src[:, 0]).astype(int), 0, W - 1)
                v = np.clip(np.rint(src[:, 1]).astype(int), 0, H - 1)
                ok = (~fg_exclude_masks[t, v, u]) & desk_band[v, u]
                if np.count_nonzero(ok) >= 8:
                    H_step, _ = cv2.findHomography(src[ok], dst[ok], cv2.RANSAC, 2.5)
                    if H_step is not None:
                        H_prev_from_t = H_step

        H_0_from_t = H_0_from_t @ H_prev_from_t
        if abs(H_0_from_t[2, 2]) > 1e-8:
            H_0_from_t = H_0_from_t / H_0_from_t[2, 2]

        # Direct anchor refinement against Frame 0 when overlap allows
        if p0_anchor is not None and len(p0_anchor) >= 16:
            try:
                H_t_from_0 = np.linalg.inv(H_0_from_t)
                p_init = cv2.perspectiveTransform(p0_anchor.astype(np.float32), H_t_from_0)
                in_fov = (
                    (p_init[:, 0, 0] >= 8)
                    & (p_init[:, 0, 0] < W - 8)
                    & (p_init[:, 0, 1] >= 8)
                    & (p_init[:, 0, 1] < H - 8)
                )
                if np.count_nonzero(in_fov) >= 18:
                    sub_p0 = p0_anchor[in_fov].astype(np.float32)
                    sub_guess = p_init[in_fov].astype(np.float32)
                    p_refined, st_ref, _ = cv2.calcOpticalFlowPyrLK(
                        grays[0],
                        grays[t],
                        sub_p0,
                        sub_guess.copy(),
                        winSize=(25, 25),
                        maxLevel=3,
                        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                    )
                    good_r = st_ref.reshape(-1) == 1
                    if np.count_nonzero(good_r) >= 14:
                        src_r = p_refined[good_r].reshape(-1, 2)
                        dst_r = sub_p0[good_r].reshape(-1, 2)
                        ur = np.clip(np.rint(src_r[:, 0]).astype(int), 0, W - 1)
                        vr = np.clip(np.rint(src_r[:, 1]).astype(int), 0, H - 1)
                        ok_r = (~fg_exclude_masks[t, vr, ur]) & desk_band[vr, ur]
                        if np.count_nonzero(ok_r) >= 12:
                            H_direct, inl = cv2.findHomography(src_r[ok_r], dst_r[ok_r], cv2.RANSAC, 3.0)
                            if H_direct is not None and inl is not None and int(inl.sum()) >= 10:
                                H_0_from_t = H_direct
            except np.linalg.LinAlgError:
                pass

        if t % max(1, stride) == 0 or t == T - 1:
            w_rgb = cv2.warpPerspective(frames_rgb[t], H_0_from_t, (W, H), flags=cv2.INTER_LINEAR)
            w_fg = (
                cv2.warpPerspective(fg_exclude_masks[t].astype(np.uint8) * 255, H_0_from_t, (W, H), flags=cv2.INTER_NEAREST)
                > 0
            )
            w_fov = cv2.warpPerspective(ones_u8, H_0_from_t, (W, H), flags=cv2.INTER_NEAREST) > 0
            w_z = None
            if z_world_maps is not None:
                w_z = cv2.warpPerspective(z_world_maps[t].astype(np.float32), H_0_from_t, (W, H), flags=cv2.INTER_LINEAR)
            warped_list.append((t, w_rgb, w_fg, w_fov, w_z))

    return warped_list


def _sobel_energy(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.GaussianBlur(np.sqrt(gx ** 2 + gy ** 2), (13, 13), 0)


def _estimate_tabletop_workspace_and_objectness(
    frame_rgb_0: np.ndarray,
    hand_mask_0: np.ndarray,
    table_inliers_0: Optional[np.ndarray] = None,
    pts_world_0: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(objectness_0 [0..1], local_table_lab [H, W, 3], workspace_mask [H, W] bool)`."""
    H, W, _ = frame_rgb_0.shape
    lab0 = cv2.GaussianBlur(cv2.cvtColor(frame_rgb_0, cv2.COLOR_RGB2LAB), (7, 7), 0).astype(np.float32)

    if table_inliers_0 is not None and np.count_nonzero(table_inliers_0 > 0) >= 300:
        t_u8 = cv2.morphologyEx(
            (table_inliers_0 > 0).astype(np.uint8) * 255,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        )
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(t_u8, connectivity=8)
        if n_cc > 1:
            largest_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            ys, xs = np.where(labels == largest_id)
        else:
            ys, xs = np.where(table_inliers_0 > 0)
        hull = cv2.convexHull(np.stack([xs, ys], axis=-1).astype(np.int32))
        hull_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillConvexPoly(hull_mask, hull, 255)
        # Erode top & bottom vertically (18px) to exclude back laptop screen & front desk-rim pants gap!
        hull_mask = cv2.erode(hull_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 37)))
        workspace = hull_mask > 0
        table_ref_mask = (table_inliers_0 > 0) & (~hand_mask_0) & workspace
    else:
        seed_box = np.zeros((H, W), dtype=bool)
        seed_box[int(H * 0.44) : int(H * 0.74), int(W * 0.22) : int(W * 0.78)] = True
        seed_valid = seed_box & (~hand_mask_0)
        seed_lab = (
            np.median(lab0[seed_valid], axis=0)
            if np.count_nonzero(seed_valid) >= 100
            else np.array([165.0, 134.0, 152.0], dtype=np.float32)
        )
        ab_dist = np.linalg.norm(lab0[..., 1:3] - seed_lab[1:3], axis=-1)
        l_dist = np.abs(lab0[..., 0] - seed_lab[0])
        like_table = (ab_dist < 17.5) & (l_dist < 68.0)
        like_table[: int(H * 0.23), :] = False
        like_table[int(H * 0.85) :, :] = False
        t_u8 = cv2.morphologyEx(
            like_table.astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
        )
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(t_u8, connectivity=8)
        if n_cc > 1:
            largest_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            ys, xs = np.where(labels == largest_id)
            hull = cv2.convexHull(np.stack([xs, ys], axis=-1).astype(np.int32))
            hull_mask = np.zeros((H, W), dtype=np.uint8)
            cv2.fillConvexPoly(hull_mask, hull, 255)
            hull_mask = cv2.erode(hull_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 39)))
            workspace = hull_mask > 0
            # Exclude darkened arm-shadow regions from `table_ref_mask` so `local_table_lab` reflects unshadowed table
            hand_shadow_zone = cv2.dilate(hand_mask_0.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (75, 75))) > 0
            clean_ref = (labels == largest_id) & (~hand_shadow_zone) & workspace
            table_ref_mask = clean_ref if np.count_nonzero(clean_ref) >= 200 else ((labels == largest_id) & (~hand_mask_0) & workspace)
        else:
            workspace = np.zeros((H, W), dtype=bool)
            workspace[int(H * 0.28) : int(H * 0.78), int(W * 0.01) : int(W * 0.98)] = True
            table_ref_mask = seed_valid

    workspace[int(H * 0.82) :, :] = False
    local_table_lab = _smooth_local_table_lab(lab0, table_ref_mask)

    d_l = (lab0[..., 0] - local_table_lab[..., 0]) * 0.62
    d_ab = np.linalg.norm(lab0[..., 1:3] - local_table_lab[..., 1:3], axis=-1) * 1.70
    color_diff = np.sqrt(d_l ** 2 + d_ab ** 2)
    color_prob = np.clip((color_diff - 10.0) / 18.0, 0.0, 1.0)

    grad_mag = cv2.GaussianBlur(_sobel_energy(frame_rgb_0), (15, 15), 0)
    edge_prob = np.clip((grad_mag - 10.5) / 22.0, 0.0, 1.0)

    vis_obj_prob = np.maximum(color_prob, 0.88 * edge_prob)

    # Cast-shadow suppression: darker than local bare wood (`d_l < -4`), low chromatic hue shift (`d_ab < 15`),
    # and smooth interior (`edge_prob < 0.35`) -> soft arm cast shadow on the desk, NOT a physical object!
    is_cast_shadow = (lab0[..., 0] < local_table_lab[..., 0] - 6.0) & (d_ab < 15.5) & (edge_prob < 0.35)
    vis_obj_prob = np.where(is_cast_shadow, 0.04 * vis_obj_prob, vis_obj_prob)

    # MoGe-2 3D height above z=0 table plane: flat table plane pixels (shadows & empty `P_end`) get 0.0!
    if pts_world_0 is not None and pts_world_0.shape[:2] == (H, W):
        z_h = np.nan_to_num(pts_world_0[..., 2], nan=0.0)
        elev_prob = np.clip((z_h - 0.007) / 0.018, 0.0, 1.0)
        on_flat_table = (z_h < 0.005)
        if table_inliers_0 is not None:
            on_flat_table = on_flat_table | (table_inliers_0 > 0)
        # Allow ultra-thin flat objects (5-8mm lids) if strong visual contrast, otherwise require 3D height!
        obj_prob = np.where(
            on_flat_table,
            np.where((vis_obj_prob > 0.75) & (~is_cast_shadow) & (z_h > 0.003), 0.35 * vis_obj_prob, 0.0),
            np.maximum(elev_prob, 0.80 * vis_obj_prob),
        )
    else:
        obj_prob = vis_obj_prob

    return obj_prob.astype(np.float32), local_table_lab.astype(np.float32), workspace


def discover_moved_object_prompt_frame0(
    frames_rgb: np.ndarray,
    left_hand_masks: np.ndarray,
    right_hand_masks: np.ndarray,
    table_inliers_0: Optional[np.ndarray] = None,
    pts_world_0: Optional[np.ndarray] = None,
    z_world_maps: Optional[np.ndarray] = None,
    fallback_contact_mask: Optional[np.ndarray] = None,
) -> Frame0ObjectPrompt:
    """Identify the single Frame-0 tabletop object that was grasped and moved during the clip."""
    T, H, W, _ = frames_rgb.shape
    raw_union = (left_hand_masks > 0) | (right_hand_masks > 0)
    ego_arms = np.stack([_filter_ego_arms_only(raw_union[t]) for t in range(T)], axis=0)

    # Tight 13px padding at Frame 0 when 3D elevation is available so objects near fingertips aren't clipped
    pad0_sz = 13 if pts_world_0 is not None else 21
    k_pad0 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad0_sz, pad0_sz))
    k_padt = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    k_visit = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (75, 75))

    hand_pad_0 = cv2.dilate(ego_arms[0].astype(np.uint8), k_pad0, iterations=1) > 0
    hand_pad_all = np.stack(
        [cv2.dilate(ego_arms[t].astype(np.uint8), k_padt, iterations=1) > 0 for t in range(T)],
        axis=0,
    )

    obj_prob_0, local_table_lab, workspace = _estimate_tabletop_workspace_and_objectness(
        frames_rgb[0], hand_pad_0, table_inliers_0=table_inliers_0, pts_world_0=pts_world_0
    )

    warped = _warp_frames_to_ref_chained(frames_rgb, fg_exclude_masks=hand_pad_all, z_world_maps=z_world_maps, stride=2)
    lab0 = cv2.GaussianBlur(cv2.cvtColor(frames_rgb[0], cv2.COLOR_RGB2LAB), (7, 7), 0).astype(np.float32)
    edge0 = _sobel_energy(frames_rgb[0])
    z0_map = np.nan_to_num(pts_world_0[..., 2], nan=0.0).astype(np.float32) if pts_world_0 is not None else None

    hand_visit_frames = np.zeros((H, W), dtype=np.int32)
    first_hand_visit = np.full((H, W), T + 1, dtype=np.int32)

    for t, _, w_fg, _, _ in warped:
        if t < 2:
            continue
        w_tips = _distal_hand_tips_mask(w_fg)
        w_reach = cv2.dilate(w_tips.astype(np.uint8), k_visit, iterations=1) > 0
        hand_visit_frames += w_reach.astype(np.int32)
        newly = w_reach & (first_hand_visit > t)
        first_hand_visit[newly] = t

    dist0_to_table = np.sqrt(
        (np.abs(lab0[..., 0] - local_table_lab[..., 0]) * 0.55) ** 2
        + (np.linalg.norm(lab0[..., 1:3] - local_table_lab[..., 1:3], axis=-1) * 1.65) ** 2
    ) + 0.50 * np.maximum(edge0 - 7.5, 0.0)

    post_visit_scores: List[np.ndarray] = []
    for t, w_rgb, w_fg, w_fov, w_z in warped:
        unocc_post = (~hand_pad_0) & (~w_fg) & w_fov & workspace & (t > first_hand_visit + 2)
        if not np.any(unocc_post):
            continue

        w_lab = cv2.GaussianBlur(cv2.cvtColor(w_rgb, cv2.COLOR_RGB2LAB), (7, 7), 0).astype(np.float32)
        w_edge = _sobel_energy(w_rgb)

        d_l = np.abs(lab0[..., 0] - w_lab[..., 0]) * 0.62
        d_ab = np.linalg.norm(lab0[..., 1:3] - w_lab[..., 1:3], axis=-1) * 1.68
        d_edge = np.maximum(edge0 - w_edge, 0.0) * 0.85
        vis_diff = np.sqrt(d_l ** 2 + d_ab ** 2) + d_edge

        dist_t_to_table = np.sqrt(
            (np.abs(w_lab[..., 0] - local_table_lab[..., 0]) * 0.55) ** 2
            + (np.linalg.norm(w_lab[..., 1:3] - local_table_lab[..., 1:3], axis=-1) * 1.65) ** 2
        ) + 0.50 * np.maximum(w_edge - 7.5, 0.0)

        #Strictly penalize `P_end` (where bare table at Frame 0 became covered by a placed object at Frame t!)
        departure_gain = np.clip((dist0_to_table - dist_t_to_table + 2.0) / 14.0, 0.0, 1.40)
        frame_score = vis_diff * departure_gain

        # When MoGe-2 3D height maps are available, add direct 3D volume disappearance (`z_0 > 1cm -> z_t ~ 0`)!
        if z0_map is not None and w_z is not None:
            dz_drop = np.maximum(z0_map - w_z, 0.0)
            # 2.5 cm of disappeared 3D object height corresponds to ~25 units of visual disappearance
            z_disappear_score = np.clip((dz_drop - 0.007) / 0.022, 0.0, 1.35) * 26.0
            # Penalize spots where 3D height INCREASED (`P_end` drop-off location!)
            z_arrival_mask = (w_z - z0_map) > 0.010
            frame_score = np.where(z_arrival_mask, 0.0, np.maximum(frame_score, z_disappear_score))

        post_visit_scores.append(np.where(unocc_post, frame_score, np.nan).astype(np.float32))

    change_signal = np.zeros((H, W), dtype=np.float32)
    post_obs_count = np.zeros((H, W), dtype=np.int32)
    if post_visit_scores:
        stack_p = np.stack(post_visit_scores, axis=0)
        finite_m = np.isfinite(stack_p)
        post_obs_count = np.sum(finite_m, axis=0)
        valid_any = post_obs_count >= 2
        if np.any(valid_any):
            change_signal[valid_any] = np.nanpercentile(stack_p[:, valid_any], 65, axis=0)

    change_prob = np.clip((change_signal - 8.5) / 17.0, 0.0, 1.0)

    visited_ok = (hand_visit_frames >= 1) & (post_obs_count >= 2)
    early_factor = np.where(
        visited_ok,
        1.10 - 0.45 * np.clip(first_hand_visit.astype(np.float32) / max(float(T), 1.0), 0.0, 1.0),
        0.0,
    )

    # Multiply DIRECTLY by `obj_prob_0` (no +0.20 floor!) so flat z=0 shadows & empty bare-table `P_end` score 0.0!
    score_map = (change_prob * obj_prob_0 * early_factor * workspace * (~hand_pad_0)).astype(np.float32)
    score_map = cv2.GaussianBlur(score_map, (11, 11), 0)

    peak_val = float(score_map.max())
    if peak_val < 0.06:
        cand = (fallback_contact_mask > 0) if fallback_contact_mask is not None else (score_map > 0.02)
        ys, xs = np.where(cand)
        cx = float(np.median(xs)) if xs.size > 0 else W * 0.5
        cy = float(np.median(ys)) if ys.size > 0 else H * 0.5
        return Frame0ObjectPrompt(
            pos_points_xy=np.array([[cx, cy]], dtype=np.float32),
            neg_points_xy=np.zeros((0, 2), dtype=np.float32),
            box_xyxy=None,
            candidate_mask_0=cand.astype(bool),
            score_map_0=score_map,
        )

    binary = (score_map >= max(0.09, 0.42 * peak_val)).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    best_cc = 0
    best_energy = -1.0
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 40:
            continue
        comp = labels == cid
        energy = float(np.sum(score_map[comp]))
        if energy > best_energy:
            best_energy = energy
            best_cc = cid

    cand_mask = (labels == best_cc) if best_cc > 0 else (score_map >= 0.5 * peak_val)

    dist_tf = cv2.distanceTransform(cand_mask.astype(np.uint8), cv2.DIST_L2, 5)
    interior_score = dist_tf * (score_map + 0.08)
    py1, px1 = np.unravel_index(int(np.argmax(interior_score)), (H, W))
    pos_pts = [[float(px1), float(py1)]]

    if int(np.count_nonzero(cand_mask)) > 2600:
        suppress = interior_score.copy()
        cv2.circle(suppress, (int(px1), int(py1)), radius=36, color=0.0, thickness=-1)
        if float(suppress.max()) > 0.50 * float(interior_score.max()):
            py2, px2 = np.unravel_index(int(np.argmax(suppress)), (H, W))
            pos_pts.append([float(px2), float(py2)])

    # Negative points on adjacent NON-MOVING 3D objects (`obj_prob_0 > 0.45` & `change_prob < 0.12`)
    ring_outer = cv2.dilate(cand_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (145, 145))) > 0
    ring_inner = cv2.dilate(cand_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) > 0
    static_neighbor_mask = (
        ring_outer & (~ring_inner) & (obj_prob_0 > 0.45) & (change_prob < 0.12) & (~hand_pad_0) & workspace
    )

    neg_pts: List[List[float]] = []
    if np.count_nonzero(static_neighbor_mask) >= 25:
        n_neg_cc, neg_labels, neg_stats, _ = cv2.connectedComponentsWithStats(
            static_neighbor_mask.astype(np.uint8), connectivity=8
        )
        neg_cands = sorted(
            [(int(neg_stats[c, cv2.CC_STAT_AREA]), c) for c in range(1, n_neg_cc) if int(neg_stats[c, cv2.CC_STAT_AREA]) >= 25],
            reverse=True,
        )[:4]
        for _, c_id in neg_cands:
            n_dt = cv2.distanceTransform((neg_labels == c_id).astype(np.uint8), cv2.DIST_L2, 5)
            ny, nx = np.unravel_index(int(np.argmax(n_dt)), (H, W))
            neg_pts.append([float(nx), float(ny)])

    # Also add negative click on any hand within 90px of `cand_mask` at Frame 0 so SAM 2 never leaks onto fingers!
    near_hand_0 = ring_outer & (~ring_inner) & ego_arms[0]
    if np.count_nonzero(near_hand_0) >= 40:
        h_dt = cv2.distanceTransform(near_hand_0.astype(np.uint8), cv2.DIST_L2, 5)
        hy, hx = np.unravel_index(int(np.argmax(h_dt)), (H, W))
        neg_pts.append([float(hx), float(hy)])

    ys, xs = np.where(cand_mask)
    pad = 8.0
    box = np.array(
        [max(0.0, xs.min() - pad), max(0.0, ys.min() - pad), min(W - 1.0, xs.max() + pad), min(H - 1.0, ys.max() + pad)],
        dtype=np.float32,
    )

    return Frame0ObjectPrompt(
        pos_points_xy=np.asarray(pos_pts, dtype=np.float32),
        neg_points_xy=np.asarray(neg_pts, dtype=np.float32) if neg_pts else np.zeros((0, 2), dtype=np.float32),
        box_xyxy=box,
        candidate_mask_0=cand_mask,
        score_map_0=score_map,
    )
