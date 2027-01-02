# Real2Sim_Egocentric (Human Video $\rightarrow$ MuJoCo)

Real2Sim for egocentric RGB manipulation videos. The current workflow runs NB0 → NB0b / NB1 → NB2 → NB2b → NB2c → NB2d → NB2e (experimental). NB3–NB4 still require the legacy single-object tabletop geometry.

## P6.5.2.1–3 · Multi-view recovery and held-out visual selection

Run [NB2e](notebooks/nb2e_shape_completion.ipynb) with Internet on a Kaggle T4. Attach NB0 target_clips, NB2 audit, NB2b object_inventory, NB2c scene3d and NB2d asset_report.json from the same batch. Keep the optional NB2c depth_cache and NB2d assets/*.zip beside their respective reports for dense recovery and a direct mesh comparison. The [P6.5 notes](P6_5_shape_completion.md) describe input checks, limitations and the evaluation plan.

NB2e uses registered rigid views to recover measured points behind occluders. TripoSR and TripoSG use a common masked crop, each in a separate process. Set `MODELS=[]` for CPU-only recovery. The default `VALIDATE=True` needs matching depth cache files. It reserves 2–4 target frames before reconstructing a separate NB2d control and all alternatives. Selection checks silhouette and rendered depth on at least two registered test frames, then checks the transfer to the original local frame. Insufficient evidence keeps NB2d. The result changes visual geometry only.

`completion_diagnostics.zip` contains previews and the report. In `proposals.zip`, use each object's `visual_file` for the selected mesh in original NB2c local metres. Keep the original NB2d output for skipped objects and for collision preflight. Unselected proposals and the control use the split reconstruction's coordinates when validation is enabled. The split tests reconstruction conditional on the existing upstream tracks. It does not independently test segmentation or reveal permanently hidden geometry.

## P6.4.4.1 · Visual quality and collision preflight

The opening penalty increases smoothly above the visual review thresholds. If every safe repair regresses, the selector compares near alternatives using connected coverage, footprint and geometry score. The review and collision thresholds are unchanged.

Run [NB2d](notebooks/nb2d_scene_assets.ipynb) on Kaggle CPU with Internet. Attach the NB2c 6.3.6 output containing both `scene_report.json` and `scene3d/*.npz`. Set `SCENE_IN` to their common parent if auto-discovery finds multiple runs. Earlier NPZs lack the reference silhouette. Reuse NB2b and rerun NB2c with the previous depth cache when upgrading. There is no new checkpoint or API call.

NB2d checks the scene key and instance order, projects the local cloud into its own reference camera and triangulates the visible surface. It filters edges using metric and image distance, the observed mask and component membership. Routing depends on measured geometry, physical type and confidence.

P6.4.4 runs on the same NB2c 6.3.6 files. Each comparison uses the 6.4.2 triangulation as a control. The alternatives filter risky edges, adapt edge lengths to local sampling and depth gradients, and optionally smooth rigid depth along camera rays. Repairs trim pinched corners and restore small enclosed groups of supported triangles. A missing silhouette region or a depth discontinuity can still separate components. Only existing rigid mesh candidates can become shells. NB2b interaction roles and NB2c grades are unchanged.

The continuity alternative combines supported faces on the same triangulation. Selection checks for a drop of more than eight percentage points in main area fraction, main point coverage or main projected coverage. When every safe alternative regresses, the result requires review. For each measurable main patch, `openings` compares inner boundary loops to enclosed voids in the reference mask by position. Areas in mm² are estimates projected at each loop's median depth. A matched opening can be an occlusion.

- `visual_quality` describes the observed geometry. A large unmatched opening (over 0.5% of mask area), cumulative missing area over 1.5%, weak coverage, fragmentation or identity uncertainty can trigger `review`.
- `collision_quality` screens future collision candidates separately. Proxies, unverified openings and unreliable shells are blocked. A `candidate` still needs collision geometry and physical validation. All objects have `simulation_ready=false`. Missing assets are `unavailable` in both reports.

Inspect `attempts` for each object's measured results and `selected` for the exported method. `main_fit` evaluates the dominant patch and `surface_fit` evaluates all visible patches. The score uses observed point coverage, projected area relative to the reference mask, bidirectional deviation, unsupported area, fragmentation and boundary length in edges relative to face count. The distance is a bounded sample-based comparison to the input cloud. The preview compares original and selected surfaces at the same scale. `baseline_shells` counts the shells the previous algorithm could produce on the current input, and `recovered_shells` counts new successes.

| Output | Interpretation |
|---|---|
| `rigid_shell` | A connected measured patch with an estimated thin back along camera rays and side walls at its boundaries. Requires a consistently oriented, closed positive-volume result with sufficient coverage. Ranking penalizes abrupt normal changes and excess openings. Inspect `check_extra_openings` for openings without mask support. |
| `surface_proxy` | Open observed triangles, possibly in separate pieces. Includes deformable objects at one instant and rigid objects that fail shell checks. |
| `primitive_proxy` | Separate boxes, cylinders or varying elliptical cross-sections for rigid parts with weak surface support. Evaluated using deterministic surface samples. |
| `skipped` / `error` | No supported placement or geometry, or a processing error. Inspect `reasons` and `quality_flags`. |

Keep `asset_report.json` and the indexed `assets/<stem>.zip` bundles. Each bundle contains a manifest and vertex-colored `local_<index>.ply` files in metres. Each local frame uses the original NB2c origin and axes, with `T_world_from_local` valid at that object's `ref_frame`. The objects can come from different instants. A shell stores front vertices first and the synthetic back second. `cloud_coverage` measures the fraction of observed points near the largest triangulated patch. `EXPORTED` counts proxy outputs as successful files even for partial scenes. Use `asset_diagnostics.zip` for report and previews. These visual assets do not infer hidden shape, separate container contents, simulate cloth or define physics collision geometry.

## P6.3.6 · Scene geometry and object clouds

Run [NB2c](notebooks/nb2c_scene_clouds.ipynb) after NB2b on a private Kaggle notebook with Internet and one or two T4s. No API key is needed. Use the same NB0 `target_clips/`, NB2 `stage2/audit/*.npz` or `stage2_diagnostics.zip`, and NB2b `object_inventory.zip` or its extracted directory. Keep the original audit intact. The inventory binds masks to the audit via SHA-256. Diagnostics JPEGs or a report alone cannot replace those inputs.

For a completed batch, run NB2c directly. A full stage2 directory from an older batch enables reuse of matching depth maps and intrinsics. NB2c ignores the legacy table coordinates, runs MoGe-2 once per missing depth frame and optionally caches new depth. For new batches, [NB2](notebooks/nb2_stage2_sam2.ipynb) installs SAM 2 and produces 2D tracks. NB2c handles all depth inference.

The anchor is a TARGET frame selected for object visibility and background features. Each object's best frame may differ. Forward and reverse background feature tracking, PnP RANSAC and static landmark depth checks estimate camera motion relative to the anchor. Failed poses are NaN. Local RANSAC fits the background surrounding each object. It requires near-contact and protrusion in at least three geometrically consistent views. Adjacent coplanar candidates can share a patch. It never establishes gravity or shifts the coordinate origin.

To rerun a batch on Kaggle, set `DEPTH_CACHE_IN` to the previous NB2c `depth_cache/` directory if available. Matching video SHA-256, model configuration, dimensions, fps and frame indices enable read-only reuse. The new geometry version invalidates older scene results. `REFRESH` recomputes geometry while retaining valid depth.

Rigid tracks choose views by quality, sightline, motion and temporal diversity. They attempt forward/backward optical flow (including bounded intermediate retries), Kabsch RANSAC and trimmed point-to-point ICP using SciPy cKDTree. Registration requires spatially distributed inliers, surface overlap and silhouette consistency. The local cloud filters isolated points by neighborhood density and inconsistent samples by distance and projected depth. NB2c compares silhouette coverage, fragmentation and depth scatter to the reference. When two or more additional views qualify it also tests held-out surface distances. A redundant or regressive result falls back to the reference. Nonrigid objects and failed alignments retain individual observations. No hidden surfaces, closed meshes, collision shapes or full 6DoF trajectories are inferred here.

NB2c checks for abrupt appearance changes accompanied by a spatial or size jump. It favors the segment containing the verified NB2b evidence frame. When that anchor is unavailable, it prefers sustained observations and marks the identity uncertain. This heuristic can miss similar-looking objects or react to an abrupt turn. Inspect `identity.excluded_frames` in original frame numbers. The NB2b inventory and interaction support decisions are unchanged.

Reference selection considers occlusion, mask fragmentation, clipping, visible projected length after depth correction and stability in adjacent frames. For split rigid surfaces, NB2c can try up to four similarly scored references. A substantial second component blocks mesh promotion even when one component dominates. For a rigid object, NB2c compares a fused proposal to the reference using up to four held-out observations. Symmetric truncated nearest-neighbor distances measure agreement between observations. Consistent gains can relax the depth tolerance within a bounded range. Silhouette and fragmentation checks still apply. On failure, NB2c removes the riskiest observation and tests up to four frame subsets in total. Inspect `fusion.attempts` and the side-by-side images at equal scale. No new model or API calls are required for these checks.

`geometry_grade` recommends a route for each object. `mesh_candidate` allows a rigid mesh attempt, `proxy_only` keeps a partial or nonrigid surface, and `insufficient` indicates unreliable geometry or placement. This stage only produces point clouds. A support-only inventory with usable depth receives PARTIAL.

### Output contract

`scene_report.json` indexes the run. `scene_diagnostics.zip` includes this report and quick views. Each successful clip has a `scene3d/<stem>.npz` readable with `load_stage_npz`. Optional PLY bundles contain the anchor snapshot and object-local surfaces. All XYZ values use metres estimated from monocular depth. The world axes at the anchor follow OpenCV, with X right, Y down and Z forward.

| Field | Meaning |
|---|---|
| `scene_xyz`, `scene_rgb`, `scene_labels` | Simultaneous anchor snapshot. Label -1 is background. Other labels index `instance_ids`. Ambiguous overlap pixels are excluded. |
| `orig_frame_indices`, `target_mask`, `intrinsics_px`, `T_world_from_cam`, `camera_valid` | Original video timeline, shared intrinsics, camera-to-world transforms and pose validity. `depth_scale` is the correction applied to input depth. |
| `camera_suspect`, `fusion_valid`, `background_residual`, `camera_jitter_m`, `camera_jitter_deg` | Neighboring background depth disagreement and camera midpoint deviations. Spikes alone do not invalidate a pose. Use fusion_valid on TARGET frames for alignment and support. |
| `samples_cam`, `samples_rgb`, `sample_counts` | Per-object, per-frame observations. Take the first `sample_counts[i,t]` rows. Up to 512 samples per observation, including unlocalized views. |
| `xyz_local`, `rgb`, `offsets` | Slice `offsets[i]:offsets[i+1]` for object i. The origin is its reference surface median. Axes follow world or the isolated camera. |
| `ref_masks_packed` | Cleaned depth-valid silhouette per object at its own reference instant. Unpack using `np.unpackbits(..., axis=-1, count=meta["width"])`. |
| `T_world_from_local`, `T_ref_world_from_world` | Object reference placement and sparse transforms aligning accepted frames into the object's reference instant. Different reference instants must not be treated as simultaneous. |
| `observed_centers_world`, `view_scores` | Visible-surface medians for localized views and relative reference selection scores. Centers are not centers of mass. |

The JSON report distinguishes `aligned_views` from `fused_views`. Both include the reference. `fusion.used_frames` uses original frame indices. `surface` and `quality_flags` describe individual objects, including fragmentation, coverage and changes of visible size. The anchor snapshot and per-frame samples are observations. Only the local object cloud uses the final fusion decision. `support_planes` contains bounded candidates with near_ids. Their heuristic confidence is the mean local inlier fraction times the fraction of checked frames in agreement. The first candidate remains available as `support_plane` for compatibility. See `support_checks` for negative evidence.

WORLD indicates a localized object, CAMERA_ONLY an isolated observation and NO_DEPTH insufficient samples. A clip may be PARTIAL even when it has usable objects. NO_KEEP preserves the upstream empty selection. Quality labels and geometric thresholds are provisional. Inspect the anchor, trusted frame fraction, observed spans, registration errors and depth scale range. Use the current report to select outputs, especially after changing the clip limit.

## P6.1 · Scene analysis for multi-object tracking

1. Run [NB0](notebooks/nb0_prepare_target_clips.ipynb) to prepare a private dataset containing both `targets.csv` and `target_clips/`. Defaults select ten clips with 0.5 seconds of context on each side. Selection is independent of model prompts.
2. Run [NB0b](notebooks/nb0b_semantics.ipynb) on CPU with Internet and Kaggle Secret `ANTHROPIC_API_KEY`. The notebook pulls this repository. Use only data cleared for processing by Anthropic. Each request sends sampled JPEGs and, by default, a caption. Set `LIMIT = 1` for a cost check. Keep outputs private.
3. Inspect `semantic_diagnostics.zip`. The current run's index is `semantic_report.json`. Use only entries marked OK or REVIEW with matching fingerprints. OK indicates structural checks passed. Verify predictions visually. REVIEW includes uncertain or missing evidence. Reruns reuse valid results within the same output directory.

Each scene JSON contains stable object IDs within a clip, roles, physical types, support evidence and phase relations. Phase bounds are inclusive sampled frame indices in NB0 video space. NB0 CSV target stops are exclusive. Anchors use JPEG pixels with exclusive bottom-right bounds. Match via `frames[].frame`, scale using the image dimensions and map to the downstream sampled frame before segmentation. Anchors are sparse hypotheses.

Offline checks with `src` on PYTHONPATH use `python tests/test_semantics.py`. They need no API key.

## P6.2.5 · Interaction supports, transfer roles and selective SAM2 repair

Use [NB2b](notebooks/nb2b_verify_masks.ipynb) with the original NB2 `audit/*.npz` or diagnostics ZIP. Use a fresh Kaggle session after updating source.

- The default `MODE="fuse_only"` replays an existing `verification_report.json`, its directory, or either verification ZIP without an API call. Older reports lack the three observations required for direction. Qualifying participants are exported as `endpoint`.
- `MODE="verify_and_fuse"` runs a new verification first. New NB0b and NB2b responses can distinguish transfer sources and destinations from incidental nearby containers. New verification can classify existing mask proposals. Objects that were never tracked need a new upstream run. DRY_RUN only renders previews in this mode.
- The default `ENABLE_REPAIR=True` requires a GPU, Internet for SAM2, and matching NB0 `target_clips` in **either** mode. Set it to False for CPU-only classification. CPU replay needs no RGB. The original NB2 data is never overwritten.

Replay the existing verification with `fuse_only` to rebuild the inventory. Replace the earlier NB2c input with the new `object_inventory.zip`. The same audit files and matching depth cache can be reused.

The inventory records `reconstruction_role` as `active`, `interaction_support` or `transfer_endpoint`. A verified support must have a reliable track and evidence from matched hand/time windows, repeated proximity to a declared endpoint, or contact with a retained actor during a declared phase. Reassigned supports need high confidence and overlap with a semantic box. An interaction support cannot establish another indirect interaction. A support-only inventory retains the support and reports `support_only` plus any missing boxes. This role is separate from an estimated plane in NB2c.

Stable, visually verified transfer endpoints can be retained without hand contact. An endpoint that is also held can receive an optional retry while retaining its original mask if repair fails. Relative motion labels describe image-space motion and can be affected by egocentric camera movement. They do not prove a physical grasp.

Use `objects[].transfer_role` in the final inventory. Direction requires two distinct high-confidence matched masks, compatible role hypotheses and ordered pickup, carrying and release frames in the sampled evidence. The VLM must follow the material being moved. An empty tool's path alone cannot establish direction. The checks validate the reported chronology, not the underlying action. Raw VLM claims remain in the audit for comparison. The 3D branch does not use transfer direction.

For incomplete masks, gaps to the expected hand or weak fragmented tools, NB2b tries up to MAX_ATTEMPTS (1 or 2) seeds per object. It expands the prompt toward the relevant hand and propagates SAM2 in both directions. A retry must improve sustained proximity or temporal consistency while preserving the original region. Checks reject disconnected growth, leakage, overlap and unstable tracks. Thresholds are provisional. An unrepairable mask remains excluded unless independently retained as an endpoint. The system cannot recover objects with no initial mask.

Inspect `repair_diagnostics.zip` for the report and before/after JPEGs. ACCEPT labels a candidate passing the gates. Check `tracks[].repair.selected_seed` and the final KEEP decision for the exported mask. Inspect `repairs.ERROR` separately from batch clip status.

For contact gaps, new mask pixels are limited to the region between the object and expected hand. SAM2 must supply every pixel. The selection ranks passing candidates by contact gain, RGB edge support, temporal gain and retention. Thin tool extensions crossing another mask may count as plausible occlusion if they follow image edges and have consistent motion. This heuristic cannot recover true depth order. The attempts table reports `trimmed_pixels`, `edge_support`, `possible_occlusion_pixels` and the remaining `unexplained_overlap`.

## Multi-object inventory after NB2

The batch follows the verification report, including its clip limit. Each row must match the original NB2 audit SHA-256, video, semantic result and mask IDs. Missing or stale audits and failed verification calls yield ERROR. NO_KEEP is a valid empty inventory. Inspect `inventory_report.json` for per-track evidence, the source ID and the decision. Review the following provisional rules before scaling up.

- KEEP requires a named object, interaction or transfer evidence and temporal or motion evidence. A supported known object may survive a medium-confidence match. Assigning a new identity to an anonymous track requires a high-confidence match. Clean SKIPPED clips can retain NB2 tracks as `nb2_clean_unverified`.
- CONTEXT retains passive supports and incidental objects in the audit. REVIEW retains unresolved contradictions in the report. REJECT and DUPLICATE exclude false positives and redundant masks. REPAIR marks outstanding problems. Accepted replacements are exported with reason `repaired`.
- Roles are semantic hypotheses. Left/right counts describe 2D proximity during expected frames. They cannot establish a grasp. Indirect tracks depend on a retained direct partner. Multiple kept objects can coexist, including stationary ones.

`object_inventory.zip` includes the report and `inventory/<stem>.npz` per successful or empty clip. After extraction, use `load_stage_npz` and `multi_object.unpack(arrays, meta, object_id, meta["width"])`. The first dimension follows `meta["instance_ids"]` in semantic ID order of the selected tracks. Use `objects[].mask_index` inside this archive and `tracks[].source_index` for the original audit. Frame indices, TARGET flags and hand proximity remain aligned with NB2. Pass the inventory and matching NB2 audit to NB2c.

## P6.2.2 · Optional mask verification

Run [NB2b](notebooks/nb2b_verify_masks.ipynb) on CPU with the matching NB0 `target_clips` and NB2 `stage2/audit/*.npz` or diagnostics ZIP. Set `DRY_RUN=True` for local previews. Live runs use Kaggle Secret `ANTHROPIC_API_KEY` and send paired RGB and numbered overlays to Anthropic once per selected clip. The default skips clips without anonymous regions, missing boxes or review candidates.

In `verification_report.json`, `verified` maps inventory IDs to zero-based NB2 mask indices and original IDs. Only high-confidence, unique matches on SUPPORTED tracks qualify. Inspect `results` for partial masks, rejections and uncertainty. Skipped clips have no verification decision. This sidecar leaves NB2 data and downstream reconstruction unchanged.

## P6.2.1 · Multi-object masks and hand identity

Rerun NB1 and NB2 in fresh output directories. Existing NB0 and NB0b results can be reused. NB1 retains the sampled masks and up to three seed pairs. Seed ranking considers fragmentation, neighboring detections and target boundaries. It does not assume a hand's location in the image. Old NB1 files support only a single attempt.

NB2 records seed choices, overlap and visibility in `hand_tracking`. Repeated overlap, missing evidence or apparent label swaps trigger another seed pair when available. A remaining conflict suppresses the weaker mask on the affected frames, or both masks when the identity is ambiguous. Inspect `suppressed_frames` alongside `final_visible`. A low final overlap alone does not demonstrate recovery.

Single-seed review tracks can qualify with consistent motion, stable masks and sustained hand proximity. When a semantic object has no box, optional EgoHOS and background-relative motion proposals use separate IDs. Their identity remains unverified. `semantic_primary` names the highest-priority supported interaction object. `primary` is the compatible proxy for the legacy 3D pipeline. Either can be absent. Each audit includes a labeled MP4 when encoding succeeds.

Run [NB1](notebooks/nb1_stage1_egohos.ipynb) on the exact NB0 videos. Attach NB0, NB1 and the matching NB0b output (6.1.2 or newer) to [NB2](notebooks/nb2_stage2_sam2.ipynb). Use two T4s. NB2 reads a folder containing `semantic_report.json` or a diagnostics ZIP directly. No API credentials are used. Use a fresh output folder after changing inputs or code.

NB2 re-evaluates object roles and maps anchors to sampled target frames. It runs independent forward and backward SAM2 tracks from up to two seeds per object. Ranking considers mask overlap with its seed box, hand contamination, target coverage, proximity to the expected hands and relative image motion. Still holds are valid. Review tracks require agreement across two seeds. All thresholds are provisional. Inspect `stage2_diagnostics.zip` before relying on the results.

- In `stage2/audit/<stem>.npz`, unpack `instance_masks_packed` with `np.unpackbits(packed, axis=-1, count=meta["width"])` for [object, time, height, width]. ID order follows `meta["instance_ids"]`. This includes uncertain and duplicate hypotheses. Filter with `meta["supported"]`. The two columns of `instance_hand_near` are left and right image proximity. `orig_frame_indices` maps back to NB0. `target_mask` excludes padding from scoring.
- SUPPORTED is a 2D heuristic. It does not establish object identity, depth, grasp stability or a successful manipulation. A thin contour with a question mark marks a track needing inspection. NO_BOX has no usable target seed. CONTEXT skips propagation.
- OK and NO_SUPPORTED_TRACK retain audit files. RESUMED indicates a previously saved audit. The legacy primary ID is retained for compatibility. NB2b and NB2c work with the full instance list.

Run `python tests/test_multi_object.py` with `src` on PYTHONPATH. The integration test compares the new and legacy 2D outputs using simulated model predictions.

## Pipeline architecture

NB3–NB4 below belong to the legacy simulation workflow. Their input is the original top-level `stage2/<stem>.npz`.

| Stage | Kaggle Notebook | Core Models / Algorithms | Function (1-line summary) | Peak VRAM |
| :---: | :--- | :--- | :--- | :---: |
| **1** | `nb1_stage1_egohos.ipynb` | `EgoHOS` + Connected-Component Contact Filter | Locate active contact frame & isolate only the single touched object component. | ~4 GB |
| **2** | `nb2_stage2_sam2.ipynb` | SAM 2.1 | Track hands and objects in 2D. | — |
| **2b** | `nb2b_verify_masks.ipynb` | VLM and optional SAM 2 repair | Verify identities and export the inventory. | — |
| **2c** | `nb2c_scene_clouds.ipynb` | MoGe-2, PnP and ICP | Estimate scene geometry and multi-object point clouds. | — |
| **2d** | `nb2d_scene_assets.ipynb` | SciPy and trimesh | Export object-local colored meshes and proxies. | CPU |
| **3** | `nb3_stage3_hawor.ipynb` | `HaWoR` (primary 4D) / `WiLoR` (fallback) | Track smooth 4D left/right MANO hands (with motion infilling) & align to `MoGe-2`'s `z = 0` table frame. | ~10–14 GB |
| **4** | `nb4_stage4_5_track_mujoco.ipynb` | `2.5D Extrude / Box / CoACD` + `SpaTrackerV2` + `Kabsch` + `PyTorch Opt` | Build watertight asset (`>= 8mm` collision thickness for thin parts), solve 6DoF trajectory, and eliminate table/object penetration. | ~6–8 GB |
| **5** | `nb4_stage4_5_track_mujoco.ipynb` | `Auto-Filter` + `MJCF Generator` + `MuJoCo EGL` | Reject noisy edge-case reconstructions, export `scene.xml` + `trajectory.npz`, and render headless `preview.mp4`. | ~1 GB |

## Repository Structure

```text
Real2Sim_Egocentric/
├── configs/
│   └── default.yaml                      # Tunable thresholds, loss weights, and filter gates
├── src/real2sim_ego/
│   ├── config.py                         # Dataclass config loader
│   ├── io_schema.py                      # Single-.npz per-video intermediate archiving (Kaggle-safe)
│   ├── utils/
│   │   ├── video.py                      # FPS downsampling, resizing, multi-GPU sharding
│   │   ├── geometry3d.py                 # RANSAC z=0 plane fitting, table stabilization, Kabsch SE(3)
│   │   └── mesh_ops.py                   # OBB/Cylinder/2.5D extrusion, >=8mm thin-part clamp, CoACD
│   └── stages/
│       ├── stage1_egohos.py              # Stage 1 CLI
│       ├── stage2_sam2.py                # NB2 mask tracking
│       ├── stage2c_clouds.py             # NB2c depth and point clouds
│       ├── stage2d_assets.py             # NB2d local meshes and proxies
│       ├── stage2_sam2_moge.py           # Legacy tabletop CLI for NB3
│       ├── stage3_hand_4d.py             # Stage 3 CLI (HaWoR & WiLoR backends)
│       ├── stage4_asset_track_opt.py     # Stage 4 CLI (Asset + 6DoF + PyTorch Contact Opt)
│       └── stage5_mujoco_export.py       # Stage 5 CLI (Auto-Filter + MJCF XML + Local 3D Viewer)
├── scripts/                              # One-command Kaggle environment setup scripts per notebook
├── notebooks/                            # Thin 2-cell Kaggle runner notebooks (2x T4 parallel sharded)
└── tests/
    └── smoke_test_pipeline.py            # Local end-to-end math, optimization, filter & MuJoCo XML test
```

## Quick Start

### 1. Local Development & Interactive MuJoCo 3D Viewer (Windows / VS Code)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[sim]"
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Run end-to-end geometry, anti-penetration optimization & MJCF export smoke test
python tests/smoke_test_pipeline.py

# Open any exported scene (from local test or downloaded from Kaggle) in interactive 3D MuJoCo viewer
python -m real2sim_ego.stages.stage5_mujoco_export --view_scene outputs/smoke_mujoco/synthetic_demo
```

### 2. Running Batch Videos on Kaggle (`2x Tesla T4`)

1. Push this repository to your GitHub account.
2. Start with NB0. Use the same target clips for NB0b and NB1. Attach both outputs and the NB0 dataset to NB2.
3. Give NB2b the original NB2 audit and NB0 clips. Keep `object_inventory.zip` for NB2c.
4. Attach those same clips and audit plus the inventory to NB2c. Keep `scene3d/` and `scene_report.json`.
5. Attach both NB2c outputs to NB2d. Keep `assets/` and `asset_report.json`.

For the legacy NB3–NB4 workflow, use existing single-object geometry or install MoGe separately alongside SAM 2 and run `python -m real2sim_ego.stages.stage2_sam2_moge --help` for the standalone CLI. Use a separate output directory. NB3 also needs a private MANO dataset.
