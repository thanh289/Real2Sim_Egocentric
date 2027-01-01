# Real2Sim_Egocentric (Human Video $\rightarrow$ MuJoCo)

Real2Sim for egocentric RGB manipulation videos. NB2c reconstructs multi-object point clouds in an estimated metric camera frame. The existing NB3–NB4 simulation path still uses the single-object tabletop output from NB2.

## P6.3.1 and P6.3.2 · Scene geometry and object clouds

Run [NB2c](notebooks/nb2c_scene_clouds.ipynb) after NB2b on a private Kaggle notebook with Internet and one or two T4s. No API key is needed. Use the same NB0 `target_clips/`, NB2 `stage2/audit/*.npz` or `stage2_diagnostics.zip`, and NB2b `object_inventory.zip` or its extracted directory. Keep the original audit intact. The inventory binds masks to the audit via SHA-256. Diagnostics JPEGs or a report alone cannot replace those inputs.

For a completed batch, run NB2c directly. The full NB2 stage2 directory enables reuse of matching depth maps and intrinsics. NB2c ignores the legacy table coordinates, runs MoGe-2 once per missing depth frame and optionally caches new depth. For future batches that only need NB2c, set `MASKS_ONLY=True` in NB2 with a fresh output folder to skip all legacy geometry. Keep the default False when NB3 will be run.

The anchor is a TARGET frame selected for object visibility and background features. Each object's best frame may differ. Forward and reverse background feature tracking, PnP RANSAC and static landmark depth checks estimate camera motion relative to the anchor. Failed poses are NaN. A background plane is reported only as a bounded candidate when nearby objects provide repeated geometric support. It never establishes gravity or shifts the coordinate origin.

Rigid tracks attempt forward/backward optical flow, Kabsch RANSAC and trimmed point-to-point ICP using SciPy cKDTree. Registration requires spatially distributed inliers, surface overlap and silhouette consistency. Nonrigid objects and failed alignments retain individual observations. No hidden surfaces, closed meshes, collision shapes or full 6DoF trajectories are inferred here.

### Output contract

`scene_report.json` indexes the run. `scene_diagnostics.zip` includes this report and quick views. Each successful clip has a `scene3d/<stem>.npz` readable with `load_stage_npz`. Optional PLY bundles contain the anchor snapshot and object-local surfaces. All XYZ values use metres estimated from monocular depth. The world axes at the anchor follow OpenCV, with X right, Y down and Z forward.

| Field | Meaning |
|---|---|
| `scene_xyz`, `scene_rgb`, `scene_labels` | Simultaneous anchor snapshot. Label -1 is background. Other labels index `instance_ids`. Ambiguous overlap pixels are excluded. |
| `orig_frame_indices`, `target_mask`, `intrinsics_px`, `T_world_from_cam`, `camera_valid` | Original video timeline, shared intrinsics, camera-to-world transforms and pose validity. `depth_scale` is the correction applied to input depth. |
| `samples_cam`, `samples_rgb`, `sample_counts` | Per-object, per-frame observations. Take the first `sample_counts[i,t]` rows. Up to 512 samples per observation, including unlocalized views. |
| `xyz_local`, `rgb`, `offsets` | Slice `offsets[i]:offsets[i+1]` for object i. The origin is its reference surface median. Axes follow world or the isolated camera. |
| `T_world_from_local`, `T_ref_world_from_world` | Object reference placement and sparse transforms aligning accepted frames into the object's reference instant. Different reference instants must not be treated as simultaneous. |
| `observed_centers_world`, `view_scores` | Visible-surface medians for localized views and relative reference selection scores. Centers are not centers of mass. |

WORLD indicates a localized object, CAMERA_ONLY an isolated observation and NO_DEPTH insufficient samples. A clip may be PARTIAL even when it has usable objects. NO_KEEP preserves the upstream empty selection. Quality labels and geometric thresholds are provisional. Inspect the anchor, trusted frame fraction, observed spans, registration errors and depth scale range. Use the current report to select outputs, especially after changing the clip limit.

## P6.1 · Optional scene analysis before GPU inference

1. Run [NB0](notebooks/nb0_prepare_target_clips.ipynb) to prepare a private dataset containing both `targets.csv` and `target_clips/`. Defaults select ten clips with 0.5 seconds of context on each side. Selection is independent of model prompts.
2. Run [NB0b](notebooks/nb0b_semantics.ipynb) on CPU with Internet and Kaggle Secret `ANTHROPIC_API_KEY`. The notebook pulls this repository. Use only data cleared for processing by Anthropic. Each request sends sampled JPEGs and, by default, a caption. Set `LIMIT = 1` for a cost check. Keep outputs private.
3. Inspect `semantic_diagnostics.zip`. The current run's index is `semantic_report.json`. Use only entries marked OK or REVIEW with matching fingerprints. OK indicates structural checks passed. Verify predictions visually. REVIEW includes uncertain or missing evidence. Reruns reuse valid results within the same output directory.

Each scene JSON contains stable object IDs within a clip, roles, physical types, support evidence and phase relations. Phase bounds are inclusive sampled frame indices in NB0 video space. NB0 CSV target stops are exclusive. Anchors use JPEG pixels with exclusive bottom-right bounds. Match via `frames[].frame`, scale using the image dimensions and map to the downstream sampled frame before segmentation. Anchors are sparse hypotheses.

Offline checks with `src` on PYTHONPATH use `python tests/test_semantics.py`. They need no API key.

## P6.2.4.1 · Transfer roles and selective SAM2 repair

Use [NB2b](notebooks/nb2b_verify_masks.ipynb) with the original NB2 `audit/*.npz` or diagnostics ZIP. Use a fresh Kaggle session after updating source.

- The default `MODE="fuse_only"` replays an existing `verification_report.json`, its directory, or either verification ZIP without an API call. Older reports lack the three observations required for direction. Qualifying participants are exported as `endpoint`.
- `MODE="verify_and_fuse"` runs a new verification first. New NB0b and NB2b responses can distinguish transfer sources and destinations from incidental nearby containers. New verification can classify existing mask proposals. Objects that were never tracked need a new upstream run. DRY_RUN only renders previews in this mode.
- The default `ENABLE_REPAIR=True` requires a GPU, Internet for SAM2, and matching NB0 `target_clips` in **either** mode. Set it to False for CPU-only classification. CPU replay needs no RGB. The original NB2 data is never overwritten.

Stable, visually verified transfer endpoints can be retained without hand contact. An endpoint that is also held can receive an optional retry while retaining its original mask if repair fails. Relative motion labels describe image-space motion and can be affected by egocentric camera movement. They do not prove a physical grasp.

Use `objects[].transfer_role` in the final inventory. Direction requires two distinct high-confidence matched masks, compatible role hypotheses and ordered pickup, carrying and release frames in the sampled evidence. The VLM must follow the material being moved. An empty tool's path alone cannot establish direction. The checks validate the reported chronology, not the underlying action. Raw VLM claims remain in the audit for comparison. The 3D branch does not use transfer direction.

For incomplete masks, gaps to the expected hand or weak fragmented tools, NB2b tries up to MAX_ATTEMPTS (1 or 2) seeds per object. It expands the prompt toward the relevant hand and propagates SAM2 in both directions. A retry must improve sustained proximity or temporal consistency while preserving the original region. Checks reject disconnected growth, leakage, overlap and unstable tracks. Thresholds are provisional. An unrepairable mask remains excluded unless independently retained as an endpoint. The system cannot recover objects with no initial mask.

Inspect `repair_diagnostics.zip` for the report and before/after JPEGs. ACCEPT labels a candidate passing the gates. Check `tracks[].repair.selected_seed` and the final KEEP decision for the exported mask. Inspect `repairs.ERROR` separately from batch clip status.

For contact gaps, new mask pixels are limited to the region between the object and expected hand. SAM2 must supply every pixel. The selection ranks passing candidates by contact gain, RGB edge support, temporal gain and retention. Thin tool extensions crossing another mask may count as plausible occlusion if they follow image edges and have consistent motion. This heuristic cannot recover true depth order. The attempts table reports `trimmed_pixels`, `edge_support`, `possible_occlusion_pixels` and the remaining `unexplained_overlap`.

## Multi-object inventory after NB2

The batch follows the verification report, including its clip limit. Each row must match the original NB2 audit SHA-256, video, semantic result and mask IDs. Missing or stale audits and failed verification calls yield ERROR. NO_KEEP is a valid empty inventory. Inspect `inventory_report.json` for per-track evidence, the source ID and the decision. Review the following provisional rules before scaling up.

- KEEP requires a named object, interaction or transfer evidence and temporal or motion evidence. A supported known object may survive a medium-confidence match. Assigning a new identity to an anonymous track requires a high-confidence match. Clean SKIPPED clips can retain NB2 tracks as `nb2_clean_unverified`.
- CONTEXT separates supports and incidental objects. REVIEW retains unresolved contradictions in the report. REJECT and DUPLICATE exclude false positives and redundant masks. REPAIR marks outstanding problems. Accepted replacements are exported with reason `repaired`.
- Roles are semantic hypotheses. Left/right counts describe 2D proximity during expected frames. They cannot establish a grasp. Indirect tracks depend on a retained direct partner. Multiple kept objects can coexist, including stationary ones.

`object_inventory.zip` includes the report and `inventory/<stem>.npz` per successful or empty clip. After extraction, use `load_stage_npz` and `multi_object.unpack(arrays, meta, object_id, meta["width"])`. The first dimension follows `meta["instance_ids"]` in semantic ID order of the selected tracks. Use `objects[].mask_index` inside this archive and `tracks[].source_index` for the original audit. Frame indices, TARGET flags and hand proximity remain aligned with NB2. NB3 and the rigid 3D pipeline still use the original NB2 geometry and primary. The inventory is a separate multi-object 2D output.

## P6.2.2 · Optional mask verification

Run [NB2b](notebooks/nb2b_verify_masks.ipynb) on CPU with the matching NB0 `target_clips` and NB2 `stage2/audit/*.npz` or diagnostics ZIP. Set `DRY_RUN=True` for local previews. Live runs use Kaggle Secret `ANTHROPIC_API_KEY` and send paired RGB and numbered overlays to Anthropic once per selected clip. The default skips clips without anonymous regions, missing boxes or review candidates.

In `verification_report.json`, `verified` maps inventory IDs to zero-based NB2 mask indices and original IDs. Only high-confidence, unique matches on SUPPORTED tracks qualify. Inspect `results` for partial masks, rejections and uncertainty. Skipped clips have no verification decision. This sidecar leaves NB2 data and downstream reconstruction unchanged.

## P6.2.1 · Multi-object masks and hand identity

Rerun NB1 and NB2 in fresh output directories. Existing NB0 and NB0b results can be reused. NB1 retains the sampled masks and up to three seed pairs. Seed ranking considers fragmentation, neighboring detections and target boundaries. It does not assume a hand's location in the image. Old NB1 files support only a single attempt.

NB2 records seed choices, overlap and visibility in `hand_tracking`. Repeated overlap, missing evidence or apparent label swaps trigger another seed pair when available. A remaining conflict suppresses the weaker mask on the affected frames, or both masks when the identity is ambiguous. Inspect `suppressed_frames` alongside `final_visible`. A low final overlap alone does not demonstrate recovery.

Single-seed review tracks can qualify with consistent motion, stable masks and sustained hand proximity. When a semantic object has no box, optional EgoHOS and background-relative motion proposals use separate IDs. Their identity remains unverified. `semantic_primary` names the highest-priority supported interaction object. `primary` is the compatible proxy for the legacy 3D pipeline. Either can be absent. Each audit includes a labeled MP4 when encoding succeeds.

Run [NB1](notebooks/nb1_stage1_egohos.ipynb) on the exact NB0 videos. Attach NB0, NB1 and the matching NB0b output (6.1.2 or newer) to [NB2](notebooks/nb2_stage2_sam2_moge.ipynb). Use two T4s. NB2 reads a folder containing `semantic_report.json` or a diagnostics ZIP directly. No API credentials are used. Set BASELINE=True and use a new OUT_DIR for the original pipeline. Use a fresh output folder after changing inputs or code.

NB2 re-evaluates object roles and maps anchors to sampled target frames. It runs independent forward and backward SAM2 tracks from up to two seeds per object. Ranking considers mask overlap with its seed box, hand contamination, target coverage, proximity to the expected hands and relative image motion. Still holds are valid. Review tracks require agreement across two seeds. All thresholds are provisional. Inspect `stage2_diagnostics.zip` before relying on the results.

- In `stage2/audit/<stem>.npz`, unpack `instance_masks_packed` with `np.unpackbits(packed, axis=-1, count=meta["width"])` for [object, time, height, width]. ID order follows `meta["instance_ids"]`. This includes uncertain and duplicate hypotheses. Filter with `meta["supported"]`. The two columns of `instance_hand_near` are left and right image proximity. `orig_frame_indices` maps back to NB0. `target_mask` excludes padding from scoring.
- SUPPORTED is a 2D heuristic. It does not establish object identity, depth, grasp stability or a successful manipulation. A thin contour with a question mark marks a track needing inspection. NO_BOX has no usable target seed. CONTEXT skips propagation.
- MASKS_ONLY and NO_SUPPORTED_TRACK retain audit files. Only a supported direct track classified as rigid, mixed or unknown can be the legacy primary. Top-level `stage2/<stem>.npz` keeps the extra instances alongside the primary's original keys. The existing geometry path still assumes a tabletop and NB4 reconstructs one object. Audit outputs are written before MoGe so geometry failures can be examined independently.

Run `python tests/test_multi_object.py` with `src` on PYTHONPATH. Integration tests use a real MP4 and simulated SAM2 and MoGe outputs.

## Pipeline Architecture (V1 — Optimized for `VS Code -> GitHub -> Kaggle 2x Tesla T4`)

| Stage | Kaggle Notebook | Core Models / Algorithms | Function (1-line summary) | Peak VRAM |
| :---: | :--- | :--- | :--- | :---: |
| **1** | `nb1_stage1_egohos.ipynb` | `EgoHOS` + Connected-Component Contact Filter | Locate active contact frame & isolate only the single touched object component. | ~4 GB |
| **2** | `nb2_stage2_sam2_moge.ipynb` | `SAM 2.1` (Fwd + `reverse=True`) + `MoGe-2` + `RANSAC` | Track 2D masks back to unoccluded Frame 0; recover metric 3D pointmaps & lock tabletop at `z = 0`. | ~4 GB |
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
│       ├── stage2_sam2_moge.py           # Stage 2 CLI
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
2. Upload `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` once as a **Private Kaggle Dataset** named `mano-models`.
3. Import the 4 thin notebooks in `notebooks/` into Kaggle (enable **Internet** and **GPU T4 x2**):
   - Run **Notebook 1** $\rightarrow$ Save Version.
   - Attach Notebook 1's output to **Notebook 2** $\rightarrow$ Run & Save Version.
   - Attach Notebook 2's output + `mano-models` to **Notebook 3** $\rightarrow$ Run & Save Version *(after the first run, optionally save `/kaggle/working/hawor_built_wheels` as dataset `hawor-wheels` for 5-second future installs)*.
   - Attach Notebook 2 & 3 outputs to **Notebook 4** $\rightarrow$ produces filtered `mujoco_scenes/<video>/{scene.xml, trajectory.npz, preview.mp4}` and `batch_filter_report.json`.
