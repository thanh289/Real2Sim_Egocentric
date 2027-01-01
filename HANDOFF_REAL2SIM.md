# Real2Sim Egocentric — Bàn giao cho chat mới

> **Điểm tiếp tục** · Đang thử 100 video mentor giao. Lần gần nhất NB3 dừng ở clip 012. Đã sửa code xử lý batch và cập nhật notebook chính thức, chưa nhận báo cáo Kaggle sau sửa. Dùng lại NB0–NB2 của bộ 100 nếu chúng khớp. Chạy NB3 rồi NB4. Giữ nguyên baseline cho đến khi phân tích xong đợt này.

## 1. Đọc trong một phút

- Project Windows: `D:\VinUni-AI20k\VinRobotics\Real2Sim_Egocentric`. Remote [thanh289/Real2Sim_Egocentric](https://github.com/thanh289/Real2Sim_Egocentric), nhánh `main`. Máy local dùng PowerShell và `.venv/Scripts/python.exe`. Inference thực chạy trên Kaggle **2 × T4**, mỗi GPU khoảng 14,56 GiB khả dụng, chia clip giữa hai worker.
- Mục tiêu: từ RGB camera đeo đầu, khôi phục tay, vật đang thao tác, mặt đỡ, camera và quỹ đạo để xuất scene MuJoCo phục vụ robotics. Pipeline đang tập trung **một vật cứng, mặt bàn và pick-and-place**, hỗ trợ một hoặc hai tay. Chưa tái tạo đầy đủ mọi tương tác của cả scene.
- **5 clip cũ** là bộ kiểm tra hồi quy. P5.0.1 dùng `flow_moge` được 5/5 ACCEPTED. Chưa có số liệu kết quả cuối cùng của bộ 100. Không dùng 5/5 để suy rộng.
- **Vấn đề khoa học quan trọng nhất**: vật được gán pose khi replay. Trong phép thử riêng với tay đứng yên, 143/151 tư thế để vật tụt hơn 5 cm trong 0,25 giây. Ngón tay còn giật và có trường hợp optimization làm nặng hơn. Xem mục 6.
- **Quyết định của người dùng**: lấy baseline 100 clip trước, tạm hoãn reconstruction mới, chỉnh grasp và agent. Mentor muốn dùng agent ít nhất có thể, không cấm tuyệt đối. Hiện không có LLM/VLM/agent trong inference.
- Giao tiếp bằng tiếng Việt, trả lời gọn khi người dùng hỏi nhanh. Khi được yêu cầu sửa, sửa trực tiếp source trong project, giữ notebook chính thức dùng được bằng Run All và giữ **biến đường dẫn dễ chỉnh**. Tránh yêu cầu dán cell vá hay copy source vào Kaggle. Người dùng sẵn sàng chạy lại từ đầu nếu cần. Luôn nói rõ phải chạy lại từ NB nào, cái gì đã test local, cái gì cần xác nhận trên Kaggle.
- Trước khi sửa hãy đọc `git status -sb`, `git log -5 --oneline`, `git diff` và file thật. Khi viết tài liệu này, HEAD local là `d80e7a3`, local tracking ref không báo lệch `origin/main` (chưa fetch để xác nhận từ xa). Lúc kiểm tra cuối, [NB3](notebooks/nb3_stage3_hawor.ipynb) có phần nhập đường dẫn và [NB4](notebooks/nb4_stage4_5_track_mujoco.ipynb) có thêm cell đóng gói ZIP chưa commit. **Giữ các thay đổi đó**. Người dùng thường tự commit/push. Không tự đẩy lên GitHub.

## 2. Việc cần làm ở lượt tiếp theo

1. Nếu người dùng gửi log hoặc ZIP mới, ưu tiên dữ liệu mới nhất. Xác định đúng dataset, phiên bản code và stage. Không yêu cầu gửi lại dữ liệu đã có thể đọc được. Nếu chưa có kết quả, trạng thái là **chờ kiểm chứng NB3 → NB4 trên bộ 100**.
2. Kaggle tải code từ GitHub. Dùng đúng [notebook NB3 local](notebooks/nb3_stage3_hawor.ipynb) có các biến đường dẫn ở cell 2. Import notebook đã sửa hoặc cập nhật bản người dùng chạy. Chỉ `git pull` trong Kaggle không tự cập nhật các cell đã import. Kiểm tra repo clone có `src/real2sim_ego/nb3.py` và `batch.py`.
3. Đọc `stage3_report.json`, xác định clip 012 là OK, NO_VALID_HAND, ERROR hay OOM. Đếm số NPZ **hợp lệ** và đối chiếu với NB2. Nếu cần điều tra sâu, xin đúng clip đã cắt, log HaWoR và NPZ Stage 2 của clip đó. Chưa có căn cứ kết luận do clip quá ngắn.
4. Sang NB4, dùng đúng video đã cắt và output NB2, NB3 cùng bộ. Thu `stage4_report.json`, `stage5_report.json`, `batch_filter_report.json`, `quality_report.json`, `task.json`, một số `trajectory.npz`, XML, meshes và preview mẫu cho từng nhóm lỗi. Nhớ cả `_rejected/`. Đối chiếu theo tên file với `targets.csv`. Nếu chỉ có báo cáo, phân tích được gì thì làm trước.
5. Tổng hợp phễu **100 đầu vào → có NB1 → NB2 → tay hợp lệ → NB4 dựng được → xuất được → ACCEPTED**. Tách thiếu input, lỗi kỹ thuật, không có tay, chưa hỗ trợ loại hành động, sai vật và chất lượng mô phỏng. Ghi cả số tuyệt đối và mẫu số. Không đếm RESUMED là clip chạy thêm. Không chỉ lấy mẫu số là các clip tới được Stage 5.
6. Đánh giá song song toàn bộ 100 và nhóm pick-and-place xác nhận bằng video. Nếu có `our_results/results.csv` và README từ bên cấp, kiểm tra họ định nghĩa thành công thế nào trước khi so sánh. Ghi thời gian, VRAM từng GPU, dung lượng và lỗi theo độ dài clip. Chỉ sau đó chốt ưu tiên cải tiến.

## 3. Dữ liệu và cách chạy

### NB0 và bộ 100 video

Nguồn [Bmingg/real2sim-100-clips](https://huggingface.co/datasets/Bmingg/real2sim-100-clips) có kiểm soát quyền. Dùng tài khoản đã được duyệt, Kaggle Secret `HF_TOKEN` có quyền đọc. Không ghi token vào file/chat. Giữ dữ liệu riêng tư và kiểm tra quyền lưu bản cắt trên Kaggle. Chưa xác minh điều khoản phân phối lại.

Mỗi video gốc có **5 hành động liên tiếp**, hai trước, một target ở giữa, hai sau. RGB H.264 768×576, khoảng 30 fps, không audio/depth/calibration/camera path. `clips.csv` cho mốc và caption target. `segments.jsonl` có đủ năm segment và tình trạng caption. Caption phần lớn chưa được người kiểm tra, ưu tiên video khi mâu thuẫn. Có clip cùng video nguồn, nên nhóm theo nguồn nếu chia train/test. `our_results/` chứa kết quả tham khảo, tránh đưa vào thư mục video cho pipeline quét.

[NB0](notebooks/nb0_prepare_target_clips.ipynb) chạy CPU, Internet bật. Đọc CSV và tải từng file từ cùng revision HF. Dùng timestamp PTS tương đối frame đầu, chọn **[target_start_in_clip_s, target_end_in_clip_s)**. Không thêm 0,5 giây hai đầu. Giữ tên video, đặt PTS đầu ra về 0. Dùng FFmpeg re-encode H.264, kiểm tra từng PTS và số frame. Cache HF và clip đã xác minh ở thư mục tạm của session. Chỉ công bố output sau khi đủ 100.

- Output `/kaggle/working/real2sim_targets/target_clips/*.mp4` và `targets.csv` chứa provenance, caption, mốc và số frame. Save Version → Create Dataset private → gắn cùng dataset vào NB1–NB4.
- `006_a3dc6008_127.mp4` có target 1,628–28,651 s, dài 27,023 s theo CSV. Bản đầu lỗi kiểm tra timestamp. Đã chuyển sang chọn chỉ số từ PTS, giữ timebase, bỏ B-frame/edit list, log mismatch, retry clip lỗi. Test local với video mẫu VFR và MP4 có sẵn, chưa chứng minh nguyên nhân trên chính file 006. Việc chạy tới NB3 cho thấy người dùng đã đi qua khâu chuẩn bị.
- Đề xuất padding ±0,5 s chỉ là **thí nghiệm tương lai** cho clip ngắn hoặc bắt đầu khi đã cầm vật. Nếu thử, giữ target riêng để chấm điểm và chạy lại NB0–NB4 trong thư mục khác. Chưa tự bật.
- NB1–4 dùng [video.py](src/real2sim_ego/utils/video.py) quét đệ quy, chia theo danh sách sắp xếp và stride từ FPS danh nghĩa, mục tiêu 15 fps, cạnh dài tối đa 960. NB0 cắt theo PTS không đồng nghĩa tất cả stage sau đã đồng bộ chính xác video VFR. Dùng đúng `target_clips`, tránh trùng stem.

### Notebook và luồng dữ liệu

| Notebook | Input và cấu hình | Xử lý và output |
|---|---|---|
| [NB1](notebooks/nb1_stage1_egohos.ipynb) | `VIDEO_IN`, `OUT_DIR`. Kiểm tra `REPO_URL` còn placeholder và đường dẫn 5 clip cũ trong bản local. | EgoHOS, lấy mẫu mỗi 3 frame đã downsample, tìm mask tay, object, contact. Xuất `stage1/<stem>.npz`. |
| [NB2](notebooks/nb2_stage2_sam2.ipynb) | `VIDEO_IN`, `STAGE1_IN`, `SEMANTICS_IN`, `OUT_DIR` | SAM 2.1 theo dõi tay và vật. Xuất `stage2/audit/*.npz` và `stage2_diagnostics.zip`. |
| [NB2b](notebooks/nb2b_verify_masks.ipynb) | Audit NB2, video NB0 khi cần | Kiểm chứng và sửa mask. Giữ `object_inventory.zip`. |
| [NB2c](notebooks/nb2c_scene_clouds.ipynb) | NB0, audit NB2 và inventory NB2b | MoGe-2, camera và point cloud từng vật trong `scene3d/`. NB3 và NB4 bên dưới thuộc nhánh cũ, cần `stage2/*.npz` có geometry. |
| [NB3](notebooks/nb3_stage3_hawor.ipynb) | `VIDEO_IN`, `STAGE2_IN`, `OUT_DIR`, MANO_LEFT/RIGHT.pkl, tùy chọn hawor-wheels. | HaWoR → MANO → căn chỉnh world. Xuất `stage3/*.npz` và report. |
| [NB4](notebooks/nb4_stage4_5_track_mujoco.ipynb) | `VIDEO_IN`, `STAGE2_IN`, `STAGE3_IN`, `STAGE4_OUT`, `MUJOCO_OUT` | Stage 4 dựng asset, tracking và optimize. Stage 5 export, kiểm tra, render. Output `stage4/` và `mujoco_scenes/`. |

NB2 tự tìm nguồn duy nhất hoặc nhận đường dẫn cụ thể. NB4 dùng find lấy thư mục stage đầu tiên nên cần kiểm tra biến nếu gắn nhiều dataset. NB3 để trống hai input sẽ tìm cặp `target_clips` và `stage2` có stem khớp. Nếu nhiều cặp hoặc dùng bộ khác hãy điền rõ. Đổi dataset, code, tracker hoặc config nên dùng session/thư mục output mới. Resume không kiểm tra toàn bộ fingerprint dữ liệu hay version.

**Phạm vi chạy lại**: đổi cắt video → NB0 trở đi. Đổi contact EgoHOS → NB1 trở đi. Đổi mask SAM 2 → NB2 trở đi. Đổi depth, camera của nhánh mới → NB2c. Đổi HaWoR/alignment → NB3 và NB4. Đổi asset, tracking, grasp, thêm dữ liệu skin vào NPZ → NB4. Nếu chỉ đổi renderer và Stage 4 đã lưu đủ trường, chạy riêng Stage 5 được. Sau sửa batch hiện tại có thể giữ NB1/NB2 hợp lệ.

## 4. NB3 và vấn đề đang mở

**Lỗi gốc**: `012_8dce12c1_2.mp4`, shard 1 dừng ở 5/50. FFmpeg báo 27 frame ở 30 fps (~0,9 s trong luồng HaWoR). Cảnh báo AMP deprecated và nested tensor không phải exception cuối. Exception là `FileNotFoundError` tìm file khớp `*_tmp_012_8dce12c1_2*`. Lỗi này xảy ra sau khi không lấy được MANO từ capture và dữ liệu trả về. Không suy ra thời lượng chính xác của target từ riêng log FFmpeg.

- [HaWoR upstream](https://github.com/ThunderVVV/HaWoR/blob/main/scripts/scripts_test_video/hawor_video.py) có thể bỏ qua track có dưới hai detection. Có thể do che khuất, tay ngoài khung, detector hoặc cache. Chưa đọc được chính clip 012. Trước đây fallback dò tên file và sai định dạng. HaWoR trả về danh sách chỉ số frame theo tay và lưu tham số ở `cam_space/{0,1}/first_last.json`.
- [stage3_hand_4d.py](src/real2sim_ego/stages/stage3_hand_4d.py) vẫn ưu tiên capture trực tiếp 778 đỉnh MANO khi HaWoR gọi renderer. Nếu không có, dùng `_recover_cam_space` giải mã root, hand pose, trans, betas bằng hàm MANO trái/phải của HaWoR. Dùng chỉ số trong chunk nếu có khoảng trống. Tách scratch mỗi clip, xóa khi xong. Nếu thực sự không có track thì ghi NO_VALID_HAND, không tạo tay giả. WiLoR là backend tùy chọn, chưa tự động thay HaWoR cho clip thất bại.
- [nb3.py](src/real2sim_ego/nb3.py) là launcher chính thức. Notebook gọi `python -m real2sim_ego.nb3` từ gốc repo. Hai subprocess độc lập dùng CUDA_VISIBLE_DEVICES 0/1 nên mỗi tiến trình đều thấy cuda:0. Không dùng lại file vá `NB3_resume.py` của chat cũ.
- [batch.py](src/real2sim_ego/batch.py) và [io_schema.py](src/real2sim_ego/io_schema.py) xử lý từng clip, ghi NPZ qua file tạm, kiểm tra output đã có, báo cáo từng shard và gộp. Các notebook bỏ `--overwrite` mặc định. File đầu ra cũ hợp lệ được bỏ qua. Lỗi clip riêng lẻ được ghi lại. Lỗi hệ thống như hết ổ đĩa, shard chết hoặc cả lô không thành công có thể vẫn làm notebook báo lỗi. Giải phóng cache CUDA không bảo đảm khôi phục được GPU khi process bị kill.
- Xem `/kaggle/working/stage3/stage3_report.json` và `stage3_report_shard0.json`, `stage3_report_shard1.json`. Trường `counts`, `clips`. Trạng thái OK, RESUMED, NO_VALID_HAND, MISSING_INPUT, OOM, ERROR. SHORT_CLIP là cảnh báo dưới 1 giây. `source=cam_space_json` cho biết đi qua nhánh phục hồi. Muốn biết lý do đọc `reason`, `traceback`. Clip không có NPZ Stage 3 thường thành MISSING_INPUT ở Stage 4.
- Kiểm thử local trước bàn giao: P0–P5.0.1, hand skin, smoke MuJoCo, batch, launcher hai subprocess với fixture. Có giả lập JSON MANO, mất track, OOM, NPZ lỗi, kiểm tra resume và input mơ hồ. Sau lần sửa launcher đã chạy lại test_nb3, test_batch và test_p1. Chưa xác nhận end-to-end trên Kaggle hai T4 với 100 clip. Không khẳng định 012 đã được khôi phục.

## 5. Bản đồ code và lịch sử quyết định

Đọc [default.yaml](configs/default.yaml) và [config.py](src/real2sim_ego/config.py) cùng source thực tế. [README](README.md), [tài liệu khảo sát](real2sim_survey_and_pipeline.md) và một số docstring cũ có thể khác code hiện tại. Đường dẫn dưới đây tính từ `src/real2sim_ego/`.

| Mốc Git | Thay đổi và lý do |
|---|---|
| P0 `6b3eab3`, multiview `23160c8` | Ban đầu clip 1–2 tay xa vật, clip 3 camera đứng yên dù đầu quay, clip 4–5 chọn sai object. Thêm motion seeds, chấm proposal, camera PnP và preview nhiều góc. |
| P1 `8f85994` | EGO trông đúng nhưng FRONT/RIGHT lộ sai depth hàng chục cm. Mask có cẳng tay làm median depth sai, scale toàn tay giữ nguyên phép chiếu. Dùng vùng MANO chiếu lên mask và depth hợp lệ, ổn định scale, chỉnh theo tia nhìn. Không có bằng chứng đủ để thay MoGe-2. |
| P2 `494217d` | Sau P1 nhiều object thành box, ngón xuyên vật, metric đầu ngón có thể quá đẹp. Thêm kiểm tra toàn tay, refinement khớp, phân loại hình học tốt hơn, open_box, chống xuyên và kiểm tra chất lượng. |
| P3 `b91d5b1` | Với hộp mở nắp, sau khi đặt xuống người dùng chạm nắp làm anchor kéo hộp. Phân đoạn grasp, transport, place, release, ổn định sau đặt. Ưu tiên phần pick-and-place, chưa mô phỏng đầy đủ nắp. |
| P4 `6bcffa0`, P4.1 `63089fc` | Phân biệt tay hoạt động, lift, ổn định bàn, kiểm tra thả vật tĩnh/động, chống va mép hộp. Xử lý vấn đề SpaTracker về import, compatibility và VRAM. |
| P5.0 `ca231e0` | Cải thiện pycolmap, phân đoạn lift, motion diagnostics. Khi ưu tiên SpaTracker, có lỗi device/fallback và một lượt chỉ 2/5 được chấp nhận. Hộp đổi góc mạnh ở f37–40 và f53, góc sai lan sang frame dùng centroid. |
| P5.0.1 `64a71b9` | Quay về flow_moge mặc định. Thêm kiểm tra chuyển động, sửa góc giật nếu ít bằng chứng, auto so hai tracker theo cả clip, cải thiện chọn tay phụ. Kết quả cũ 5/5. |
| Skin `6bdd2ff` | Chuyển mesh MANO từ NB3 sang NB4 và cập nhật theo pose tối ưu. Hiển thị trong preview/viewer. Không thay collider hay lực. |
| Batch `d80e7a3` | NB0, xử lý lỗi từng clip, cache HaWoR, report, launcher NB3. Thay đổi biến đường dẫn NB3 trong working tree mới hơn commit này. |

### Chi tiết quan trọng khi debug

- `stages/stage1_egohos.py`, `stages/stage2_sam2_moge.py`, `utils/active_object_prompt.py`, `utils/ego_motion.py`: proposal từ contact và chuyển động sau bù camera, click dương/âm và box, propagate hai chiều, rank_track, ước lượng lại camera. Xem log [P0], `object_candidates`, `selected_candidate`, `camera_quality`. Các ý kiến review trước từng nêu cạnh lẻ, PnP mất một đầu cặp frame, drift mặt bàn, vật lớn ảnh hưởng camera. Kiểm tra regression bằng code và dữ liệu, đừng coi mọi giả thuyết là bug còn tồn tại.
- `utils/hand_depth.py`: so `left/right_depth_stats`, overlap, arm_z, vùng MANO, MAD, dịch z và dịch pixel, `hand_alignment`. `T_world_from_cam` theo frame, `intrinsics_px`, world tính mét, bàn z=0. Sai hệ camera NB2 và NB3 thì chạy lại NB3.
- `stages/stage4_asset_track_opt.py`, `utils/mesh_ops.py`: chọn point cloud, box/ellipsoid/cylinder/extruded_mesh/open_box, collision proxy, track điểm 2D → lift 3D → Kabsch RANSAC. Nguồn pose có thể là kabsch, mask_centroid, hand_transport hoặc nội suy. **valid_pose=100% không đảm bảo 100% rotation có đo trực tiếp**.
- `utils/tracking_quality.py`: so inlier ratio, RMSE, IoU silhouette gần đúng, bước dịch chuyển, tốc độ/gia tốc góc, xuyên bàn. Sửa jump góc yếu bằng giữ góc hoặc SLERP. Mặc định `flow_moge` (LK + depth). `spatracker_v2` thử nghiệm; `auto` chạy hai ứng viên và chọn theo clip. Xem tracker thực dùng, requested_tracker, spa_attempts, tracking_quality. Chưa có lý do bật auto cho 100 clip. Các file `utils/spa_*.py` chứa logic tương thích và bộ nhớ.
- `utils/interaction.py`, `transport.py`, `placement.py`, `grasp.py`, `release.py`: chọn tay theo đồng chuyển động, phân đoạn, tối ưu tay/vật/bàn, refine khớp, tránh mép hộp, kiểm tra thả. Ví dụ clip 4 trước bị đổi kết luận khi tay trái tăng 2 → 3 match so với 16–17 bên phải. Đã thay ngưỡng cứng bằng bằng chứng tương đối theo đoạn, vẫn giữ trường hợp bimanual.
- `stages/stage5_mujoco_export.py`, `utils/hand_skin.py`, `motion_quality.py`: export MJCF, report, kiểm tra placement và clip, render RGB + masks, EGO, FRONT và RIGHT. `stage5_mujoco.hand_visual: skin` mặc định, đổi `skeleton` để debug. Skin màu da, chưa có texture thật. Có thể fallback skeleton nếu thiếu faces/mesh. Với ZIP trước skin, cần chạy lại NB4 từ output NB3 có mesh. Viewer và preview biên dịch skin trong bộ nhớ. Mở riêng scene.xml vẫn là collider khung xương.

### Đọc output NB4

- `stage4/<stem>.npz`, `stage4/meshes/` → `mujoco_scenes/<stem>/` hoặc `mujoco_scenes/_rejected/<stem>/`. Thường có `scene.xml`, `trajectory.npz`, `quality_report.json`, `task.json`, `preview.mp4`, meshes nếu cần, `pick_place.npz` khi có đoạn đủ điều kiện. Preview có thể lỗi riêng dù XML đã xuất.
- Stage 5 xử lý thành công một clip vẫn có thể REJECTED. Xem `batch_filter_report.json` với accepted/rejected/failed thay vì suy từ OK của report tiến trình. Kiểm tra cả `no_confirmed_lift`, `incomplete_placement`, `unstable_physics_release`, `no_supported_grasp`, gap, penetration, anchor jump, wrist correction. Không nới ngưỡng chỉ để tăng tỷ lệ.
- Đọc NPZ bằng `real2sim_ego.io_schema.load_stage_npz` hoặc `np.load(..., allow_pickle=False)` và `json.loads(str(a["__meta_json__"]))`. Xem `events`, `placement`, `task_state`, `grasp_confidence`, `pose_source`, `pose_inliers`, `obj_pos_world_raw`, `obj_rot_world_raw`, `left_joints_world_raw`, `left_joints_pre_refine`, `left_joints_world` và tương tự bên phải. Tránh đo bước nhảy qua khoảng detection invalid. Kiểm tra key thực tế vì các ZIP cũ khác schema.

## 6. Bằng chứng từ 5 clip cũ

Bản ZIP đã kiểm tra khi bàn giao là `C:/Users/dell/Downloads/P1_diagnostics.zip`, 891076 byte, SHA-256 `DC26D84DF848378D6652BE30C8DFE5311BD923CE15A682142392540E87D77435`. Tên ZIP được dùng lại nhiều lần, **không suy version từ tên P1**. Lượt này cả 5 report ghi `flow_moge`, tracking version 5.0.1, 5 accepted, 0 rejected. ZIP trước khi thêm skin, không có mesh tay. Video tải xuống có số thứ tự thay đổi giữa các lần gửi, ghép bằng nội dung và stem.

| Clip | Quan sát | Tư thế thử | Tụt >50 mm | Trung vị tụt |
|---|---|---:|---:|---:|
| clip1_green_pepper_left | Ớt trái, extruded_mesh | 32 | 31 | 175 mm |
| clip2_orange_left | Cam trái, ellipsoid | 39 | 33 | 214 mm |
| clip3_cardboard_box_bimanual | Hộp mở, hai tay | 14 | 14 | 295 mm |
| clip4_green_pepper_right | Ớt phải, từng nhận nhầm tay phụ | 33 | 32 | 299 mm |
| clip5_starfruit_right | Khế phải, ellipsoid còn thô | 33 | 33 | 305 mm |
| **Tổng** | **5 clip, nhiều frame tương quan** | **151** | **143 (94,7%)** | |

**Giật ngón tay.** Quả cam f64–67 (~4,27–4,47 s ở 15 fps) thấy rõ trên FRONT và RIGHT. Khoảng dịch đầu ngón giữa trái (joint 12) tương đối cổ tay (joint 0), mm, theo các bước 63→64, 64→65, 65→66, 66→67:

| Dữ liệu | 63→64 | 64→65 | 65→66 | 66→67 |
|---|---:|---:|---:|---:|
| Raw và pre-refine | 20,1 | 23,4 | 32,1 | 22,8 |
| Sau refine | 55,7 | 23,7 | **91,8** | 28,1 |

Công thức: lấy hiệu tọa độ đầu ngón trừ cổ tay cùng frame, rồi norm sai phân hai frame ×1000. Chỉ số này loại tịnh tiến cổ tay nhưng còn ảnh hưởng xoay tay. Không đồng nhất với jerk hoặc chỉ số world-frame trong report. Occlusion có thể gây sai số raw, nhưng ví dụ này chứng minh bước sau còn khuếch đại chuyển động. Khi điều tra, so cả các frame trong hệ palm và object local, pose vật và thời điểm chuyển pha. Trong `grasp.refine`, hai đầu ngón được chọn theo khoảng cách trung vị trên đoạn cầm, có loss trượt và làm mượt dịch chuyển, chưa có đủ ràng buộc gia tốc toàn bộ khớp.

**Giữ vật.** Preview đặt `kinematic_object=True` ở từng frame. Các chỉ số gap, xuyên vật và test sau thả liên quan đến hình học và placement. `utils/transport.py::release_test` đưa tay ra xa, xét vật ổn định sau thả. Chưa có test chống rơi trong giai đoạn carry tích hợp sẵn. Skin không tạo lực, collider là các sphere và capsule. Không coi ACCEPTED là bằng chứng robot thực thi được grasp.

**Cách tái hiện thử nghiệm riêng**: với từng scene, lấy event đầu, bắt đầu từ lift_frame (fallback transport_frame) + 2 đến trước place_frame − 2. Tạo MjData mới mỗi frame, áp pose một lần rồi nâng vật và tất cả mocap thêm 0,55 m. Giữ tay đứng yên, không replay qpos nữa. Mô phỏng 0,25 s từ nghỉ dưới trọng lực. Đếm độ giảm z >50 mm. Không có controller chủ động bóp, chưa ước lượng lực người, dùng hình học và tham số vật lý proxy. Đây là test chẩn đoán tĩnh, 151 mẫu không độc lập, **không phải tỷ lệ thất bại ngoài đời**. Chạy đoạn dưới với thư mục scene đã có XML, mesh và trajectory của từng clip. Nếu trích từ ZIP, giữ nguyên đường dẫn meshes tương đối.

```python
from pathlib import Path
import mujoco as mj
import numpy as np
from real2sim_ego.io_schema import load_stage_npz
from real2sim_ego.stages.stage5_mujoco_export import set_mujoco_frame_state

def hold_probe(scene_dir):
    scene = Path(scene_dir)
    a, meta = load_stage_npz(scene / "trajectory.npz")
    if not meta.get("events"):
        return None
    e = meta["events"][0]
    start = e.get("lift_frame") if e.get("lift_frame") is not None else e.get("transport_frame")
    end = e.get("place_frame")
    if start is None or end is None or end - start <= 4:
        return None
    model = mj.MjModel.from_xml_path(str(scene / "scene.xml"))
    drops = []
    for t in range(start + 2, end - 2):
        d = mj.MjData(model)
        set_mujoco_frame_state(model, d, a, t, kinematic_object=True)
        d.qpos[2] += .55  # object_freejoint is the first joint in this MJCF
        d.mocap_pos[:, 2] += .55
        mj.mj_forward(model, d)
        z = float(d.qpos[2])
        mj.mj_step(model, d, nstep=round(.25 / model.opt.timestep))
        drops.append(1000 * (z - d.qpos[2]))
    return len(drops), int((np.array(drops) > 50).sum()), float(np.median(drops))
```

## 7. Các đề xuất đang chờ, chưa triển khai

Tên phiên bản dưới đây là nhãn thảo luận, chưa phải cam kết thứ tự. Chốt lại sau benchmark 100. Nên giữ từng thay đổi tách biệt để so sánh công bằng.

| Ưu tiên đề xuất | Nội dung và tiêu chí |
|---|---|
| P5.2 — độ mượt tay | So raw/pre-refine/final trong hệ palm và object. Tìm frame lỗi occlusion, đổi contact, đổi góc vật, mất track. Thêm regularization vận tốc/gia tốc góc, giới hạn giải phẫu, phát hiện outlier và nội suy ngắn có độ tin cậy. Giữ bone length, cho phép mở tay ở release. Đo jerk, p95 và cực đại, gap, penetration trước/sau. |
| P5.3 — đo lực giữ | Đưa gravity test vào report trước, **chưa làm tiêu chí loại**. Ghi số frame đủ điều kiện, gravity_drop_mm, grasp_stability_ratio, relative_slip_mm, contact_finger_count, contact_opposition, gravity_balance_feasible. Thử độ nhạy với ma sát, mass, proxy, đừng ép kết quả bằng khóa vật vào tay. |
| P5.4 — cấu hình tiếp xúc | Phân biệt pinch, tripod, power, spherical, hook, bimanual. Ngón cái đối diện, đầu ngón, đốt ngón, lòng bàn tay. Hai đầu ngón gần nhất có thể cùng phía. Xét vai trò tay đỡ và tay thao tác. |
| P5.5 — contact mechanics | Kiểm tra lực tiếp xúc khả thi trong nón ma sát, cân bằng tổng lực với trọng lực và cân bằng mô-men quanh COM. Cân bằng trọng lực là bài toán hẹp hơn force closure. Sau đó mới tối ưu có xét ma sát và lực. |
| P6.0 — hiểu hành động | Chỉ thử khi có bằng chứng lỗi semantic. Caption, keyframe, vai trò tay, object chính/phụ, loại grasp và loại action. Giữ đối chứng không VLM. |
| P5.1 cũ / P6.1 dự kiến — dựng vật | Đã nghiên cứu sơ bộ, **đang hoãn**. Xem [P5_1_reconstruction.md](P5_1_reconstruction.md). Thử TripoSR trước với khế/ớt, cam làm đối chứng, hộp giữ lòng rỗng. Có thể thử Stable Fast 3D nếu ưu tiên texture. Chọn frame ít che, căn theo mét và hệ local, thử chỉ thay visual trước khi thay collision. Chưa benchmark model nào trên T4. |
| P6.2 — simulation động | Sau khi có chẩn đoán ổn định, thử controller bàn tay và object thực sự tự do dưới lực tiếp xúc trong carry. Phân biệt replay, giữ tĩnh và thao tác động. |

### Agent / VLM và dữ liệu ngoài pick-and-place

- Tình trạng hiện tại là các model perception kết hợp hình học, tối ưu số và quy tắc. Nhiều proposal, retry, auto tracker hoặc solver lặp không phải agent tự lập kế hoạch.
- Ý tưởng ít can thiệp nhất: dùng caption từ `targets.csv` và khoảng 6–8 keyframe, có thể đánh số overlay các proposal để VLM chọn đúng vật hoặc gợi ý bbox/click cho SAM2. NB0 lưu caption nhưng hiện pipeline không dùng caption để chọn vật. Muốn rerank sau khi tạo proposal thì cần giữ ảnh/mask ứng viên trong NB2. Nếu không có proposal đúng, rerank đơn thuần không đủ.
- Một lượt inference có cấu trúc cho mỗi clip, trả JSON như `action_type, primary_object, secondary_object, active_hand, support_hand, grasp_type, expected_contact, requires_lift, requires_articulation`. Dùng như gợi ý mềm, kiểm tra bằng video, mask và geometry. Có thể chỉ gọi khi bất định. Không giao cho LLM việc tính lực, sửa tọa độ từng frame hay sinh toàn bộ scene. Chưa cần agent sinh code. Nếu sau này thử retry có agent, giới hạn 1–2 lượt với danh sách thao tác xác định sẵn.
- Ứng viên từng nêu: Grounding DINO + SAM2 nếu chỉ cần grounding, Florence-2, Qwen2.5-VL 3B/7B, SAM 3. Chưa kiểm chứng độ chính xác, license, tương thích hoặc VRAM cho cấu hình này. Không tự thay model vì lời nhận xét về MoGe-2 hoặc một clip lỗi.
- Hành động trượt/đẩy có thể không cần lift. Mở ngăn kéo cần prismatic joint, mở nắp bản lề cần revolute joint, vặn nắp chai có thể cần nhiều vật và hai vai trò tay. Đổ, thao tác đang cầm sẵn, biến dạng hoặc nhiều vật đều cần đánh giá riêng. Đây là ví dụ cần kiểm tra khi xem 100 clip, chưa phải thống kê dataset.
- Ablation gợi ý: baseline → chọn vật theo ngữ nghĩa → phân loại action và điều kiện đánh giá phù hợp → reconstruction → retry giới hạn. Ghi cả độ chính xác chọn vật, tracking, grasp, stability, acceptance, thời gian, bộ nhớ và số lần gọi model. Khi benchmark, lưu commit, config, HF revision, clip ID, thư mục output, tránh thay nhiều yếu tố cùng lúc.

## 8. Cách tiếp tục làm việc

Từ thư mục project trên PowerShell, có thể kiểm tra nhanh với môi trường local đã có:

```powershell
git status -sb
git log -5 --oneline
$env:PYTHONPATH = "$PWD\src"
$env:OMP_NUM_THREADS = "1"
& .\.venv\Scripts\python.exe -B tests/test_nb3.py
& .\.venv\Scripts\python.exe -B tests/test_batch.py
& .\.venv\Scripts\python.exe -B tests/test_p1.py
& .\.venv\Scripts\python.exe -B tests/test_hand_skin.py
& .\.venv\Scripts\python.exe -B tests/smoke_test_pipeline.py
```

Có thêm `tests/test_p0.py` đến `test_p501.py` và `test_spa_ba.py` tùy dependency. Đừng báo đã chạy inference 100 clip chỉ vì unit test hoặc mock pass. Không tự commit/push, sửa notebook, thay model hay đổi tiêu chí benchmark khi người dùng chỉ hỏi đánh giá.

**Lời mở đầu có thể dán vào chat mới**

> Đọc file HANDOFF_REAL2SIM.md trong D:\VinUni-AI20k\VinRobotics\Real2Sim_Egocentric để tiếp tục project. Kiểm tra Git và code thực tế trước khi kết luận. Mình đang benchmark bộ 100 clip trên Kaggle 2 T4, vừa sửa NB3 sau lỗi clip 012. Ưu tiên phân tích kết quả mình gửi, chưa triển khai các đề xuất mới khi chưa thống nhất. Khi sửa hãy giữ đường dẫn input/output chỉnh được trong notebook, sửa từ source và cho biết cần chạy lại từ NB nào.
