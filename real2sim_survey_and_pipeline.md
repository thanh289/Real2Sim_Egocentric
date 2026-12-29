# Tài liệu Thiết kế & Tổng quan Nghiên cứu: Real2Sim Tối giản từ Video Người Thao tác (Human Video $\rightarrow$ MuJoCo)

Tài liệu này tổng hợp đầy đủ toàn bộ thảo luận về đề bài, đặc thù dữ liệu thực tế, nền tảng vật lý trong **MuJoCo**, phân tích ưu/nhược điểm sòng phẳng của từng paper/model (có kiểm chứng GitHub + code + checkpoint + VRAM), cách xử lý các ca khó (**tay xuyên mặt bàn**, **vật nhỏ/mảnh/dẹt**, **nắp thùng đóng mở**), và kiến trúc chốt cho **Pipeline Bản V1** chạy khả thi ngay trên 1 GPU phổ thông (12–16GB VRAM) không cần thuê server lớn.

---

## 1. Xác định Đề bài & Các Ràng buộc Thực tế

### 1.1. Tại sao không dùng hướng Agentic Full-Scene (như `real2sim.bot`)?
Các hệ thống kiểu **Agentic Real-to-Sim-to-Real** (`real2sim.bot`) dùng VLM + Coding Agent lặp đi lặp lại việc dựng toàn bộ căn phòng, viết code căn chỉnh mesh, thử nghiệm vật lý trong simulator rồi tự sửa tiếp. Dù chất lượng từng cảnh rất đẹp, thời gian xử lý **quá lâu và đắt đỏ** (cỡ vài giờ đến cả ngày mới xong 1 video), không thể dùng để sản xuất dữ liệu hàng loạt (batch processing) phục vụ huấn luyện robot.

### 1.2. Mục tiêu & Triết lý thiết kế của dự án
1. **Tối thiểu hóa / Loại bỏ Agentic (0% LLM Loop):** Xây dựng một pipeline chạy thẳng (deterministic / modular feed-forward), không để LLM/Agent mò mẫm sửa từng video.
2. **Tái tạo tối giản theo tương tác (Interaction-Centric):** Bỏ qua hoàn toàn background thừa; chỉ tái tạo **2 bàn tay người + (các) vật thể thực sự bị tay chạm/tương tác + mặt phẳng bàn làm việc**.
3. **Đích đến là Physics Simulation trong MuJoCo (không phải chỉ để ngắm/render):**
   - Không dùng **3D Gaussian Splatting (3DGS)** làm biểu diễn đích, vì 3DGS chỉ mạnh về render ảnh chứ không có bề mặt khép kín (watertight surface), thể tích đặc, khối lượng hay mô-men quán tính (mass/inertia) để tính va chạm tiếp xúc.
   - Hình học của vật thể không cần đẹp: một cái bàn phím hay cái hộp chỉ cần khối hộp chữ nhật (`box` primitive), khối đùn `2.5D` hoặc coarse mesh là đủ miễn **kích thước thật (metric scale), vị trí và va chạm chuẩn**.
4. **Đi từ đơn giản trước & Vừa sức phần cứng (12–16GB VRAM):**
   - Ưu tiên các model có sẵn **GitHub + Code + Checkpoint đầy đủ**, cài đặt gọn, chạy nối tiếp từng khâu trên GPU tầm trung (T4 / RTX 3060 / 4060Ti) mà chưa cần thuê GPU 32GB+.
5. **Chấp nhận tỷ lệ thành công trên đa số (High Pass-Rate + Auto-Filter):**
   - Không cầu toàn bắt pipeline xử lý đúng 100% mọi trường hợp dị biệt (ví dụ đeo găng tay đen kịt hoặc che khuất hoàn toàn). Chỉ cần **đa số video (tay trần, thao tác rõ) ra output chuẩn**, kèm một bước kiểm tra tự động ở cuối để loại bỏ các video tái tạo lỗi.

### 1.3. Đặc thù rút ra từ dữ liệu thực tế & trao đổi với Mentor

![Ví dụ một khung hình egocentric thực tế trong bộ dữ liệu](C:/Users/dell/.gemini/antigravity/brain/7b8aabcf-e66d-4eda-a9bf-1e2551fd5fba/egocentric_sample.jpg)

Từ ảnh mẫu và xác nhận của anh mentor, pipeline phải tính trước 5 đặc điểm dữ liệu sau:
- **Thuần RGB (Không có LiDAR / cảm biến Depth phần cứng):** Bắt buộc phải khôi phục độ sâu từ ảnh đơn/video (**Monocular Metric Depth Recovery**) để giả lập kênh Depth (`Pseudo RGB-D`) cho toàn bộ không gian 3D.
- **Góc quay Egocentric Top-Down & Ít dịch chuyển camera (Low Parallax):** Camera gắn đầu/ngực nhìn thẳng xuống bàn, ống kính góc khá rộng. Nhiều video chỉ dài ~10–20 giây (ví dụ đứng một chỗ mở/đóng nắp thùng) nên camera hầu như không đi vòng quanh vật thể $\rightarrow$ các phương pháp đòi hỏi đa góc nhìn (multi-view SfM) sẽ không thấy thêm mặt bên của vật.
- **Tay trần là đa số, nhưng có ca đeo găng tay + gắn tracker ở cổ tay:** Các model tay (segmentation/pose) vẫn xử lý tốt đa số video tay trần; với một số ca đeo găng bảo hộ + hộp IMU trên cổ tay (như ảnh trên), cần kiểm tra thực tế và lọc bỏ nếu model bắt trượt.
- **Vật thể nhỏ, mảnh/dẹt & xếp thành cụm sát nhau:** Ngoài các hộp có khối rõ ràng, dữ liệu có nhiều linh kiện nhỏ, tấm mỏng, bàn phím, nắp hộp, hoặc hàng chục chi tiết giống hệt nhau xếp sát nhau trên mặt bàn phủ bạt.
- **Vật có bộ phận đóng/mở (Articulated / Multi-part):** Ví dụ thao tác *cầm nắp thùng mở ra rồi đóng lại* — nếu gom cả nắp lẫn thân thùng vào 1 mesh cứng duy nhất thì vào MuJoCo sẽ không mở ra được, bắt buộc phải hiểu/tách phần chuyển động (`cái nắp`) riêng với phần tĩnh (`thân thùng`).

---

## 2. Cơ chế Vật lý trong MuJoCo & Giải phẫu Lỗi "Tay xuyên Mặt bàn"

### 2.1. "Assets" trong MuJoCo là gì? Phân biệt Visual Mesh và Collision Geometry
Trong file mô tả cảnh của MuJoCo (**MJCF / `.xml`**), tài nguyên hình học chia làm 2 nhóm rõ rệt:
1. **Primitive Shapes có sẵn (Built-in `<geom>`):**
   - Gồm `plane` (mặt phẳng vô hạn làm sàn/bàn), `box` (khối hộp), `cylinder` (hình trụ), `sphere` (hình cầu), `capsule` (viên nang).
   - Không cần nạp file bên ngoài, chỉ khai báo kích thước `size` và tọa độ trong `<worldbody>`. Tính toán va chạm bằng công thức giải tích nên **nhanh gấp hàng chục lần mesh và cực kỳ ổn định**.
2. **External Mesh Assets (`<asset><mesh file="..."/></asset>`):**
   - Dùng khi vật thể hoặc bàn tay có hình dạng phức tạp (nạp từ file `.obj` / `.stl` do pipeline tự dựng hoặc lấy từ thư viện có sẵn như **GSO**, **Objaverse**, **YCB**, **MuJoCo Menagerie**).

> [!WARNING]
> **Bẫy Convex Hull mặc định của MuJoCo:** Khi đưa bất kỳ một file `.obj` nào vào làm hình học va chạm (collision), MuJoCo mặc định **bọc kín nó thành 1 khối lồi (convex hull) duy nhất** (ví dụ cái cốc rỗng hay cái thùng mở nắp sẽ bị lấp đặc hoàn toàn). Muốn vật lõm có va chạm đúng, bắt buộc phải tách riêng:
> - **Visual geom** (`contype="0" conaffinity="0"`): chỉ để hiển thị.
> - **Collision geoms**: tổ hợp các khối `box`/`cylinder` hoặc tách mesh gốc thành nhiều mảnh lồi nhỏ bằng thuật toán **CoACD**.

### 2.2. Tại sao trong demo cũ, bàn tay lại đâm xuyên qua mặt bàn khi cầm hộp?
Hiện tượng **xuyên vật thể (interpenetration)** khi đưa kết quả từ video đơn mắt vào MuJoCo xuất phát từ **4 nguyên nhân cộng dồn**:

1. **Mập mờ Tỷ lệ – Độ sâu (Scale–Depth Ambiguity) giữa các model độc lập:**
   - Model ước lượng tay (như HaMeR/WiLoR) dự đoán bàn tay 3D trong hệ tọa độ camera dựa trên kích thước bàn tay trung bình và tiêu cự giả định $\rightarrow$ độ sâu $Z$ của tay dễ bị lệch vài cm.
   - Mặt bàn và cái hộp lại lấy độ sâu từ một nguồn khác. Khi chiếu ngược lên ảnh 2D thì tay–hộp–bàn vẫn khớp khít từng pixel, nhưng trong không gian 3D thì bàn tay đang nằm **thấp hơn mặt bàn 3–5 cm** $\rightarrow$ đâm thẳng xuống bàn.
2. **Sai góc nghiêng mặt phẳng bàn / trục trọng lực (Plane Tilt Error):**
   - Nếu mặt bàn thực tế hơi nghiêng so với trục camera (hoặc camera cúi nghiêng), chỉ cần ước lượng pháp tuyến mặt bàn lệch **3–5 độ** so với mặt phẳng $z = 0$ trong MuJoCo, thì ở đầu bàn bên này tay đúng độ cao nhưng dịch sang đầu bàn bên kia tay sẽ bị chìm xuyên xuống dưới mặt bàn.
3. **Phát lại thuần động học (Kinematic Replay):**
   - Nhiều demo sơ khai chỉ lấy tọa độ $(x, y, z, R)$ từng frame rồi ép trực tiếp vị trí bàn tay trong MuJoCo (hoặc tắt collision tay–bàn) mà không có bước tối ưu chống xuyên hay bộ điều khiển lực (PD controller). Tọa độ từ vision bảo $z = -0.03\text{ m}$ thì bàn tay cứ thế xuyên qua bàn.
4. **Che khuất (Occlusion) ở khoảnh khắc nắm vật:**
   - Lúc các ngón tay vòng xuống kẹp hai bên hoặc đáy hộp, đầu ngón tay bị chính cái hộp hoặc mu bàn tay che khuất khiến model đoán sai độ sâu ngón tay.

---

## 3. So sánh 4 Hướng đi lớn (Paradigms)

| Hướng đi (Paradigm) | Đại diện tiêu biểu | Nguyên lý cốt lõi | Ưu điểm | Lý do Chọn / Loại cho dự án |
| :--- | :--- | :--- | :--- | :--- |
| **1. Agentic Full-Scene** | `real2sim.bot` | VLM + Coding Agent lặp dựng cả phòng, tự viết code sửa mesh & physics theo feedback. | Đẹp, đầy đủ cả scene, tự sửa lỗi phức tạp. | **Loại:** Quá chậm (vài giờ–1 ngày/video), tốn chi phí, trái yêu cầu giảm tối đa agent. |
| **2. Rendering-only (3DGS)** | **Real2Render2Real** | Quét 3DGS của vật + track 6DoF $\rightarrow$ render hàng nghìn góc nhìn ảo cho VLA/Diffusion Policy. | Sinh dữ liệu ảnh cực nhanh và chân thực. | **Loại (nhưng đáng đọc để đối chiếu):** Bỏ qua physics simulator, không mô phỏng được lực tiếp xúc/va chạm trong MuJoCo. |
| **3. Per-Video Joint Implicit Opt** | **HOLD**, **ROHIT** | Tối ưu đồng thời mạng Neural SDF của cả tay và vật trên toàn bộ video bằng rendering loss. | Khớp hình học tay–vật chặt, không cần mẫu vật trước. | **Loại:** Tối ưu từng video mất hàng chục phút đến hàng giờ, không scale được nhiều video. |
| **4. Modular Feed-Forward + Lightweight Alignment** | Tư duy **EasyHOI** + **Human2Sim2Robot** | Ghép các foundation model chạy thẳng cho từng khâu + neo mặt bàn $z=0$ + tối ưu chống xuyên ~2 giây. | **Nhanh (1–2 phút/video), 0% agent**, chạy tốt trên GPU 12–16GB, xuất thẳng MuJoCo. | **CHỌN:** Cân bằng tối ưu giữa tốc độ xử lý hàng loạt, tài nguyên phần cứng và độ chuẩn vật lý. |

---

## 4. Phân tích & Kiểm chứng Thực tế Từng Khâu (Model, Code, Ckpt & Nhược điểm ẩn)

### 4.1. Bảng kiểm chứng điều kiện tiên quyết (GitHub + Checkpoint + Phần cứng)

Tất cả các model dưới đây đều đã được kiểm tra có **GitHub chính chủ, source code inference và pretrained checkpoints công khai**:

| Khâu | Model | GitHub Repo | Ckpt? | VRAM ước tính | Lưu ý cài đặt & Môi trường |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **1. Mask** | **EgoHOS** | `owenzlz/EgoHOS` | Có (`gdown`) | ~3–4 GB | Khóa cứng `mmcv-full==1.6.0` + PyTorch 1.12 cũ $\rightarrow$ **bắt buộc tách conda env riêng**. |
| **1. Mask** | **100DOH** | `ddshan/hand_object_detector` | Có | ~2–3 GB | Faster-RCNN cũ, chỉ hợp góc quay thứ 3 (exocentric), chỉ ra box chứ không ra mask. |
| **1. Mask** | **SAM 2** | `facebookresearch/sam2` | Có | ~3–4 GB | PyTorch 2.x mới, cài cực gọn, chạy rất nhanh. |
| **2. Tay 3D** | **WiLoR** | `rolpotamias/WiLoR` | Có (HF) | ~3–4 GB | Cài rất gọn (cần đăng ký tải file `MANO` `.pkl`). |
| **2. Tay 3D** | **HaWoR** | `ThunderVVV/HaWoR` | Có (HF) | ~10–14 GB | Kéo theo `DROID-SLAM` + `Metric3D` + `MANO`, cài phức tạp hơn WiLoR. |
| **2. Tay 3D** | **Dyn-HaMR** | `ZhengdiYu/Dyn-HaMR` | Có | ~10–14 GB | Có SLAM + tối ưu nhiều bước nên chạy chậm. |
| **3. Depth** | **MoGe-2** | `microsoft/MoGe` | Có (HF) | ~2–4 GB | Code rất sạch, cài 1 dòng; **nhớ dùng bản MoGe-2** (có metric scale). |
| **3. Depth** | **Video-Depth-Anything** | `DepthAnything/Video-Depth-Anything` | Có (Metric) | ~5–8 GB | Có sẵn checkpoint Metric cho video dài, mượt thời gian. |
| **3. Depth** | **VGGT** | `facebookresearch/vggt` | Có (HF) | ~8–16 GB | Mạnh cho đa góc nhìn, ít tác dụng cho clip ngắn đứng yên nhìn xuống bàn. |
| **4. Asset** | **TRELLIS** | `microsoft/TRELLIS` | Có (HF) | ~12–16 GB | Xuất thẳng mesh kín, chạy vừa GPU 16GB. |
| **4. Asset** | **TripoSG** | `VAST-AI-Research/TripoSG` | Có (HF) | ~10–12 GB | Mesh SDF rất sạch, cần ảnh vật tách nền rõ. |
| **4. Asset** | **SAM 3D Objects** | `facebookresearch/sam-3d-objects` | Có (HF gated) | **24–32+ GB** | Recommend chính thức **$\ge 32\text{GB}$ VRAM** $\rightarrow$ tạm hoãn ở Bản V1 để khỏi thuê GPU. |
| **4. Collision** | **CoACD** | `SarahWeiii/CoACD` | `pip install coacd` | CPU | Thuật toán tách khối lồi giữ hốc lõm cho MuJoCo, nhẹ và cực nhanh. |
| **5. Track** | **SpaTrackerV2** | `henry123-boy/SpaTrackerV2` | Có | ~6–8 GB | Track đám điểm 3D trực tiếp từ video RGB + monocular depth. |
| **5. Track** | **FoundationPose** | `NVlabs/FoundationPose` | Có | ~8–10 GB | Cần build CUDA extensions; chạy với RGB + Pseudo-Depth từ MoGe-2. |
| **5. Opt** | **EasyHOI** | `lym29/EasyHOI` | Có | Nặng (nhiều env) | **Chỉ làm cho 1 ảnh tĩnh**, không track video $\rightarrow$ chỉ mượn công thức Loss! |

---

### 4.2. Khâu 1: Phát hiện & Tách Vật thể đang bị chạm (`EgoHOS` + `SAM 2`)
- **Các paper làm gì & So sánh:**
  - **100DOH** (*CVPR 2020*): Phát hiện bounding box tay + box vật đang chạm + trạng thái tiếp xúc trên video góc nhìn thứ 3. Không hợp bằng `EgoHOS` khi dữ liệu của bạn là góc nhìn thứ nhất (egocentric) và cần mask chi tiết cho vật nhỏ.
  - **EgoHOS** (*ECCV 2022*): Phân đoạn tới từng pixel cho tay trái, tay phải, vật thể đang tương tác trực tiếp và đường biên tiếp xúc trên ảnh egocentric.
  - **SAM 2** (*Meta 2024*): Nhận prompt (mask/điểm/box) ở 1 frame rồi dùng bộ nhớ thời gian (memory bank) theo dõi mask vật thể xuyên suốt cả video.
- **Nhược điểm ẩn & Cách khắc phục trong pipeline:**
  1. `EgoHOS` chạy rời từng ảnh nên mask dễ nhấp nháy, và khi gặp **lưới nhiều linh kiện giống hệt nhau nằm sát rạt** có thể khoanh lem sang cục bên cạnh.
  2. **Cách kết hợp chuẩn:** Chỉ dùng `EgoHOS` để xác định *thời điểm tay bắt đầu chạm vật ($t_{\text{contact}}$)* và lấy tâm vùng vật chạm làm prompt cho **`SAM 2`**. Cho `SAM 2` track **cả xuôi (tới cuối video) lẫn ngược thời gian (lùi về frame 0)**. Tại frame 0, tay chưa chạm vào vật nên bạn thu được **mask hoàn toàn sạch, không bị tay che khuất**!
  3. Với thao tác kiểu **"mở nắp thùng"**: nhờ chỉ những điểm thuộc *cái nắp* di chuyển theo tay sau $t_{\text{contact}}$ (trong khi thân thùng đứng yên), kết hợp chuyển động quang học (optical flow / point tracks) với `SAM 2` sẽ giúp tách riêng mask *cái nắp* khỏi *thân thùng*.

---

### 4.3. Khâu 2: Ước lượng & Theo dõi Chuyển động Bàn tay 4D (Ưu tiên `HaWoR`, Dự phòng `WiLoR`)
- **Tại sao chuyển động Tay làm ngay ở đây, còn Vật lại phải sang Khâu 5 mới track?**
  - **Vật thể** là *khối cứng (rigid body)* bất kỳ chưa biết hình dạng nên phải đúc khối ở frame 0 rồi sang Khâu 5 mới bám điểm giải phép xoay/dịch 6DoF.
  - **Bàn tay** không phải khối cứng (ngón tay co duỗi liên tục) nhưng cấu trúc luôn cố định theo mô hình **MANO** (778 đỉnh mesh, 21 khớp cho Tay Trái / Tay Phải). Do đó ước lượng tham số MANO liên tục qua các frame $t = 0 \dots T$ chính là theo dõi chuyển động 4D của bàn tay.
- **Các paper làm gì & So sánh:**
  - **HaMeR** (*CVPR 2024*): Transformer dự đoán MANO từng ảnh crop; cần detector ngoài, dễ nhầm tay khi hai tay đan nhau.
  - **WiLoR** (*CVPR 2025*, `arXiv:2409.12259`): Tích hợp detector siêu nhanh + nhánh tinh chỉnh đặc trưng đa độ phân giải quanh từng khớp tay. Ăn rất ít VRAM (~3–4GB), cài trong 5 phút, nhưng chạy **độc lập từng frame (per-frame)** nên nếu dùng phải tự ghép ID tay (nhờ mask `SAM 2`), tự nội suy frame hụt và lọc mượt thời gian.
  - **HaWoR** (*CVPR 2025*): Thiết kế riêng cho **egocentric video**: tự động nối ID Tay Trái/Phải xuyên suốt video, mô hình hóa mượt theo thời gian (4D), có sẵn mạng **`Motion Infiller`** điền quỹ đạo khi tay bị khuất hoặc ra khỏi khung hình, kết hợp `DROID-SLAM` + `Metric3D`. Ăn ~10–14GB VRAM (vừa khít GPU T4 16GB trên Kaggle).
  - **Dyn-HaMR** (*CVPR 2025*, `arXiv:2412.12861`): Tối ưu 4D hai tay tương tác cho camera động; mượt nhưng chạy tối ưu nhiều bước chậm nhất.
- **Quyết định chốt & Lưu ý sống còn khi ghép `HaWoR` với `MoGe-2`:**
  - **Chọn `HaWoR` làm chính ngay từ đầu** (giữ `WiLoR` làm phương án dự phòng nhẹ nếu cần test nhanh hoặc gặp sự cố build môi trường) để ăn trọn khả năng tracking 4D mượt + tự điền frame khuất mà không phải tự viết logic nối frame cho tay.
  - **Cảnh báo tránh "2 hệ tọa độ World đánh nhau":** Bên trong `HaWoR` tự tạo một *World Space riêng* (từ DROID-SLAM), trong khi mặt bàn ($z=0$) và vật thể lại nằm trong *World Space của `MoGe-2 + RANSAC`*. Tuyệt đối không thả thẳng tọa độ world thô của `HaWoR` đè vào bàn của `MoGe-2` (sẽ lệch gốc vài cm gây xuyên bàn). Thay vào đó, lấy **quỹ đạo tay 4D đã mượt trong camera-space của `HaWoR`** rồi nâng lên hệ tọa độ mặt bàn bằng đúng phép biến đổi mặt bàn của `MoGe-2` (hoặc căn khớp quỹ đạo camera của `HaWoR` vào mặt bàn `MoGe-2`) — vừa giữ trọn độ mượt 4D, vừa đứng chuẩn 100% trên mặt bàn $z=0$, lại miễn nhiễm với lỗi SLAM trượt ở các clip ngắn đứng yên!

---

### 4.4. Khâu 3: Khôi phục Metric Depth từ RGB & Cố định Mặt bàn (`MoGe-2`)
- **Các paper làm gì & So sánh:**
  - **Depth Anything V2** (*NeurIPS 2024*): Mặc định chỉ ra **relative depth** (không có đơn vị mét, không biết tiêu cự FOV) $\rightarrow$ loại bản ảnh đơn này.
  - **VGGT** (*CVPR 2025 Best Paper*): Transformer đa góc nhìn xuất đồng thời pose camera + pointmap dưới 1 giây. Tuy nhiên thế mạnh của VGGT nằm ở *multi-view parallax* (camera đi vòng quanh cảnh); với clip ngắn 10 giây đứng yên đóng/mở nắp từ trên xuống thì không phát huy được tác dụng mà lại tốn VRAM hơn.
  - **MoGe-2** (*Microsoft 2025*): Từ **1 ảnh RGB**, dự đoán trực tiếp **Metric 3D Pointmap** (tọa độ $(X, Y, Z)$ tính bằng **mét thật** cho từng pixel), kèm góc mở camera (**FOV / Intrinsics $K$**) và bản đồ pháp tuyến (**Normal map**). *(Lưu ý: bắt buộc dùng checkpoint **MoGe-2**, vì bản MoGe-1 đời đầu chỉ là affine-invariant chưa có đơn vị mét).*
  - *(Dự phòng rất tốt cho video)* **Video-Depth-Anything (bản Metric)** & *(Ngoài luồng tham khảo)* **UniDepthV2**, **Apple Depth Pro**, **MegaSaM**.
- **3 Nhược điểm ẩn của `MoGe-2` & Cách hóa giải triệt để:**
  1. **Nhấp nháy độ sâu & trôi scale theo thời gian (Temporal Flickering / Scale Drift):** Vì `MoGe-2` xử lý từng frame độc lập, khi tay vung lên gần ống kính ở frame $t$, model có thể đoán toàn bộ mặt bàn bị tụt xa thêm vài cm so với frame 0.
  2. **Lắc đầu nhẹ của người đeo camera:** Làm mặt bàn trong hệ tọa độ camera hơi nghiêng qua lại giữa các frame.
  3. **Méo rìa ống kính góc rộng (Fisheye/Wide-angle):** Có thể làm rìa ngoài cùng của bàn hơi cong nhẹ (nên lấy vùng mặt bàn trung tâm quanh khu vực thao tác để fit mặt phẳng).

> [!TIP]
> **Thuật toán "Neo Mặt Bàn Tĩnh" (Table-Anchored Stabilization — tốn 0GB VRAM, giải quyết một lúc cả 2 nhược điểm đầu):**
> 1. **Ở Frame 0:** Lấy các điểm 3D thuộc mặt bàn (ngoài mask tay & vùng đồ vật nhô cao, có vector pháp tuyến từ `MoGe-2` đồng nhất) $\rightarrow$ chạy **RANSAC Plane Fitting** tìm mặt phẳng bàn $\rightarrow$ tính phép biến đổi cứng $T_{0 \to \text{world}}$ đưa mặt bàn về đúng mặt phẳng chuẩn **$z = 0$** (trục $+Z$ hướng thẳng từ bàn lên trời).
> 2. **Ở mọi Frame $t > 0$:** Fit lại mặt phẳng bàn của frame $t$ (hoặc khớp các điểm tĩnh trên mặt bàn với frame 0 bằng ICP/Kabsch có scale nhẹ) để tìm phép biến đổi $T_{t \to \text{world}}$.
> $\Rightarrow$ Kết quả: Mặt bàn đứng im tuyệt đối tại $z = 0$ xuyên suốt cả video, **khử sạch hiện tượng rung depth của `MoGe-2` VÀ khử luôn chuyển động lắc đầu nhẹ của camera mà không cần chạy SLAM nặng nề!**

---

### 4.5. Khâu 4: Tái tạo Asset 3D cho Object & Xử lý Vật Nhỏ / Mảnh / Dẹt

#### Liên hệ với LGM / DaLGM và các model Generative 3D mới
- Các hướng dựa trên 3DGS như **LGM** hay **DaLGM** (dù DaLGM cải thiện mạnh độ chính xác bề mặt nhờ ràng buộc tia pixel-aligned + depth/ranking supervision và cắt giảm số Gaussian thừa) vẫn đòi hỏi ảnh đa góc nhìn có pose chuẩn và tốn bước chuyển đổi `3DGS -> Instant-NGP + NeRF2Mesh`, nên không phù hợp cho pipeline MuJoCo tốc độ cao từ video đơn góc nhìn.
- Nhóm **Mesh-Native Image-to-3D (2025–2026)** xuất thẳng ra watertight mesh:
  - **SAM 3D Objects** (*Meta*, `arXiv:2511.16624`): Chịu nền rối và che khuất tốt nhất vì nhận thẳng *ảnh thực tế + mask*, dự đoán cả hình dáng lẫn bố cục. **Tuy nhiên có 3 rào cản thực tế:** (1) Ngốn **24–32+ GB VRAM**; (2) Vật quá nhỏ cỡ `40x40` px sẽ bị model tự "bịa" hình dạng; (3) Vật đóng mở như *thùng + nắp* nếu đưa chung 1 mask sẽ bị đúc thành 1 cục đặc.
  - **TRELLIS** (*Microsoft*) & **TripoSG** (*VAST AI*) & **Hunyuan3D**: Nhẹ hơn đáng kể (~10–16GB VRAM), sinh mesh rất sạch từ 1 ảnh vật tách nền rõ (lấy ở frame 0), sau đó căn kích thước khớp với point cloud của `MoGe-2` và cắt mảnh va chạm bằng **`CoACD`**.

#### Giải pháp tối ưu cho Bản V1 & Đặc trị "Vật nhỏ, mảnh/dẹt" (2.5D Extrusion + Collision Margin)
Khi đi từ đơn giản trước (và đặc biệt khi gặp các vật **nhỏ, mỏng, dẹt** như cái nắp thùng, bàn phím, thước, thẻ, linh kiện dẹt — vốn làm các model AI sinh 3D hay bị phồng biến dạng hoặc thủng lưới):
1. **Dựng khối bằng `2.5D Extruded Hull` hoặc `Oriented Box / Cylinder` (tốn 0GB VRAM, < 0.1 giây):**
   - Lấy mask 2D sạch của vật ở frame 0 (từ `SAM 2`) chiếu thẳng xuống hệ tọa độ mặt bàn $z = 0$ thông qua pointmap của `MoGe-2` $\rightarrow$ giữ được **chuẩn xác 100% biên dạng và kích thước dài $\times$ rộng thật (tính bằng mét)** dù vật nhỏ hay dẹt.
   - Đo chiều cao thực của vật so với mặt bàn $h = z_{\max} - 0$, sau đó:
     - Nếu biên dạng gần hình chữ nhật / hình tròn (hộp, bàn phím, ống nhựa, gạch): fit thẳng primitive `<geom type="box"/>` hoặc `<geom type="cylinder"/>` của MuJoCo.
     - Nếu biên dạng phức tạp hơn (cút ống chữ L, linh kiện dẹt có ngàm): đùn (extrude) đa giác biên dạng 2D lên độ cao $h$ thành khối lăng trụ kín 100%, rồi chạy **`CoACD`** tách thành vài khối lồi nhỏ.
2. **Chống lỗi xuyên thấu vật mảnh trong MuJoCo (Collision Tunneling Fix):**
   - Trong physics simulator, nếu vật quá mỏng (ví dụ nắp nhựa dày `2–3 mm`), trong 1 bước thời gian mô phỏng (`dt = 0.002s`) ngón tay ấn xuống rất dễ xuyên tọt qua mặt bên kia hoặc sinh ma trận quán tính suy biến.
   - **Quy tắc bắt buộc khi xuất XML:** Giữ nguyên độ dày thật cho phần hiển thị (`visual`), nhưng ép **độ dày va chạm tối thiểu** cho phần `collision`:
     $$h_{\text{collision}} = \max(h_{\text{measured}},\, 0.008\text{ m})$$
     (tức dày tối thiểu `8–10 mm`, kết hợp khai báo `margin` nhỏ trong MuJoCo). Cách này giúp mô phỏng cầm nắm vật mỏng ổn định tuyệt đối.

---

### 4.6. Khâu 5: Theo dõi 6DoF Object trên RGB thuần & Tối ưu Chống Xuyên Bàn

#### Đính chính quan trọng về `EasyHOI`
- Repo **`EasyHOI`** (`lym29/EasyHOI`, *CVPR 2025*) **chỉ khôi phục tương tác tay–vật cho 1 BỨC ẢNH TĨNH ĐƠN LẺ (single-image)** chứ **không có cơ chế theo dõi chuyển động (tracking) qua video**, đồng thời kéo theo rất nhiều môi trường con nặng nề (`HaMeR`, `LISA`, `InstantMesh`).
- Hơn nữa, 3 hạn chế nêu trong bài EasyHOI (*Inconsistent Coordinate Systems*, *Estimation Inaccuracies*, *Impact of Occlusions*) chính là nguyên nhân trực tiếp gây nhảy vật và xuyên bàn nếu áp từng frame rời rạc lên video (đặc biệt khi bàn tay úp lên che 70% vật nhỏ hoặc nắp hộp).
- **Cách tận dụng đúng `EasyHOI`:** **Không cài bộ code của EasyHOI**, mà chỉ **mượn ý tưởng hàm Loss tối ưu tiếp xúc** của nó để viết ~100 dòng PyTorch tinh chỉnh quỹ đạo ở bước cuối!

#### Hai phương án Track 6DoF từ Video RGB (Không cần LiDAR)
1. **Phương án V1 (Đơn giản, nhẹ, chịu được vật mảnh/nắp hộp): `SpaTrackerV2` + `Kabsch/SVD`**
   - Dùng **`SpaTrackerV2`** (~6–8GB VRAM) rải vài trăm điểm đặc trưng bên trong mask vật thể từ frame 0 và theo dõi quỹ đạo 3D của đám điểm đó xuyên suốt video (kết hợp độ sâu đã neo mặt bàn của `MoGe-2`).
   - Ở mỗi frame $t$, dùng thuật toán **Kabsch / Procrustes (SVD)** có lọc nhiễu RANSAC trên tập điểm 3D để giải ra ngay ma trận xoay $R_t \in SO(3)$ và tịnh tiến $\mathbf{p}_t \in \mathbb{R}^3$ của vật thể so với frame 0 chỉ trong vài mili-giây.
2. **Phương án V2 (Khi vật 3D xoay lật nhiều góc lớn): `FoundationPose` + Pseudo-Depth của `MoGe-2`**
   - Cấp `RGB` + `Metric Depth đã neo mặt bàn của MoGe-2` + `Intrinsics K` + `Mesh vật ở Khâu 4` vào **`FoundationPose`** (`NVlabs/FoundationPose`) để track 6DoF bằng cơ chế render-and-compare.
3. *(Ngoài luồng tham khảo)* **BundleSDF** (*CVPR 2023*): Vừa track 6DoF vừa dựng Neural SDF khi tay lật vật qua nhiều mặt, nhưng chạy tối ưu khá chậm nên chưa cần cho pipeline tốc độ cao.

#### Bước Tối ưu Hậu kỳ Chống Xuyên Bàn & Khớp Tiếp xúc (~100 dòng PyTorch, chạy ~2 giây/video)
Sau khi có quỹ đạo thô của bàn tay $\mathcal{H}_t$ và vật thể $T_t = (R_t, \mathbf{p}_t)$ trong cùng hệ tọa độ mặt bàn ($z = 0$), chạy 100–150 bước tối ưu Adam nhẹ trên phần bù dịch chuyển nhỏ $(\Delta \mathbf{p}^{\text{hand}}_t, \Delta \mathbf{p}^{\text{obj}}_t)$ với hàm mục tiêu 4 thành phần:
$$\mathcal{L} = \lambda_{\text{table}}\mathcal{L}_{\text{table}} + \lambda_{\text{pen}}\mathcal{L}_{\text{pen}} + \lambda_{\text{contact}}\mathcal{L}_{\text{contact}} + \lambda_{\text{smooth}}\mathcal{L}_{\text{smooth}}$$
- **$\mathcal{L}_{\text{table}}$ (Chống xuyên bàn tuyệt đối):** Phạt nặng mọi đỉnh mesh của bàn tay và đáy vật thể nếu tụt xuống dưới mặt bàn ($\max(0, -z_i)^2$).
- **$\mathcal{L}_{\text{pen}}$ (Chống xuyên vào lòng vật):** Dùng hàm khoảng cách có dấu (SDF giải tích siêu nhanh của khối hộp/lăng trụ) đẩy các đỉnh ngón tay bị lún vào trong thể tích vật ra ngoài bề mặt.
- **$\mathcal{L}_{\text{contact}}$ (Hút tiếp xúc khi cầm):** Trong các frame đang chạm/nhấc vật (khi vật rời khỏi $z = 0$ hoặc `EgoHOS` báo chạm), kéo các đầu ngón tay gần nhất áp sát lên bề mặt vật để vật không "bay lơ lửng" cách tay 2–3 cm.
- **$\mathcal{L}_{\text{smooth}}$ (Làm mượt gia tốc):** Phạt đạo hàm bậc hai $\|\mathbf{x}_{t+1} - 2\mathbf{x}_t + \mathbf{x}_{t-1}\|^2$ để quỹ đạo đưa vào MuJoCo không bị giật cục.

---

### 4.7. Khâu 6 (Tham khảo bối cảnh đầu ra): Robot Learning dùng dữ liệu này thế nào?
*(Tạm thời chưa thuộc phạm vi bạn phải code, nhưng nắm ý chính để thiết kế output XML/trajectory cho khớp với người làm bước sau)*:
- **Human2Sim2Robot** (*UC Berkeley*): Dùng quỹ đạo 6DoF của vật làm hàm thưởng (*object-centric reward*) và pose tay lúc sắp chạm (*pre-grasp pose*) để khởi tạo RL cho tay robot. $\rightarrow$ Cho thấy **quỹ đạo vật và thời điểm/vị trí chạm** là hai thứ quý giá nhất bạn cần xuất ra thật chuẩn!
- **VideoMimic** (*UC Berkeley*) & **C2Dex / VideoManip / DexMV**: Chuyển khớp tay người (MANO) sang tay robot (retargeting) và dùng **bộ điều khiển lực (PD controller / RL)** trong MuJoCo để kiểm chứng xem cú cầm nắm có giữ được vật dưới trọng lực thật hay không (*physics auditing*).

---

## 5. Tổng kết Kiến trúc Chốt: Pipeline Khả dĩ nhất (Bản V1) & Lộ trình Nâng cấp (Bản V2)

### 5.1. Tóm tắt siêu ngắn gọn chức năng 6 Khâu (1 dòng / khâu)
1. **Khâu 1 — Masking 2D (`EgoHOS + SAM 2`):** Tìm đúng **vật bị tay chạm** rồi cắt **mask 2D của tay + vật đó** suốt cả video (bao gồm cả lùi về frame 0 lúc vật chưa bị tay che).
2. **Khâu 2 — Không gian 3D & Mặt bàn (`MoGe-2 + RANSAC`):** Khôi phục **độ sâu đơn vị mét** từ RGB và cố định **mặt phẳng bàn nằm phẳng tại $z = 0$** suốt video.
3. **Khâu 3 — Chuyển động Bàn tay 4D (`HaWoR`, dự phòng `WiLoR`):** Tái tạo & track mượt **quỹ đạo mesh/khớp 3D của 2 bàn tay** suốt video (tự điền frame khuất), rồi quy về hệ tọa độ mặt bàn của Khâu 2.
4. **Khâu 4 — Đúc khối 3D cho Vật (`2.5D Extrude / Box + CoACD`):** Từ mask vật sạch ở frame 0 + độ sâu Khâu 2, tạo ra **khối 3D đặc của vật** đúng kích thước thật (ép độ dày va chạm $\ge 8\text{ mm}$ cho vật mảnh).
5. **Khâu 5 — Track chuyển động Vật & Khử xuyên (`SpaTrackerV2 + PyTorch Opt`):** Theo dõi **quỹ đạo xoay/dịch (6DoF)** của khối vật suốt video, rồi tối ưu nhẹ (~2s) cả tay lẫn vật để **khớp điểm chạm và không xuyên bàn/vật**.
6. **Khâu 6 — Xuất Sim & Lọc rác (`MuJoCo XML + Auto-Filter`):** Đóng gói mặt bàn + khối vật + quỹ đạo tay/vật thành file **`.xml` chạy trong MuJoCo**, tự động loại bỏ các video tái tạo lỗi.

### 5.2. Sơ đồ Pipeline Bản V1 (Chạy nối tiếp từng Stage trên GPU 16GB / Kaggle T4)

> [!IMPORTANT]
> **Nguyên tắc thực thi không lo thiếu VRAM & không xung đột thư viện:** Chạy pipeline theo từng script/notebook tách rời nối tiếp nhau trên cả lô video, nén kết quả trung gian của mỗi video thành 1 file `.npz` rồi giải phóng sạch GPU trước khi sang Stage kế tiếp. Đỉnh VRAM toàn hệ thống nằm gọn trong **10–14 GB** (chạy thoải mái trên 1 GPU Tesla T4 16GB).

```mermaid
flowchart TD
    IN["Lô Video RGB Egocentric (.mp4)"] --> ST1["Stage 1: Active Object & Hand Mask\nEgoHOS (env riêng) -> SAM 2 (track xuôi & ngược về frame 0)\nPeak VRAM: ~4 GB"]
    ST1 --> ST2["Stage 2: Metric 3D & Cố định Mặt bàn\nMoGe-2 (Metric Pointmap + K) + RANSAC z=0 + Neo mặt bàn tĩnh\nPeak VRAM: ~4 GB"]
    ST2 --> ST3["Stage 3: 4D Hand Motion Tracking\nHaWoR (dự phòng WiLoR) -> Quy về hệ tọa độ mặt bàn Stage 2\nPeak VRAM: ~10-14 GB"]
    ST1 --> ST4["Stage 4: Dựng Asset Vật thể (Frame 0 sạch)\n2.5D Extruded Hull / Box / Cylinder + CoACD + Ép độ dày >= 8mm\nPeak VRAM: 0 GB (CPU)"]
    ST2 --> ST4
    ST4 --> ST5["Stage 5: Track 6DoF Vật & Tối ưu Chống xuyên\nSpaTrackerV2 + Kabsch/SVD -> PyTorch Hand-Object-Table Opt (~2s)\nPeak VRAM: ~6-8 GB"]
    ST3 --> ST5
    ST5 --> ST6["Stage 6: Xuất MuJoCo (.xml + .npy) & Auto-Filter\nLoại tự động ~15-20% clip lỗi + Render preview bằng EGL"]
```

### 5.3. Bộ tiêu chí "Auto-Filter" ở Stage 6 (Đảm bảo chất lượng đầu ra hàng loạt)
Một video sau khi chạy xong Stage 5 sẽ tự động bị đánh cờ **REJECT (loại bỏ)** nếu vi phạm 1 trong 3 điều kiện đơn giản sau:
1. **Nhảy vị trí phi vật lý:** Tốc độ dịch chuyển của tâm vật thể vượt quá ngưỡng thực tế (ví dụ $> 15\text{ cm}$ giữa 2 frame liên tiếp ở 30 FPS).
2. **Nhấc vật "bằng niềm tin" (Floating Object):** Khi vật thể được nhấc cao hơn mặt bàn ($z_{\text{obj}} > 2\text{ cm}$) mà khoảng cách ngắn nhất từ cả 2 bàn tay tới bề mặt vật vẫn lớn hơn $4\text{--}5\text{ cm}$ (dấu hiệu mất dấu tay, ví dụ ca găng tay đen bị fail).
3. **Mất mask vật quá sớm:** Diện tích mask vật ở frame khởi tạo quá bé ($< 100$ pixel) hoặc không tìm thấy mặt phẳng bàn hợp lệ từ RANSAC.

### 5.4. Bảng Nâng cấp / Thay thế Plug-and-Play (Bản V1 $\leftrightarrow$ Bản V2)

| Khi chạy thực tế gặp tình huống này... | Mắt xích thay thế / nâng cấp | Chi phí đánh đổi |
| :--- | :--- | :--- |
| Khâu build `DROID-SLAM` của `HaWoR` gặp lỗi môi trường cần chạy thông pipeline gấp | Đổi tạm Stage 3: `HaWoR` $\rightarrow$ **`WiLoR`** (+ nối ID bằng `SAM 2` & lọc mượt) | Cài 1 phút, VRAM giảm còn ~4GB, nhưng kém hơn `HaWoR` ở những đoạn tay khuất lâu. |
| Nhiều vật cao có hốc lõm ngang/tay cầm phức tạp (cốc có quai, bình xịt) không đùn `2.5D` được | Thêm vào Stage 4: **`TRELLIS`** + **`CoACD`** *(hoặc thuê GPU $\ge 24\text{--}32\text{GB}$ chạy **`SAM 3D Objects`**)* | VRAM Stage 4 tăng lên ~12–16GB (`TRELLIS`) hoặc 24–32GB (`SAM 3D`), thêm ~5–10s/vật. |
| Vật thể bị xoay lật 180 độ nhiều vòng khiến điểm bám của `SpaTrackerV2` bị trượt | Thay Stage 5: `SpaTrackerV2` $\rightarrow$ **`FoundationPose`** (cấp depth đã neo của `MoGe-2`) | Cần compile CUDA extension của FoundationPose và cần mesh vật tương đối khớp. |
| Ánh sáng chói/bóng đổ làm depth `MoGe-2` vẫn hơi rung ở vùng không phải mặt bàn | Thay Stage 2: `MoGe-2` $\rightarrow$ **`Video-Depth-Anything` (Metric)** | VRAM Stage 2 tăng từ ~4GB lên ~6–8GB. |

---

## 6. Kiến trúc Triển khai Thực chiến: VS Code $\rightarrow$ GitHub $\rightarrow$ Kaggle (`2x Tesla T4`)

Toàn bộ pipeline chạy rất vừa vặn trên quota miễn phí của **Kaggle (`2x Tesla T4`, mỗi GPU 16GB VRAM)**. Để code luôn sạch (không viết code logic trực tiếp trên web Kaggle) và không bao giờ dính xung đột thư viện, áp dụng quy trình sau:

### 6.1. Chia thành 4 Kaggle Notebooks mỏng (Cô lập hoàn toàn xung đột môi trường)
1. **Notebook 1 — `EgoHOS` (Env cũ):** Cài `Miniconda` vào `/tmp/miniconda` (Python 3.8 + PyTorch 1.12 + prebuilt `mmcv-full==1.6.0` mất ~2 phút) để không đụng PyTorch 2.x/CUDA 12 mặc định của Kaggle.
2. **Notebook 2 — `SAM 2` + `MoGe-2` + `RANSAC`:** Dùng thẳng môi trường PyTorch 2.x mặc định của Kaggle. Chạy xong model nào gọi `del model; torch.cuda.empty_cache()` rồi chạy model tiếp.
3. **Notebook 3 — `HaWoR` (4D Hand Tracking):** Tách riêng để chứa phần C++/CUDA của `DROID-SLAM` (`lietorch`, `droid_backends`).
   - *Mẹo tiết kiệm 10 phút mỗi phiên:* Ở lần chạy đầu tiên compile xong, xuất các file `.whl` đã build ra thành 1 Kaggle Dataset (`hawor-wheels`). Từ lần sau chỉ cần `pip install /kaggle/input/hawor-wheels/*.whl` mất đúng **5 giây**!
4. **Notebook 4 — `2.5D Asset/CoACD` + `SpaTrackerV2` + `PyTorch Opt` + `MuJoCo Export`:** Dựng khối va chạm, track 6DoF vật, tối ưu chống xuyên bàn, lọc Auto-Filter và xuất `.xml` + `.npy`.

*(Mẹo tăng tốc gấp đôi trên Kaggle: khi chọn accelerator `GPU T4 x2`, chia danh sách video làm 2 nửa chạy song song 2 tiến trình trên `cuda:0` và `cuda:1`).*

### 6.2. Truyền dữ liệu & Quản lý Checkpoints trên Kaggle
- **Notebook Output Chaining:** Không cần tải dữ liệu trung gian về máy tính — dùng nút **Add Input $\rightarrow$ Notebook Outputs** để nối thẳng `/kaggle/working/` của Notebook trước vào `/kaggle/input/...` của Notebook sau.
- **Tránh bẫy quá tải số file của Kaggle:** Không xuất hàng chục nghìn ảnh `.png` rời rạc ra `/kaggle/working/` (sẽ làm Kaggle treo lúc đóng gói). Gom toàn bộ mask / pointmap / pose của mỗi video vào **1 file nén `.npz` duy nhất cho mỗi video**.
- **Gated Checkpoints (`MANO`):** Tải `MANO_LEFT.pkl` và `MANO_RIGHT.pkl` về máy 1 lần, đẩy lên thành **Private Kaggle Dataset** (`mano-models`) và gắn vào Notebook 3.
- **Chạy MuJoCo không màn hình (Headless):** Trên Kaggle đặt `os.environ["MUJOCO_GL"] = "egl"` để render ngầm ra video `.mp4` kiểm tra kết quả ngay trên notebook; tải gói `.xml` + `.npy` (chỉ vài trăm KB) về máy Windows mở `python -m mujoco.viewer` để xoay xem 3D trực tiếp.

### 6.3. Cấu trúc Repo trên VS Code (Giữ Notebook chỉ dài 2 cell)
```text
real2sim-lite/
├── configs/
├── src/
│   ├── stage1_egohos.py          # Chạy ở Notebook 1
│   ├── stage2_sam2_moge.py       # Chạy ở Notebook 2 (Mask + Metric Table z=0)
│   ├── stage3_hawor_align.py     # Chạy ở Notebook 3 (HaWoR + căn về mặt bàn Stage 2)
│   ├── stage4_asset_track_opt.py # Chạy ở Notebook 4 (2.5D/CoACD + SpaTrackerV2 + Opt)
│   └── stage5_mujoco_export.py   # Chạy ở Notebook 4 (MJCF XML + Auto-Filter + EGL mp4)
└── scripts/
    ├── setup_nb1_egohos.sh
    ├── setup_nb2_geom.sh
    ├── setup_nb3_hawor.sh
    └── setup_nb4_track_sim.sh
```
Mỗi khi sửa code trên VS Code chỉ cần `git push`, sang Kaggle bấm chạy lại đúng 1 dòng `!cd real2sim-lite && git pull && python -m src.stage...` (mất 1 giây cập nhật code, không cần cài lại môi trường).

---

## 7. Lộ trình Đọc Paper & Bắt tay Thử nghiệm Ngay

### Thứ tự đọc Paper ngắn gọn (Tập trung đúng thứ sẽ dùng)
1. **Hiểu bài toán & hàm tối ưu chống xuyên (Đọc trước tiên):** **Human2Sim2Robot** (hiểu đầu ra cần gì cho robot) $\rightarrow$ **EasyHOI** (đọc kỹ mục *Prior-guided Optimization* để lấy công thức Loss tiếp xúc & chống xuyên).
2. **Hiểu bộ lõi Bản V1:** **MoGe / MoGe-2** (hiểu Metric Pointmap & Intrinsics) $\rightarrow$ **HaWoR** (hiểu tách 4D hand motion & camera-space vs world-space) $\rightarrow$ **EgoHOS** & **SpaTrackerV2**.
3. **Đọc dự phòng / nâng cấp (khi cần):** **WiLoR**, **FoundationPose**, **TRELLIS / SAM 3D**, **CoACD**.

### 3 Bước code thử nghiệm đầu tiên (Trước hoặc ngay khi nhận pipeline từ Mentor)
1. **Bước 1 (Làm chủ MuJoCo & Vật mảnh trên máy local — 1 ngày):** Cài `pip install mujoco` ngay trên VS Code máy cá nhân, tự viết 1 file `.xml` đặt mặt bàn `plane` ($z=0$), 1 cái hộp/tấm mỏng `box` (độ dày va chạm `8mm`, có `<freejoint/>`) và điều khiển 1 khối chạm đẩy/nhấc nó lên mà không xuyên mặt bàn.
2. **Bước 2 (Kiểm chứng khung không gian 3D trên Kaggle với 1 video 10s — 2–3 ngày):** Dựng Notebook 2 (`MoGe-2 + RANSAC` cố định mặt bàn $z=0`) và Notebook 3 (`HaWoR` quy về hệ tọa độ mặt bàn), tải file `.npz` về vẽ chung mặt bàn + khối `box`/`2.5D` của vật + bàn tay lên **Viser** hoặc **Open3D**. Hễ tay chạm bàn không bị chìm xuống dưới mặt phẳng $z=0$ là nút thắt lớn nhất đã thông.
3. **Bước 3 (Ghép Tracking & Xuất XML — 2–3 ngày):** Cắm `EgoHOS + SAM 2` và `SpaTrackerV2 + Kabsch` + 100 dòng tối ưu PyTorch để xuất tự động ra file `.xml` + quỹ đạo `.npy` mở trực tiếp trong `mujoco.viewer`.
