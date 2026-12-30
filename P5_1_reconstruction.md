# Chọn model dựng vật thể cho P5.1 trên Kaggle 2 × T4

## Quyết định đề xuất

Chạy thử **TripoSR** trước với quả khế và hai quả ớt. Mục tiêu đầu tiên là cải thiện hình dáng quan sát được trong MuJoCo mà vẫn giữ kết quả tiếp xúc của P5.0. Dùng cam làm mẫu đối chứng gần hình cầu. Giữ hộp hở gồm đáy và bốn thành để kiểm tra xem mesh sinh ra có vô tình lấp lòng hộp. Nếu cần ưu tiên texture UV ngay, thử thêm **Stable Fast 3D** khi có quyền tải trọng số.

Đây là lựa chọn theo thông số công bố, độ phức tạp tích hợp và dữ liệu hiện có. Chưa benchmark các model này trên T4 hoặc ảnh của năm clip. Mức VRAM bên dưới thuộc các cấu hình tham khảo khác nhau, không dùng để suy ra tốc độ hay độ chính xác tương đối.

## So sánh trên mỗi GPU

| Model | Bộ nhớ tham khảo | Nhận xét cho pipeline |
|---|---|---|
| [TripoSR](https://github.com/VAST-AI-Research/TripoSR) | ~6 GB/ảnh mặc định | MIT, có màu theo đỉnh và tùy chọn bake texture. Kiểm tra trước khả năng cài torchmcubes trên Python và CUDA của phiên Kaggle. |
| [Stable Fast 3D](https://github.com/Stability-AI/stable-fast-3d) | ~6 GB/ảnh mặc định | Xuất GLB có UV, có bước tách ánh sáng. Cần quyền [Hugging Face](https://huggingface.co/stabilityai/stable-fast-3d), biên dịch texture baker và kiểm tra kiểu số. [run.py](https://github.com/Stability-AI/stable-fast-3d/blob/main/run.py) dùng BF16 trên CUDA. |
| [SPAR3D](https://github.com/Stability-AI/stable-point-aware-3d) | ~10,5 GB mặc định hoặc ~7 GB khi bật low VRAM theo [tham số chạy](https://github.com/Stability-AI/stable-point-aware-3d/blob/main/run.py) | Có thể thử khi mặt khuất của vật là điểm yếu. Cần quyền tải model và kiểm tra BF16. Chưa giả định point cloud MoGe có thể dùng trực tiếp. |
| [Hunyuan3D 2.0](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) | 6 GB hình học, 16 GB cả texture | Phương án đối chứng cho hình học. Có low VRAM và bản mini, phải đo riêng. |
| [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) | 10 GB hình học, 21 GB texture, 29 GB đầy đủ | Có thể thử riêng hình học. Bản đầy đủ vượt ngân sách một T4 theo cấu hình chuẩn. |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | Tối thiểu 24 GB | Chưa ưu tiên trên cấu hình này. |
| [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md) | Tối thiểu 32 GB | Đầu vào ảnh và mask phù hợp nhưng yêu cầu bộ nhớ cao. |

## Cách triển khai thử nghiệm

1. Theo log cũ, mỗi T4 có 14,56 GiB. Dùng hai worker độc lập, mỗi worker nhận các clip khác nhau và mỗi lần chỉ dựng một vật. Tách bước dựng mesh khỏi tiến trình SpaTracker để không giữ cả hai model trên cùng GPU. Dùng thư mục cache theo clip, frame, mask, model, phiên bản và cấu hình. Chỉ nạp lại kết quả khi dữ liệu khớp.
2. Dùng một bước riêng trước NB4, đọc RGB gốc theo cùng frame index với NB2. Chọn 1–3 frame có mask đầy đủ, ít che tay, không chạm biên và có depth hợp lệ. Xử lý riêng từng ảnh. Tách foreground bằng mask NB2, đệm nền xám, giữ đúng tỉ lệ và đặt vật ở giữa. Không xóa cả phần vật bị tay che rồi coi lỗ hổng là hình dáng thật.
3. Theo [CLI TripoSR](https://github.com/VAST-AI-Research/TripoSR/blob/main/run.py), thử `--no-remove-bg --chunk-size 4096 --mc-resolution 256` trên ảnh đã chuẩn hóa. Đây là cấu hình đề xuất, chưa đo. Nếu thiếu VRAM, giảm chunk trước. Thử bake texture sau khi đã kiểm chứng geometry. Tách môi trường vì [TripoSR](https://github.com/VAST-AI-Research/TripoSR/blob/main/requirements.txt) và [SF3D](https://github.com/Stability-AI/stable-fast-3d/blob/main/requirements.txt) ghim các phiên bản khác nhau. Kiểm tra CUDA extension, quyền tải trọng số và chạy thử một ảnh trước khi chạy batch.
4. Căn chỉnh mesh sinh ra theo mét bằng phép quay, tịnh tiến và một hệ số tỉ lệ chung. Khởi tạo từ OBB, thử các trục tương đương, so với point cloud MoGe phần nhìn thấy và silhouette của các frame khác. Tránh ép khớp với nhiễu depth hoặc dùng mask ở vùng tay che. Giữ nguyên hệ trục object local của quỹ đạo.
5. Ban đầu chỉ thay visual mesh. Stage 5 hiện dùng màu RGBA và OBJ. Muốn hiện texture phải xuất UV, ảnh texture và khai báo material trong MJCF. Đặt mass của visual bằng 0 nếu suy ra quán tính từ collision. Bảo toàn collision geometry P5.0, nhất là lòng hộp. Chỉ thử collision mesh mới trong lượt riêng, kiểm tra độ kín, tâm khối lượng và độ lệch bề mặt ở vùng tay chạm.
6. So sánh trên cùng tracker, camera, frame và seed. Ghi peak allocated/reserved trên từng GPU, thời gian sau warm-up, IoU silhouette ở các frame không dùng để dựng, sai số depth bề mặt nhìn thấy, p95 gap, xuyên vật đến task_end, độ trôi khi thả tĩnh và động, cùng tỷ lệ chấp nhận. Giữ fallback P5.0 nếu hình học không khớp hoặc tạo tiếp xúc giả. Thử thêm vật chưa dùng để chỉnh thuật toán trước khi chọn model mặc định.

## Chạy lại baseline P5.0

Dùng NB4 từ cell setup, giữ nguyên các output NB2/NB3. Để so sánh, chạy Stage 4 hai lượt với `--tracker_backend flow_moge` và `--tracker_backend spatracker_v2`. Dùng thư mục riêng cho cả Stage 4 và Stage 5, giữ hai shard mỗi lượt. Đối chiếu `requested_tracker`, `tracker` và `spa_attempts` trong quality_report.json. Chỉ tính một lượt SpaTracker thành công khi tracker thực tế là spatracker_v2.

Các trường `motion.left` và `motion.right` ghi riêng `task` và `release`. `peak_frame` là frame kết thúc bước dịch chuyển lớn nhất. `peak_joint` xác định khớp. Tốc độ, gia tốc và jerk dùng hệ tọa độ thế giới, bỏ qua khoảng thiếu phát hiện. Đây là chỉ số chẩn đoán, không tự sửa pose hay quyết định loại clip.
