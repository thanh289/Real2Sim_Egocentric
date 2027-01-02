# P6.5 · Khôi phục phần khuất của vật trên Kaggle T4

## Quyết định đề xuất

Chạy **TripoSR** trước để có mốc so sánh nhẹ. Thử **TripoSG** trên cùng ảnh và cùng ngân sách nếu cần hình học tốt hơn. Với vật cứng bị tay che nhiều, thử **ForeHOI** riêng sau khi đo bộ nhớ của nhánh dựng vật. Giữ nguyên kết quả NB2d khi không đủ bằng chứng để thay thế. Đây là kế hoạch đánh giá, chưa có số đo T4 cho dữ liệu của dự án.

### Phần nào thực sự quan sát được?

- **Thấy ở frame khác.** Trước khi sinh hình, dùng các phép căn chỉnh đáng tin cậy của NB2c để chiếu điểm quan sát từ frame khác về hệ local. Loại pixel tay, chỗ tranh chấp giữa các vật và điểm mâu thuẫn với depth ở góc nhìn thấy vật. Phần được che trong frame tham chiếu có thể nằm ngoài mask nhìn thấy của frame đó. Cần lưu riêng bằng chứng này, vì phép lọc theo mask tham chiếu của NB2d sẽ loại nó.
- **Bị che suốt clip.** Nhiều hình dạng có thể cho cùng ảnh quan sát. Dùng model để đề xuất hình học, giữ nhãn vùng suy đoán. Ví dụ với một đế dài bị cẳng tay che ngang, nếu hai phía đồng phẳng, cạnh ngoài thẳng hàng, cùng chuyển động cứng qua nhiều frame và khoảng trống trùng mask tay, có thể thử nối theo mặt phẳng cục bộ. Phải bác bỏ nếu có frame cho thấy khoảng trống là thật hoặc hai phần chuyển động độc lập. Không cần biết tên vật. Mô hình không thể xác định chính xác phím nào đã tháo nếu không frame nào cho thấy nó.
- **Vật độc lập bị bỏ sót.** Hoàn thiện đế không tự tạo ra track, pose và ID cho một chi tiết rời. Vấn đề đó cần quay về detection và tracking. Với đồ chứa, suy đoán hình dạng bên dưới đồ ăn là một bài toán riêng. Không ép bề mặt thức ăn thành đáy vật chứa.

## Có thể dựng tay và vật rồi lấy riêng vật không?

Có. [HOLD](https://github.com/zc-alexfan/hold) học hình học tay và vật từ video đơn mắt mà không cần mẫu vật quét sẵn. [Hướng dẫn chạy](https://github.com/zc-alexfan/hold/blob/master/docs/usage.md) cho thấy nhiều giai đoạn tối ưu theo từng chuỗi. Hướng này đáng dùng làm đối chứng trên một số video có chuyển động tương đối đủ lớn. Với clip rất ngắn và vật gần như đứng yên, ước lượng tay giúp xác định vùng che và ràng buộc tiếp xúc, nhưng không bổ sung trực tiếp góc nhìn mặt khuất. Chi phí tối ưu từng chuỗi cũng bất lợi cho batch lớn.

**ForeHOI gần hơn với đầu ra cần lấy.** [Bài báo CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_ForeHOI_Feed-forward_3D_Object_Reconstruction_from_Daily_Hand-Object_Interaction_Videos_CVPR_2026_paper.pdf) phối hợp dự đoán mask đầy đủ của vật và khôi phục hình dạng 3D từ nhiều frame. [Mã demo](https://github.com/Tao-11-chen/ForeHOI/blob/main/app_forehoi_sam3d.py) nhận RGB, mask vật và mask tay trong hàm `reconstruct`, trả mesh vật riêng. Có thể thử chuyển thẳng dữ liệu NB0, NB2 và NB2b vào hàm này. Bỏ giao diện bấm điểm, SAM2, Depth Anything 3 và FoundationPose trong tiến trình dựng hình nếu tách được các phụ thuộc. Không cần ước lượng MANO chỉ để chạy thử nhánh này.

Ưu tiên thử ForeHOI khi **tay cầm vật và vật đổi góc nhìn rõ**. Với một vật lớn ở nền bị cánh tay lướt qua, ưu tiên bằng chứng đa khung hình và kiểm tra hai mảnh có cùng vật hay không. Không đưa tất cả vật trong một clip vào một lần suy luận. Giữ từng ID và vai trò `interaction_support`.

## Các lựa chọn theo ngân sách một GPU

[NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) có 16 GB GDDR6, kiến trúc Turing. Đo bộ nhớ thực khả dụng đầu phiên. Hai T4 phù hợp để chia clip cho hai worker độc lập. Không tính tổng VRAM làm ngân sách cho một model. [FlashAttention-2](https://github.com/Dao-AILab/flash-attention#nvidia-cuda-support) có giới hạn kiến trúc, cần kiểm tra backend riêng cho Turing. Ưu tiên FP16 nếu model hỗ trợ.

| Phương án | Bằng chứng và giới hạn | Cách dùng đề xuất |
|---|---|---|
| [TripoSR](https://github.com/VAST-AI-Research/TripoSR) | Tác giả công bố khoảng 6 GB cho một ảnh mặc định. Có [lượt chạy Kaggle T4 x2 công khai](https://www.kaggle.com/code/rkuo2000/triposr). [Phụ thuộc](https://github.com/VAST-AI-Research/TripoSR/blob/main/requirements.txt) có torchmcubes. | Mốc đầu tiên cho ảnh khá trọn vật. Chuẩn bị sẵn ảnh nền xám, giữ tỉ lệ. Thử [CLI](https://github.com/VAST-AI-Research/TripoSR/blob/main/run.py) với `--no-remove-bg --chunk-size 4096 --mc-resolution 256`. Không giả định model hiểu lỗ do tay che. |
| [TripoSG](https://github.com/VAST-AI-Research/TripoSG) | Yêu cầu công bố tối thiểu 8 GB, chưa phải peak đo tại Kaggle. [Demo](https://github.com/VAST-AI-Research/TripoSG/blob/main/scripts/inference_triposg.py) dùng FP16, vẫn nạp model tách nền. | Tạo runner chỉ nạp pipeline hình học, dùng [alpha có sẵn](https://github.com/VAST-AI-Research/TripoSG/blob/main/scripts/image_process.py) đã kiểm tra, tránh nạp thêm RMBG. Bắt đầu với [decoder mặc định](https://github.com/VAST-AI-Research/TripoSG/blob/main/triposg/pipelines/pipeline_triposg.py) và batch 1. |
| [ForeHOI](https://github.com/Tao-11-chen/ForeHOI) | Đã có code và [checkpoint](https://huggingface.co/YuantaoChen/ForeHOI/tree/main/checkpoints). Dung lượng tải không cho biết VRAM đỉnh. Chưa xác nhận phù hợp 16 GB. | Thử riêng nhánh mesh trên một GPU. Chỉ giữ stage cần thiết trên GPU nếu API cho phép. Đo trước khi chạy nhiều clip. |
| [Amodal3R](https://github.com/Sm0kyWu/Amodal3R) | Hỗ trợ một hoặc nhiều ảnh với mask ba vùng, phân biệt nền, vật nhìn thấy và vùng bị che. Nhiều phụ thuộc CUDA. [Mã inference](https://github.com/Sm0kyWu/Amodal3R/blob/main/inference.py) có lựa chọn xFormers. | Đối chứng cho vật bị che bởi tay hoặc vật khác. Chỉ gán vùng che có bằng chứng, không gán toàn bộ bàn tay. Cần kiểm tra cài đặt và bộ nhớ T4. |
| [Hunyuan3D 2.0](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) | Repo nêu 6 GB cho shape, 16 GB cả texture. Có bản mini 0,6B. | Dự phòng cho hình học từ ảnh, thử shape riêng. Không áp số đo của bản chuẩn cho mini. |
| [ActionMesh](https://github.com/facebookresearch/actionmesh) | Tác giả công bố chế độ `--low_ram` 12 GB trên T4, nhận 16–31 frame và hỗ trợ mask alpha. | Nhánh nghiên cứu vật biến dạng sau này. Mesh động chưa cung cấp mô hình vật lý vải. |
| [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md) | Cấu hình chính thức yêu cầu tối thiểu 32 GB VRAM. | Chưa chọn cho một T4. |

## Thử nghiệm quyết định việc tích hợp

1. **Chia nhóm theo bằng chứng.** Tách vật cứng ít che, vật tay cầm có góc nhìn thay đổi, vật tĩnh bị che, vật rỗng và vật mảnh. Để riêng vật biến dạng, chất lỏng và hạt. Chọn thêm các clip chưa dùng điều chỉnh thuật toán. Ghi cả ca thiếu mask để tránh đánh giá quá lạc quan.
2. **Gắn dữ liệu theo ID.** Dùng RGB gốc NB0, mask tay NB2, mask vật đã kiểm tra NB2b, camera và điểm NB2c, kết quả NB2d. Kiểm tra video, SHA, ID và `orig_frame_indices`. `ref_masks_packed` chỉ có silhouette tham chiếu hợp lệ về depth. Ảnh diagnostics và PLY không đủ để thử đa khung hình.
3. **Tạo đối chứng.** So NB2d, hợp nhất bổ sung từ góc thật, TripoSR và TripoSG trên cùng vật. Chạy ForeHOI khi có đủ góc và qua thử nghiệm T4. Giữ riêng một số frame để đánh giá. Khi so định lượng phải dựng lại cả đối chứng mà không dùng frame giữ riêng để chọn góc, ghép hoặc căn chỉnh. Với vật tĩnh có thể che giả một phần vật nhìn thấy để đánh giá riêng khả năng phục hồi.
4. **Căn về mét.** Ước lượng quay, tịnh tiến và một hệ số scale chung bằng điểm nhìn thấy. Đánh giá silhouette ngoài vùng tay che, sai số depth, mức chiếm sai vùng trống và độ sâu lòng vật. Kiểm tra xuyên tay chỉ khi có pose tay 3D tin cậy. Không dùng sai số tự khớp trên cùng ảnh để kết luận đúng mặt sau. Nếu mơ hồ thì giữ NB2d và đánh dấu không đủ dữ liệu.
5. **Đo chi phí.** Nạp một model, một vật mỗi lần, warm-up rồi đo riêng thời gian load và suy luận. Ghi GPU, CUDA, phiên bản, seed, peak allocated/reserved, bộ nhớ thiết bị, lỗi cài đặt và OOM theo nhóm. Thử một T4 trước khi nhân đôi worker. Không tải model nặng vào cùng tiến trình MoGe-2.
6. **Quyết định.** Chỉ thay visual khi giữ được bề mặt có quan sát và có lợi trên góc giữ riêng hoặc vùng che giả. Không tự thay collision. Kiểm chứng hình học va chạm, lòng rỗng và tiếp xúc bằng thử nghiệm độc lập trước khi đánh dấu dùng được cho simulation.
