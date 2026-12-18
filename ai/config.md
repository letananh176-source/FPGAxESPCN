# Hướng dẫn cấu hình ESPCN ×2

Các lệnh `make` mặc định đọc `ai/config.toml`. Từ thư mục gốc dự án, dùng `CONFIG` để chạy lại một cấu hình đã lưu. [Mở file cấu hình](config.toml).

```sh
make train
cp -n ai/config.toml ai/version1.toml
make train CONFIG=ai/version1.toml
```

Đặt bản sao trong `ai/` để các đường dẫn tương đối tiếp tục trỏ đúng chỗ. Ví dụ, `"checkpoints/best.pth"` trỏ đến `ai/checkpoints/best.pth` vì file TOML nằm trong `ai/`.

## Huấn luyện

Các thông số dưới đây nằm trong `[train]`.

| Thông số | Khi tăng | Khi giảm |
|---|---|---|
| `max_images` | Dùng thêm ảnh gốc mỗi epoch, đến giới hạn của tập ảnh đã lọc. | Chạy thử nhanh hơn trên ít ảnh gốc hơn. |
| `patches_per_image` | Lấy thêm vùng cắt ngẫu nhiên từ mỗi ảnh, kéo dài mỗi epoch. | Lấy ít vùng hơn, giúp chạy mỗi epoch nhanh hơn. Tối thiểu là `1`. |
| `patch_size` | Mỗi vùng HR chứa nhiều ngữ cảnh hơn, tốn thêm bộ nhớ và tính toán. | Mỗi vùng nhẹ hơn nhưng chứa ít ngữ cảnh hơn. Dùng số chẵn từ `2` trở lên và vừa với tất cả ảnh train. |
| `epochs` | Mô hình có thêm thời gian học, đồng thời tăng thời gian chạy và khả năng quá khớp. | Hoàn thành sớm hơn, nhưng mô hình có thể chưa học đủ. Khi train tiếp, giá trị này tính cả các epoch đã chạy. |
| `batch_size` | Mỗi lần cập nhật dùng nhiều cặp LR–HR hơn. Gradient thường ít dao động hơn, tốn thêm RAM/VRAM và có ít lần cập nhật hơn mỗi epoch. | Tiết kiệm RAM/VRAM và có nhiều lần cập nhật hơn mỗi epoch. Gradient thường dao động hơn. |
| `learning_rate` | Cập nhật trọng số mạnh hơn. Giá trị quá lớn có thể làm loss dao động hoặc mất ổn định. | Cập nhật từng bước nhỏ hơn. Giá trị quá nhỏ có thể khiến mô hình học chậm. |
| `scheduler_milestones` | Mốc lớn hơn giữ tốc độ học hiện tại lâu hơn trước khi giảm. | Mốc nhỏ hơn giảm tốc độ học sớm hơn. |
| `scheduler_gamma` | Hệ số càng gần `1` thì tốc độ học giảm càng ít tại mỗi mốc. | Hệ số càng gần `0` thì tốc độ học giảm càng mạnh. |

Giá trị `max_images = 0` dùng toàn bộ ảnh khớp bộ lọc. `patch_size = 64` tạo một vùng HR 64×64 pixel và vùng LR 32×32 pixel. Với **160 cặp LR–HR mỗi epoch**, `batch_size = 8`, `16` và `32` lần lượt cho **20**, **10** và **5** lần cập nhật.

`scheduler_milestones = [10, 15]` giảm tốc độ học sau epoch 10 và 15. Dùng các mốc nguyên dương theo thứ tự tăng dần, hoặc dùng `[]` để giữ tốc độ học cố định. `scheduler_gamma` phải nằm giữa `0` và `1`. Giá trị `0.1` giữ lại 10% tốc độ học hiện tại sau mỗi mốc.

| Trường | Cách dùng |
|---|---|
| `images_dir`, `image_pattern` | Chọn thư mục ảnh HR và mẫu tên file, ví dụ `"*.png"`. |
| `seed` | Chọn chuỗi ngẫu nhiên cho khởi tạo, xáo ảnh, lấy vùng cắt và tạo LR bằng BSRGAN. |
| `device` | Chọn `"auto"` để tự chọn thiết bị, `"cpu"` để dùng CPU, `"mps"` trên Mac hỗ trợ MPS hoặc `"cuda"` trên máy hỗ trợ CUDA. |
| `output_dir` | Chọn thư mục lưu `best.pth`, `last.pth` và `metrics.csv`. |
| `init_weights` | Nạp trọng số có sẵn để bắt đầu một lượt train mới với Adam mới. |
| `resume_from` | Dùng `last.pth` để train tiếp với trạng thái Adam, tốc độ học, lịch giảm tốc độ học và seed đã lưu. |

Để train từ đầu, đặt cả `init_weights` và `resume_from` thành `""`. Khi nạp checkpoint, điền một trong hai trường.

Đặt `loss = "l1"` để tối ưu sai số tuyệt đối trung bình trên Y. Mặc định `loss = "mse"` tối ưu sai số bình phương trung bình. Trong `metrics.csv`, mỗi epoch ghi vào cột tương ứng `train_l1` hoặc `train_mse`. Khi resume, các epoch mới dùng loss và chế độ tạo LR trong TOML.

### Chọn cách tạo ảnh LR

Đặt `lr_degradation` trong `[train]`, rồi chạy `make train` hoặc `make train CONFIG=ai/ten_cau_hinh.toml`.

| Giá trị | Cách tạo cặp LR–HR |
|---|---|
| `"mixed"` | Chọn ngẫu nhiên cho từng patch. `bsrgan_probability = 0.3` (mặc định) cho xác suất 30% BSRGAN và 70% bicubic. Giá trị hợp lệ từ 0 đến 1. |
| `"bicubic"` | Thu nhỏ patch kênh Y bằng bicubic. Đây là mặc định khi file TOML cũ thiếu trường này. |
| `"bsrgan"` | Suy giảm patch RGB bằng cách xáo thứ tự hai lần làm mờ Gaussian, hai bước resize có thứ tự, nhiễu Gaussian và một lần JPEG tùy xác suất. Luôn nén JPEG ở cuối rồi lấy kênh Y. |

Chế độ `bsrgan` dùng tham số của hàm `degradation_bsrgan` ×2 trong mã công khai, gồm xác suất JPEG trung gian `0.9` và chất lượng JPEG từ `30` đến `95`. Bản train công khai chạy với `isp_model=None`, nên bước mô phỏng nhiễu cảm biến được tắt. Dự án dùng NumPy, PyTorch và Pillow cho các phép xử lý tương ứng. [Mã tạo LR của BSRGAN](https://github.com/cszn/BSRGAN/blob/main/utils/utils_blindsr.py#L424-L509), [dataset train của tác giả](https://github.com/cszn/KAIR/blob/master/data/dataset_blindsr.py#L65-L76).

Ảnh LR được tạo khi lấy patch để train. `[validation]`, `[evaluate]` và `[test]` đo trên LR bicubic, nên `val_psnr` và `val_lpips` phản ánh kết quả trên LR bicubic. `last.pth` ghi phương pháp tạo LR đã dùng ở epoch gần nhất. Khi train tiếp từ checkpoint, các epoch mới dùng giá trị `lr_degradation` trong cấu hình đang chạy.

## Đo PSNR và LPIPS

PSNR đo kênh Y. LPIPS AlexNet v0.1 so sánh ảnh RGB đầu ra với ảnh RGB tham chiếu. Với ESPCN, ảnh RGB đầu ra ghép kênh Y dự đoán với Cb và Cr nội suy bicubic từ LR. Nếu cạnh ảnh dưới 31 pixel, LPIPS đệm hai ảnh bằng pixel biên đến cạnh tối thiểu 31. [LPIPS chính thức](https://github.com/richzhang/PerceptualSimilarity#learned-perceptual-image-patch-similarity-lpips-metric).

| Nhóm | Nơi sử dụng |
|---|---|
| `[validation]` | `make train` ghi `val_psnr` và `val_lpips` sau mỗi epoch. `best.pth` được chọn theo `val_psnr` cao nhất. |
| `[evaluate]` | `make evaluate` đo checkpoint được chỉ định, mặc định trên tập validation DIV2K. |
| `[test]` | `make test` đo checkpoint được chỉ định trên tập test, mặc định là Set5. |

| Trường | Cách dùng |
|---|---|
| `images_dir`, `image_pattern` | Chọn thư mục ảnh HR và mẫu tên file để lọc. |
| `image` | Điền đường dẫn ảnh HR để đo một ảnh cụ thể. Đặt `""` để dùng bộ lọc thư mục. |
| `first_id` | Tăng để bắt đầu từ ID lớn hơn, giảm để lấy thêm ảnh có ID nhỏ hơn. Giá trị `0` bỏ giới hạn dưới. |
| `last_id` | Tăng để lấy thêm ID lớn hơn, giảm để kết thúc sớm hơn. Giá trị `0` bỏ giới hạn trên. |
| `max_images` | Số ảnh tối đa sau lọc, lấy theo thứ tự tên. Tăng để đo trên nhiều ảnh hơn, giảm để chạy nhanh hơn. Giá trị `0` đo tất cả ảnh đã chọn. |
| `crop_width`, `crop_height` | Chiều rộng và chiều cao của vùng đo ở giữa ảnh HR. Tăng để đo vùng lớn hơn và tốn thêm tính toán, giảm để chỉ đo vùng nhỏ hơn. Dùng hai số chẵn dương, hoặc đặt cả hai bằng `0` để đo toàn ảnh với kích thước chẵn. |
| `checkpoint`, `device` | Chọn file `.pth` và thiết bị đo trong `[evaluate]` hoặc `[test]`. |

Dải ID tính cả hai đầu. Đặt cả `first_id` và `last_id` bằng `0` để dùng cả tên ảnh dạng chữ như `head.png`. Khi so sánh checkpoint, dùng cùng tập ảnh và kích thước vùng cắt.

## Phóng ảnh và so sánh

`make predict` đọc `[predict]` và `[predict.extra_checkpoints]`.

| Trường | Cách dùng |
|---|---|
| `checkpoint`, `device` | Chọn trọng số ESPCN chính và thiết bị chạy mô hình. |
| `input_image` | Chọn ảnh LR đầu vào để phóng ×2. |
| `output_dir` | Chọn thư mục chứa các lượt chạy. Mỗi lượt có thư mục riêng với ảnh so sánh và `metrics.csv`. |
| `algorithms` | Chọn các cách nội suy từ `"nearest"`, `"bilinear"`, `"bicubic"` và `"lanczos"`. Thêm phương pháp sẽ tạo thêm ảnh và kéo dài lượt chạy. Dùng `[]` để chỉ chạy các mô hình ESPCN. |
| `reference_image` | Điền ảnh HR cùng cảnh, đã căn chỉnh và gấp đôi chiều rộng lẫn chiều cao ảnh đầu vào, để tính PSNR, SSIM, MAE và LPIPS. Để `""` nếu chỉ có ảnh LR. |
| `[predict.extra_checkpoints]` | Mỗi dòng thêm một checkpoint để đối chiếu. Ví dụ, `espcn_old` là nhãn kết quả của checkpoint ESPCN cũ. |

## Xem và xuất trọng số

| Lệnh | Nhóm | Trường |
|---|---|---|
| `make weights` | `[weights]` | `checkpoint` chọn file `.pth` hoặc `.npz` để in trọng số, bias và scale nếu có. |
| `make quantize` | `[quantize]` | `checkpoint` chọn trọng số nguồn. `output_file` chọn file `.npz` chứa kernel INT8, hệ số và bias FP32. |
