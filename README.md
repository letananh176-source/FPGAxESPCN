# FPGAxESPCN

ESPCN phóng ảnh ×2 bằng cách dự đoán kênh độ sáng Y. Bạn chọn dataset, số ảnh, số epoch, checkpoint và ảnh đầu vào trong cấu hình TOML. [Cấu hình ESPCN ×2](ai/config.toml)

## Cấu trúc dự án

| Đường dẫn | Nội dung |
|---|---|
| `ai/config.toml` | Cấu hình TOML cho huấn luyện, đánh giá, phóng ảnh và lượng tử hóa. |
| `ai/src/` | Mô hình, cách đọc dataset, tạo cặp LR–HR, phóng ảnh và tính điểm. |
| `ai/scripts/` | Các lệnh train, evaluate, inference, quantize và tiện ích xem ảnh hoặc trọng số. |
| `ai/checkpoints/` | Kết quả từng lượt train, gồm checkpoint tốt nhất, checkpoint để train tiếp và lịch sử các epoch. |
| `ai/outputs/` | Ảnh phóng, ảnh so sánh và số liệu sinh ra khi chạy inference. |
| `dataset/VideoSR/` | Video LR/HR do bạn cung cấp và các cặp PNG do `make dataset` tạo. |
| `dataset/DIV2K/`, `dataset/DF2K/`, `dataset/test/` | Dataset huấn luyện, validation và ảnh test. Trong `dataset/test/`, ảnh thử riêng nằm ở `custom/` và ảnh chuẩn nằm ở `Set5_HR/`. |
| `weights/fp32/`, `weights/quantized/` | Trọng số đã chọn để sử dụng lại và bản xuất sau khi lượng tử hóa. |
| `fpga/`, `docs/` | Nơi lưu RTL, testbench, mô phỏng, tổng hợp và tài liệu nghiên cứu. |

Dataset, trọng số và checkpoint được lưu trên máy. Khi dùng bản clone mới, đặt chúng vào các đường dẫn trong cấu hình hoặc sửa cấu hình trỏ đến bản đã có.

## Chạy bằng Makefile

Mở Terminal và chuyển vào **thư mục gốc `FPGAxESPCN/`**, nơi có file `Makefile` và thư mục `ai/`. Thay `~/FPGAxESPCN` bằng đường dẫn thực tế đến dự án trên máy bạn.

```bash
cd ~/FPGAxESPCN
ls Makefile
make help
```

Nếu đang ở thư mục khác, dùng `make -C` để chỉ định thư mục gốc của dự án.

```bash
make -C "$HOME/FPGAxESPCN" help
```

### Cài môi trường trên máy mới

Cần có `make` và Python 3.11 trở lên. Chạy hai lệnh sau từ thư mục gốc để tạo môi trường và cài thư viện.

```bash
python3 -m venv ai/.venv
ai/.venv/bin/python -m pip install -r ai/requirements.txt
```

Makefile gọi trực tiếp `ai/.venv/bin/python`. Chỉnh `ai/config.toml` để đổi cấu hình mặc định cho cả lệnh `make` và lệnh Python.

Với môi trường đã có, chạy lại lệnh `pip install -r ai/requirements.txt` bằng Python của dự án để thêm LPIPS. Lần đo đầu tiên tải trọng số AlexNet vào bộ nhớ đệm PyTorch.

### Tạo cặp ảnh VideoSR ×2

Cài các gói trong `ai/requirements.txt` như trên. PyAV dùng FFmpeg để giải mã video. Với mỗi video nguồn, đặt hai phiên bản cùng nội dung, cùng mốc thời gian trong một thư mục riêng. HR phải gấp đôi LR theo cả hai chiều. Có thể dùng MP4, WebM, MKV hoặc MOV và trộn định dạng.

```text
dataset/VideoSR/raw/
├── 001/
│   ├── LR.mp4   (640×360)
│   └── HR.webm  (1280×720)
└── 002/
    ├── LR.mp4
    └── HR.mp4
```

Chạy `make dataset` ở gốc dự án. Mặc định lấy mẫu mỗi 3 giây từ cặp khớp đầu tiên. Để chọn khoảng khác ngay từ đầu, dùng `make dataset INTERVAL=5`. Có thể đặt cả thư mục dữ liệu ở nơi khác bằng `make dataset VIDEO_ROOT="/đường/dẫn/VideoSR"`. Thư mục đó cần chứa `raw/`.

- Script ghép PTS theo giây với sai số tối đa 10 ms và tối đa 0,45 chu kỳ của luồng nhanh hơn. Trên ảnh xám 96×54, script bỏ cặp có sai khác tuyệt đối trung bình trên 18/255 và mẫu LR lệch dưới 1/255 so với LR vừa giữ. Đây là bộ lọc sơ bộ, nên kiểm tra trực quan vài cảnh chuyển động.
- PNG giữ kích thước gốc, ví dụ `train/LR/001_000001.png` và `train/HR/001_000001.png`. Tệp `metadata.csv` ghi ID, tập, hai PTS, sai khác, khoảng lấy mẫu và thông tin nhận diện file nguồn.
- Ba video hợp lệ đầu tiên theo thứ tự tên thư mục lần lượt vào `train`, `val`, `test`. Các video sau bổ sung theo tỉ lệ mục tiêu 8/1/1 tính theo số video. Giữ mỗi nguồn trong đúng một thư mục để tránh trùng giữa các tập.
- Khi thêm video, giữ nguyên ID cũ, CSV và các PNG. Chạy lại cùng lệnh để bỏ qua nguồn đã xử lý và giữ cách chia tập. Nếu thay video cũ hoặc đổi khoảng lấy mẫu, tạo bộ riêng với `VIDEO_ROOT` khác.

`make dataset` chỉ chuẩn bị dữ liệu. Bộ đọc train hiện tại vẫn tự tạo LR từ HR. `make train` và `make evaluate` mặc định cần DIV2K validation hoặc một tập HR độc lập được cấu hình lại trong `[validation]` và `[evaluate]`.

### Các lệnh `make`

| Lệnh | Tác dụng |
|---|---|
| `make` hoặc `make help` | Hiển thị danh sách lệnh. |
| `make dataset` | Tạo VideoSR từ các cặp video trong `dataset/VideoSR/raw/`. |
| `make train` | Huấn luyện ESPCN theo `[train]` và `[validation]`. Lưu checkpoint và `metrics.csv` vào thư mục `output_dir`. |
| `make evaluate` | Đo PSNR và LPIPS theo `[evaluate]`, mặc định trên tập validation DIV2K. |
| `make test` | Đo PSNR và LPIPS theo `[test]`. Mặc định đo mọi ảnh `*.png` trong `dataset/test/Set5_HR`. |
| `make predict` | Phóng và so sánh ảnh ×2 theo `[predict]`, mặc định lưu dưới `ai/outputs/predict/`. |
| `make weights` | In toàn bộ trọng số và bias từ checkpoint trong `[weights]`. |
| `make quantize` | Xuất trọng số kernel INT8 sang `weights/quantized/` theo `[quantize]`. |

Để lưu cấu hình hiện tại, sao chép file sang một tên mới trong thư mục `ai/`. Khi muốn chạy bằng bản đã lưu, truyền đường dẫn tới file đó qua `CONFIG`.

```bash
cp -n ai/config.toml ai/lan_02.toml
make predict CONFIG=ai/lan_02.toml
make train CONFIG=ai/lan_02.toml
```

Bạn có thể dùng `CONFIG` với `train`, `evaluate`, `test`, `predict`, `weights` và `quantize`. Để xem lệnh sẽ dùng file nào mà chưa chạy tác vụ, gõ `make -n predict` hoặc `make -n predict CONFIG=ai/lan_02.toml`. Muốn dùng trình thông dịch khác đã cài các thư viện trong `ai/requirements.txt`, thêm `PYTHON=python3` hoặc truyền đường dẫn tới trình thông dịch đó.

## Chạy trực tiếp bằng Python

```bash
cd ~/FPGAxESPCN
source ai/.venv/bin/activate

python -m ai.run predict    # Phóng và so sánh ảnh ×2
python -m ai.run evaluate   # Đo PSNR và LPIPS trên DIV2K validation
python -m ai.run test       # Đo PSNR và LPIPS trên Set5 độc lập
python -m ai.run train      # Train, lưu checkpoint và lịch sử
python -m ai.run quantize   # Xuất trọng số kernel INT8
```

Chọn **một lệnh** theo công việc. Bạn có thể chạy `predict` và `evaluate` ngay với checkpoint cũ `weights/fp32/espcn_x2_best.pth`.

Trong VS Code, chọn interpreter `ai/.venv/bin/python`, mở `ai/run.py`, chọn tác vụ ở `MODE` rồi bấm ▶. Khi chạy file trực tiếp mà không truyền lệnh, chương trình dùng `MODE` (mặc định `"predict"`).

Bạn cũng có thể mở `ai/scripts/train.py`, `ai/scripts/evaluate.py`, `ai/scripts/inference.py` hoặc `ai/scripts/quantize.py` rồi bấm ▶ để chạy tác vụ tương ứng.

Trên máy mới, trỏ các đường dẫn ảnh tới dataset HR của bạn. Để đo hoặc phóng thử, chọn checkpoint ESPCN ×2 đã sao chép sang máy, hoặc dùng `best.pth` từ lượt train mới.

## Đổi thông số ở đâu?

Xem cách chọn từng thông số trong [hướng dẫn cấu hình ESPCN](ai/config.md).

Đường dẫn tương đối trong TOML được tính **từ thư mục chứa file cấu hình**. Với `ai/config.toml` hoặc bản sao cùng thư mục, giá trị `"checkpoints/lan_01/best.pth"` trỏ đến `ai/checkpoints/lan_01/best.pth`. Bạn cũng có thể điền đường dẫn tuyệt đối cho dataset và ảnh ngoài dự án.

| Việc muốn làm | Nhóm | Trường cần đổi |
|---|---|---|
| Train trên dataset khác | `[train]` | `images_dir` trỏ tới thư mục ảnh HR. `image_pattern` lọc tên, ví dụ `"*.png"`. |
| Chọn số lượng train | `[train]` | `max_images` giới hạn số ảnh gốc, `patches_per_image` là số vùng lấy từ mỗi ảnh trong một epoch, `epochs` là số epoch mục tiêu. |
| Chọn cách tạo LR khi train | `[train]` | Đặt `lr_degradation = "bicubic"` hoặc `lr_degradation = "bsrgan"`. [Cách cấu hình](ai/config.md#chọn-cách-tạo-ảnh-lr). |
| Đổi kích thước vùng học và tốc độ học | `[train]` | `patch_size` là cạnh vùng HR, `batch_size` là số cặp ảnh mỗi lần cập nhật, `learning_rate` là tốc độ học Adam. |
| Giảm tốc độ học theo epoch | `[train]` | `scheduler_milestones` là các mốc giảm tốc độ học, `scheduler_gamma` là hệ số nhân tại mỗi mốc. |
| Chọn ảnh để tìm checkpoint tốt nhất khi train | `[validation]` | Đổi `images_dir`, `image_pattern`, dải ID, giới hạn ảnh và kích thước vùng cắt. |
| Đo một checkpoint trên một ảnh | `[evaluate]` | Chọn `checkpoint`, điền đường dẫn ảnh HR vào `image`. |
| Đo trên một thư mục | `[evaluate]` | Đặt `image = ""`, chọn `images_dir` và `image_pattern`. Đặt `first_id = 0`, `last_id = 0` để dùng cả tên ảnh tùy ý. |
| Báo điểm trên tập test độc lập | `[test]` | Chọn `checkpoint` sau khi xem điểm validation. Mặc định `images_dir` trỏ tới `../dataset/test/Set5_HR`. |
| Phóng thử và so sánh một ảnh | `[predict]` | Chọn `input_image`, checkpoint chính, `algorithms` và `output_dir`. Thêm checkpoint vào `[predict.extra_checkpoints]`. |
| Xem toàn bộ trọng số và bias | `[weights]` | Đặt `checkpoint` thành đường dẫn tới file `.pth` cần xem. |
| Xuất trọng số kernel INT8 | `[quantize]` | Chọn `checkpoint` đầu vào và tệp `.npz` ở `output_file`. |

Khi chạy trực tiếp bằng Python, dùng `--config` để chọn file TOML khác, ví dụ `python -m ai.run train --config ai/lan_02.toml`. Tùy chọn này cũng dùng được với `evaluate`, `test`, `predict` và `quantize`.

## Train mới và train tiếp

Ví dụ, để train **100 ảnh**, lấy **4 vùng/ảnh** trong **20 epoch**, sửa các dòng sau trong nhóm `[train]` hiện có.

```toml
max_images = 100
patches_per_image = 4
epochs = 20
output_dir = "checkpoints/100anh_20epoch"
```

Một epoch trong ví dụ có 400 cặp LR–HR. Với `batch_size = 16`, Adam cập nhật 25 lần mỗi epoch. Với `patch_size = 64`, mỗi vùng HR 64×64 tạo một vùng LR 32×32. `max_images = 0` chọn toàn bộ ảnh khớp bộ lọc.

| Điểm bắt đầu | Cấu hình trong `[train]` |
|---|---|
| Từ đầu | Đặt `init_weights = ""`, `resume_from = ""` và chọn `output_dir` mới. |
| Một lượt mới dùng trọng số có sẵn | Gán `init_weights = "../weights/fp32/espcn_x2_best.pth"`, để `resume_from = ""` và chọn `output_dir` mới. Epoch bắt đầu từ 1 với Adam mới. |
| Tiếp tục lượt đang chạy | Gán `resume_from = "checkpoints/100anh_20epoch/last.pth"`, để `init_weights = ""`, giữ thư mục kết quả và đặt `epochs` thành tổng số epoch mong muốn. Từ epoch 20 đến 50 sẽ train thêm 30 epoch. |

Sau mỗi epoch, `last.pth` lưu trạng thái Adam, scheduler và lịch sử để train tiếp. `best.pth` giữ trọng số có PSNR validation cao nhất. `metrics.csv` ghi `epoch`, `train_mse`, `val_psnr`, `learning_rate` và `val_lpips`. Khi resume, CSV tiếp tục từ lịch sử trong `last.pth`. Cột `val_lpips` để trống ở các epoch cũ chưa đo chỉ số này. Chọn `output_dir` riêng để giữ kết quả của từng thí nghiệm.

Để chạy đối chứng, giữ `scheduler_milestones = []`. Để giảm một nửa tốc độ học sau epoch 8 và 12, đặt `scheduler_milestones = [8, 12]` và `scheduler_gamma = 0.5`. Với `learning_rate = 0.001`, epoch 9 dùng `0.0005` và epoch 13 dùng `0.00025`. Khi resume, chương trình tiếp tục với lịch và tốc độ học trong checkpoint. Để thử lịch mới từ trọng số có sẵn, dùng `init_weights`.

Muốn đo hoặc thử mô hình mới, đổi trường `checkpoint` trong **chính nhóm lệnh bạn sẽ chạy** thành đường dẫn tới `best.pth` vừa tạo.

## Chọn ảnh để đo hoặc thử

**Đo PSNR và LPIPS** cần ảnh HR làm tham chiếu. Mặc định, cả `[validation]` và `[evaluate]` chọn `0801.png` đến `0900.png` của DIV2K. Vùng cắt ở giữa ảnh HR kích thước 640×480 được thu nhỏ thành LR 320×240. ESPCN và bicubic phóng cùng ảnh LR rồi so với HR. **PSNR** đo trên kênh Y, càng cao càng tốt. **LPIPS** dùng AlexNet v0.1 để đo độ tương đồng cảm nhận trên RGB, càng thấp càng tốt. Mỗi chỉ số được lấy trung bình theo ảnh. [Cách tính LPIPS chính thức](https://github.com/richzhang/PerceptualSimilarity#learned-perceptual-image-patch-similarity-lpips-metric).

- Để đo riêng ảnh `0801.png`, đặt `[evaluate].image` thành `"../dataset/DIV2K/DIV2K_valid_HR/0801.png"`. Một đường dẫn cụ thể được ưu tiên hơn các bộ lọc thư mục.
- Để đo toàn ảnh, đặt cả `crop_width = 0` và `crop_height = 0`. Với ảnh có chiều lẻ, vùng đo lấy kích thước chẵn để tạo cặp ×2.
- Để so hai checkpoint, chạy `evaluate` hai lần trên cùng ảnh và vùng cắt, chỉ đổi `[evaluate].checkpoint`.

Để báo kết quả trên **Set5**, giải nén [Set5_HR.tar.gz](https://huggingface.co/datasets/eugenesiow/Set5/resolve/main/data/Set5_HR.tar.gz) vào `dataset/test/` để có thư mục `dataset/test/Set5_HR` chứa năm ảnh PNG. Sau khi chọn checkpoint theo validation, trỏ `[test].checkpoint` tới file đó và chạy `make test` hoặc `python -m ai.run test`. Mặc định lệnh đo PSNR Y và LPIPS RGB trên toàn vùng ảnh chẵn, với LR ×2 tạo bằng bicubic. Khi đối chiếu với bài báo, kiểm tra cách tạo LR và quy ước cắt biên của bài báo.

**Thử ảnh** dùng ảnh LR ở kích thước gốc. Ví dụ ảnh 421×315 cho kết quả 842×630. Với ảnh màu, ESPCN phóng kênh Y và dùng Bicubic cho hai kênh màu. Các thuật toán nội suy chạy trực tiếp trên ảnh đầu vào. Ảnh PNG giữ kênh trong suốt.

Mỗi lần chạy `make predict` tạo một thư mục mới trong `[predict].output_dir`. Mở `comparison.png` để xem ảnh LR và các ảnh SR cạnh nhau, kèm cùng một vùng chi tiết. Thư mục có `input_lr.png`, ảnh `*_x2.png` của từng phương pháp và `metrics.csv`. Cột `elapsed_ms` đo một lần xử lý ảnh trong bộ nhớ, tách khỏi thời gian nạp checkpoint và ghi file.

- Đổi `[predict].checkpoint` để chọn checkpoint ESPCN chính. Thêm dòng như `espcn_old = "../weights/fp32/espcn_x2_best.pth"` dưới `[predict.extra_checkpoints]` để đối chiếu thêm phiên bản. Danh sách `algorithms` nhận `nearest`, `bilinear`, `bicubic` và `lanczos`.
- Điền `reference_image` nếu có ảnh HR cùng cảnh, căn chỉnh với LR và đúng kích thước ×2. Kết quả sẽ có `reference_hr.png`, PSNR, SSIM và MAE trên kênh Y cùng LPIPS trên RGB. Các cột chất lượng để trống khi thiếu ảnh HR.
- Cấu hình cũ dùng `output_image` vẫn xuất một ảnh ESPCN vào đường dẫn đó.

## Xuất trọng số INT8

Chọn checkpoint trong `[quantize]` rồi chạy `make quantize`. Tệp `.npz` mặc định được lưu ở `weights/quantized/espcn_x2_int8.npz`. Mỗi lớp tích chập có kernel INT8 đối xứng trong khoảng −127 đến 127, một hệ số FP32 cho cả kernel và bias FP32. Ví dụ, nhân mảng `conv1.weight` với `conv1.weight.scale` để xấp xỉ trọng số FP32 của lớp đầu tiên. FPGA sẽ cần dùng các hệ số và bias này theo định dạng số của RTL.
