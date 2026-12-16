# FPGAxESPCN

Mục tiêu là phóng ảnh ×2 bằng ESPCN trên kênh độ sáng Y và xuất trọng số phục vụ triển khai FPGA. Mô hình PyTorch trong `ai/src/models/espcn.py` dùng ba lớp convolution 3×3 (`1→16→8→4`), ReLU sau hai lớp đầu và `PixelShuffle(2)` để tạo Y ở kích thước ×2.

## Luồng dữ liệu và điểm đọc

| Tác vụ | Luồng và mã cần mở |
| --- | --- |
| Train | `ai/src/datasets/div2k.py` cắt patch HR, tạo LR ×2 bằng `ai/src/utils/degradation.py` (bicubic) hoặc `bsrgan.py` cùng thư mục (suy giảm RGB rồi lấy Y). `ai/scripts/train.py` học cặp LR/HR kênh Y bằng Adam với `loss` là `mse` hoặc `l1`. `lr_degradation = "mixed"` chọn BSRGAN theo `bsrgan_probability`, còn lại dùng bicubic. Ghi `best.pth` theo PSNR validation, `last.pth` để resume và `metrics.csv`. |
| Đánh giá | `ai/scripts/evaluate.py` gọi `ai/src/evaluation.py`. Cắt vùng HR chẵn, tạo LR bicubic và đo PSNR trên Y, LPIPS AlexNet v0.1 trên RGB. `evaluate` và `test` báo cả baseline bicubic. Validation trong train dùng cùng cách tạo LR. |
| Phóng ảnh | `ai/src/inference.py` dự đoán Y và ghép Cb/Cr nội suy bicubic. `ai/scripts/inference.py` so sánh các checkpoint và phép nội suy, xuất `comparison.png` và `metrics.csv`. Khi có HR tham chiếu, tính PSNR/SSIM/MAE trên Y và LPIPS trên RGB trong `ai/src/utils/metrics.py`. |
| Trọng số | `ai/scripts/inspect_weights.py` in trọng số và bias. `ai/scripts/quantize.py` xuất `.npz` với kernel INT8 đối xứng, một scale FP32 cho toàn bộ tensor trọng số mỗi lớp và bias FP32. |

`ai/src/utils/configuration.py` đọc TOML. `ai/src/utils/runtime.py` chọn thiết bị và nạp checkpoint FP32. Dữ liệu cục bộ nằm dưới `dataset/`, checkpoint trong `ai/checkpoints/`, ảnh sinh ra trong `ai/outputs/`, trọng số dùng lại và bản xuất trong `weights/{fp32,quantized}/`. Các thư mục FPGA là `fpga/{rtl,tb,sim,syn}/`.

## Cấu hình và lệnh

`ai/config.toml` chọn GPU Apple (`mps`) cho train, evaluate, test và predict. Các cấu hình W55 dùng CPU với `cpu_threads = 4`.

- `ai/config.toml` là cấu hình mặc định. Đường dẫn tương đối tính từ thư mục chứa TOML. `[train]` mặc định dùng DF2K HR và bicubic. `[validation]` và `[evaluate]` dùng DIV2K HR (0801–0900, crop 640×480). `[test]` dùng Set5 HR (toàn vùng chẵn). `[predict]`, `[predict.extra_checkpoints]`, `[weights]` và `[quantize]` chọn đầu vào theo tác vụ.
- Từ gốc repo, dùng Python ≥3.11. Tạo môi trường bằng `python3 -m venv ai/.venv`, rồi chạy `ai/.venv/bin/python -m pip install -r ai/requirements.txt`.
- `make help` liệt kê `make train`, `make evaluate`, `make test`, `make predict`, `make weights`, `make quantize`. Ghi đè bằng `CONFIG=...` hoặc `PYTHON=...`. Xem lệnh bằng `make -n predict`.
- CLI tương đương `python -m ai.run <train|evaluate|test|predict|quantize> --config ai/config.toml` với Python đã cài thư viện. Riêng `weights` dùng `python -m ai.scripts.inspect_weights --config ai/config.toml`. Xem [README](../README.md) hoặc [hướng dẫn TOML](../ai/config.md) khi cần chi tiết.
