# FPGAxESPCN

Phóng ảnh ×2 bằng ESPCN trên kênh sáng Y và xuất trọng số cho FPGA.

## Luồng dữ liệu

- **Mô hình** · `ai/src/models/espcn.py` nhận Y chuẩn hóa [0, 1], dạng N×1×H×W. Ba Conv2d 3×3, padding 1, kênh 1→16→8→4. Chỉ hai lớp đầu có ReLU. `PixelShuffle(2)` tạo N×1×2H×2W.
- **VideoSR** · `make dataset INTERVAL=3` chạy `ai/scripts/build_video_dataset.py` (PyAV), ghép PTS của `dataset/VideoSR/raw/<id>/{LR,HR}.*` ×2 thành PNG cùng tên và `metadata.csv`. Chia theo video, giữ split cũ. Đổi gốc bằng `VIDEO_ROOT`. Chưa tích hợp loader train theo cặp.
- **Train** · `ai/src/datasets/div2k.py` cắt patch HR, tạo LR bằng bicubic trên Y hoặc BSRGAN trên RGB rồi lấy Y. `mixed` chọn BSRGAN theo `bsrgan_probability`. `ai/scripts/train.py` dùng Adam, MSE hoặc L1. Trong `ai/checkpoints/`, `best.pth` theo PSNR validation cao nhất, kể cả epoch 0 khi dùng `init_weights`. Để tiếp tục, đặt `resume_from` trỏ tới `last.pth`, xóa giá trị `init_weights` và đặt `epochs` bằng tổng số epoch mong muốn.
- **Đánh giá** · `ai/src/evaluation.py` tạo LR bicubic từ vùng HR chẵn, đo PSNR trên Y và LPIPS AlexNet trên RGB. `ai/src/inference.py` ghép Y đã phóng với Cb/Cr bicubic.
- **CSV** · `ai/scripts/train.py` ghi `metrics.csv` theo `METRICS_FIELDS` (epoch, train_mse, val_psnr, val_lpips, learning_rate, thêm train_l1 nếu có). `ai/scripts/inference.py` ghi CSV riêng và `comparison.png` khi predict vào thư mục.
- **Xuất FPGA** · `ai/scripts/quantize.py` đọc checkpoint FP32, ghi `.npz` vào `weights/quantized/`. Mỗi tensor kernel có một scale FP32. Chia cho scale, làm tròn bằng `np.rint`, giới hạn [−127, 127] rồi ép INT8. Bias vẫn là FP32. Git chỉ có `.gitkeep` trong `fpga/{rtl,tb,sim,syn}/`. Chưa có bộ đọc RTL, luồng số nguyên hoàn chỉnh hay lệnh build FPGA được Git theo dõi.

## Cấu hình và lệnh từ gốc kho

- `ai/src/utils/configuration.py` tính đường dẫn từ thư mục chứa TOML. `ai/config.toml` dùng MPS, train DF2K bicubic và lưu tại `ai/checkpoints/df2k_mps/`. W55_1–4 dùng CPU 4 luồng; `ai/config_w55_5.toml` dùng MPS, fine-tune W55_4 trên 1.550 HR VideoSR với LR mixed (15% BSRGAN), 8 patch/ảnh, 12 epoch, L1 và batch 32; validation riêng 40 ảnh trong cùng video. W55_5 lưu tại `ai/checkpoints/w55_5/`. Mỗi tác vụ chọn checkpoint riêng. Khi predict, `reference_image` cần cùng khung hình và gấp đôi mỗi chiều LR để đo chất lượng. Thêm mô hình ở `[predict.extra_checkpoints]`. Xem [các mục TOML](../ai/config.md) và [môi trường Python ≥3.11](../README.md).
- `make help`, `make -n train` để xem lệnh. Makefile dùng `ai/.venv/bin/python`, cho đổi `PYTHON` và `CONFIG`. Ví dụ `make -n test CONFIG=ai/config_w55_4.toml`.
- `make train`, `make evaluate` (mặc định 40 HR VideoSR; W55_1–4 dùng DIV2K 0801–0900, 640×480), `make test` (Set5, toàn vùng chẵn), `make predict` và `make quantize` qua `ai/run.py`. `make weights` gọi `ai/scripts/inspect_weights.py`. `make test` đo chất lượng ảnh. `ai/.venv/bin/python -m unittest ai.tests.test_build_video_dataset` kiểm tra tạo VideoSR.
