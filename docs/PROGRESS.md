# Tiến độ · 17/12/2026

`ai/config.toml` dùng MPS và số luồng CPU mặc định của PyTorch. Cấu hình W55_4 vẫn dùng CPU 4 luồng.

## VideoSR và dữ liệu cục bộ

- Đã xóa 900 PNG DIV2K. Còn 3.450 PNG DF2K. Đã giữ `inputimage.png` ở `dataset/test/custom/`. Train và evaluate mặc định thiếu DIV2K validation. Cần cấu hình tập validation độc lập trước khi chạy lại.
- PyAV 19.1.0 trong `ai/.venv`. Đã thử `make dataset` trên MP4 360p 30 fps và WebM 720p 60 fps tự tạo, xuất cặp tại 0 và 3 giây, chạy lại bỏ qua. Chưa có video thật. Tiếp theo kiểm tra cặp thực trong VideoSR rồi bổ sung loader và đánh giá bằng LR có sẵn.

## Kết quả đã đo trước khi xóa DIV2K

DF2K 3.450 ảnh. PSNR (dB) ↑ / LPIPS ↓. DIV2K và Set5 đều dùng LR bicubic. Đã đối chiếu CSV huấn luyện và đo lại Set5 cho sáu checkpoint. Xem `ai/config_w55_N.toml`, `ai/checkpoints/w55_N/metrics.csv` và báo cáo cục bộ `FPGAxESPCN_W55.md` trên Desktop.

| Lượt | Huấn luyện | DIV2K | Set5 |
| --- | --- | --- | --- |
| W55_1 | BSRGAN từ đầu, 1 epoch | 23,48 / 0,3987 | 23,87 / 0,3150 |
| W55_2 | Từ DF2K cũ, bicubic, 3 epoch | 30,23 / 0,1562 | 33,25 / 0,0761 |
| W55_3 | Từ DF2K cũ, BSRGAN, dùng last.pth epoch 3 vì best ở epoch 0 | 27,75 / 0,2470 | 29,86 / 0,1685 |
| W55_4 | Từ W55_2, L1, 8 patch/ảnh, 30% BSRGAN, 30 epoch | 30,27 / 0,1672 | 33,45 / 0,0903 |

Set5 bicubic đạt 32,33 / 0,1253. W55_4 dẫn PSNR, DF2K cũ dẫn LPIPS (33,02 / 0,0748).

## YouTube 360p → 720p

- `make predict CONFIG=ai/config_w55_4.toml` dùng `dataset/test/custom/videoframe_{LR,HR}.png` (640×360 và 1280×720). Kết quả cục bộ tại `ai/outputs/predict/w55_4/videoframe_LR_92msl49m/metrics.csv`.
- PSNR / SSIM / LPIPS của W55_4 (`espcn`) là 25,992 / 0,8050 / 0,1464, bicubic 26,123 / 0,8109 / 0,1671. Vùng phụ đề x=[370,910), y=[480,600) hơn bicubic 0,287 dB. Một số vùng chuyển động khớp hơn khi dịch 1–5 px. Chưa xác nhận đồng bộ tuyệt đối.
- Tiếp theo, đo nhiều cặp cùng khung hình ở hai mức chất lượng YouTube. Đổi riêng `predict.extra_checkpoints.w55_3` sang `checkpoints/w55_3/last.pth` để so epoch 3. Lượt này dùng `best.pth` epoch 0, cho cùng điểm với `tuantruoc`.

## Kiểm chứng và bước tiếp

- M3 đã chạy forward/backward MPS ngoài sandbox. Batch mẫu W55_4 mất 1,35 ms trên MPS và 7,73 ms trên CPU 4 luồng, chưa gồm đọc ảnh và tạo LR. Trong sandbox MPS từng báo không khả dụng. Chưa đo cả epoch trên GPU.
- Đã thử resume trên 4 ảnh. Lần này đã kiểm tra CSV MSE/L1, đọc 2 TOML đã đổi × 6 tác vụ, chạy thử lệnh Make với `-n` và đối chiếu pixel đầu vào cùng đường dẫn checkpoint với lượt YouTube. Chưa train hay predict lại sau chỉnh sửa. Cấu hình gốc chọn checkpoint khác nhau cho evaluate và test.
- Bước đề xuất nếu ưu tiên PSNR cho FPGA: xuất W55_4 bằng `make quantize CONFIG=ai/config_w55_4.toml`, nhân kernel INT8 với scale rồi so đầu ra với FP32 trên cùng mẫu. Chưa đo sai số lượng tử hóa, chốt định dạng activation, bias, tích lũy hay xác minh RTL. W55_5 mới là đề xuất.
