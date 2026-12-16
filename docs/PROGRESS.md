# Tiến độ · 17/12/2026

Đã push W55 (`88d2b5e`) và cấu hình MPS (`a1481cb`) lên `origin/main`. Bản Git của `ai/config.toml` đặt `cpu_threads = 4`. Bản cục bộ đã bỏ khóa này, vẫn dùng MPS. Khi bàn giao, AGENTS.md và hai tệp bộ nhớ cũng có chỉnh sửa cục bộ.

## Kết quả đã đo trong phiên

DF2K 3.450 ảnh. PSNR (dB) ↑ / LPIPS ↓. DIV2K và Set5 đều dùng LR bicubic. Đã đối chiếu CSV huấn luyện và đo lại Set5 cho sáu checkpoint. Xem `ai/config_w55_N.toml`, `ai/checkpoints/w55_N/metrics.csv` và báo cáo cục bộ `FPGAxESPCN_W55.md` trên Desktop.

| Lượt | Huấn luyện | DIV2K | Set5 |
| --- | --- | --- | --- |
| W55_1 | BSRGAN từ đầu, 1 epoch | 23,48 / 0,3987 | 23,87 / 0,3150 |
| W55_2 | Từ DF2K cũ, bicubic, 3 epoch | 30,23 / 0,1562 | 33,25 / 0,0761 |
| W55_3 | Từ DF2K cũ, BSRGAN, dùng last.pth epoch 3 vì best ở epoch 0 | 27,75 / 0,2470 | 29,86 / 0,1685 |
| W55_4 | Từ W55_2, L1, 8 patch/ảnh, 30% BSRGAN, 30 epoch | 30,27 / 0,1672 | 33,45 / 0,0903 |

Set5 bicubic đạt 32,33 / 0,1253. W55_4 dẫn PSNR, DF2K cũ dẫn LPIPS (33,02 / 0,0748). Trên cặp YouTube Lâm Vlog, W55_4 chỉ hơn bicubic 0,017 dB. Chưa xác minh hai screenshot trùng frame. Xem `ai/outputs/predict/w55_4/lamvlog_LR_540p_kvoyi2dc/metrics.csv`.

## Kiểm chứng và bước tiếp

- M3 đã chạy forward/backward MPS ngoài sandbox. Batch mẫu W55_4 mất 1,35 ms trên MPS và 7,73 ms trên CPU 4 luồng, chưa gồm đọc ảnh và tạo LR. Trong sandbox MPS từng báo không khả dụng. Chưa đo cả epoch trên GPU.
- Đã thử resume trên 4 ảnh. Lúc bàn giao đã kiểm tra 5 TOML × 6 tác vụ và lệnh Make ở chế độ dry-run. Cấu hình gốc chọn checkpoint khác nhau cho evaluate và test. Dùng cùng TOML W55 khi đối chiếu.
- Bước đề xuất nếu ưu tiên PSNR cho FPGA: xuất W55_4 bằng `make quantize CONFIG=ai/config_w55_4.toml`, nhân kernel INT8 với scale rồi so đầu ra với FP32 trên cùng mẫu. Chưa đo sai số lượng tử hóa, chốt định dạng activation, bias, tích lũy hay xác minh RTL. W55_5 mới là đề xuất.
