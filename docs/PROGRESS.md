# Trạng thái hiện tại

Đã kiểm tra `cpu_threads` trên M3 với 4 và 8 luồng (ESPCN forward/backward trên tensor mẫu), cấu hình cũ và giá trị sai.

- **Đã triển khai trong source.** Train ESPCN ×2 từ đầu, khởi tạo từ trọng số hoặc resume, với LR bicubic hay BSRGAN. Có đánh giá PSNR/LPIPS, dự đoán so sánh và xuất kernel INT8.
- **Đã kiểm tra.** `make help`, `make -n` cho sáu tác vụ và `python3 -m ai.run --help` chạy thành công. Bộ đọc TOML nạp được cấu hình cho cả sáu tác vụ. Project Memory đã thiết lập.
- **Mẫu cục bộ** `ai/config_w55_1.toml` → `ai/checkpoints/w55_1/`. DF2K 3.450 ảnh, BSRGAN, 1 epoch, CPU 4 luồng. Đã nạp lại best.pth và đo trên 100 ảnh DIV2K với LR bicubic. PSNR/LPIPS đạt 23,48 dB/0,3987, bicubic đạt 29,35 dB/0,2028.
- **W55_2** `ai/config_w55_2.toml` fine-tune DF2K cũ với LR bicubic, 3 epoch, CPU 4 luồng. `ai/checkpoints/w55_2/best.pth` đạt 30,23 dB trên DIV2K. Set5 PSNR/LPIPS đạt 33,25/0,0761 so với DF2K cũ 33,02/0,0748. Ảnh so sánh ở `ai/outputs/predict/w55_2/tananh_ubaiyyr6/`.
- **W55_3** `ai/config_w55_3.toml` dùng cùng cấu hình train W55_2 với LR BSRGAN. `best.pth` trùng DF2K epoch 0 nên dùng `last.pth` epoch 3 (DIV2K 27,75 dB, Set5 bicubic 29,86 dB/0,1685). Ảnh ở `ai/outputs/predict/w55_3/tananh_p_hd9lad/`.
- **W55_4** hoàn tất 30 epoch từ W55_2 với L1, 8 patch/ảnh, 30% BSRGAN. `ai/checkpoints/w55_4/best.pth` (epoch 30) đạt PSNR/LPIPS 30,27/0,1672 trên DIV2K và 33,45/0,0903 trên Set5. Ảnh ở `ai/outputs/predict/w55_4/lamvlog_LR_540p_kvoyi2dc/`.
- **Còn mở.** Git chỉ theo dõi `.gitkeep` trong `fpga/` và `ai/tests/`. Khi chọn checkpoint, cân nhắc PSNR và LPIPS theo mục tiêu.
