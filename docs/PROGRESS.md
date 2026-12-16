# Trạng thái hiện tại

Đã kiểm tra `cpu_threads` trên M3 với 4 và 8 luồng (ESPCN forward/backward trên tensor mẫu), cấu hình cũ và giá trị sai.

- **Đã triển khai trong source.** Train ESPCN ×2 từ đầu, khởi tạo từ trọng số hoặc resume, với LR bicubic hay BSRGAN. Có đánh giá PSNR/LPIPS, dự đoán so sánh và xuất kernel INT8.
- **Đã kiểm tra.** `make help`, `make -n` cho sáu tác vụ và `python3 -m ai.run --help` chạy thành công. Bộ đọc TOML nạp được cấu hình cho cả sáu tác vụ. Project Memory đã thiết lập.
- **Còn mở.** Git chỉ theo dõi `.gitkeep` trong `fpga/` và `ai/tests/`. Sự hiện diện của dataset, checkpoint và trọng số cục bộ, cũng như kết quả chạy đầu-cuối, chưa được xác minh trong đợt khảo sát.
- **Bước tiếp theo.** Khi cần xác nhận pipeline AI, kiểm tra đúng dữ liệu và checkpoint theo tác vụ rồi chạy một lượt nhỏ. Khi chuyển sang FPGA, chốt định dạng số và đối chiếu RTL với đầu ra tham chiếu.
