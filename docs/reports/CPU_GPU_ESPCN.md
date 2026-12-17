# Huấn luyện ESPCN: từ CPU sang GPU Apple M3

Ban đầu, W55_4 được train trên CPU từ checkpoint W55_2. Sau đó chuyển sang GPU qua PyTorch MPS: chạy thêm DF2K MPS từ đầu và fine-tune W55_5 từ W55_4 trên ảnh video, rồi so sánh cùng một khung hình 360p → 720p.

| Lượt train | Thiết bị | Tập dữ liệu | Epoch | Tổng patch được học | Thời gian xấp xỉ |
| --- | --- | --- | ---: | ---: | ---: |
| W55_4 | CPU, 4 luồng | DF2K: 3.450 ảnh | 30 | 828.000 | 35 phút |
| DF2K MPS | GPU M3 | DF2K: 3.450 ảnh | 10 | 34.500 | 22 phút |
| W55_5 | GPU M3 | VideoSR: 1.550 ảnh | 12 | 148.800 | 3 phút |

Thời gian ước tính theo mốc tạo thư mục checkpoint và lưu `last.pth`, chưa gồm khởi tạo. W55_5 hoàn thành nhanh hơn W55_4 khoảng 12 lần, đồng thời học ít patch hơn 5,6 lần, tăng batch từ 16 lên 32 và giảm BSRGAN từ 30% xuống 15%. Đây là mức chênh lệch của cả lượt chạy, chưa tách riêng phần tăng tốc do GPU. Đọc ảnh và tạo LR vẫn chạy trên CPU.

Kết quả trên cùng cặp ảnh video, đầu ra 1280×720:

| Phương pháp | PSNR Y (dB) ↑ | SSIM Y ↑ | LPIPS RGB ↓ |
| --- | ---: | ---: | ---: |
| Bicubic | **26,1228** | **0,81092** | 0,16710 |
| W55_4 | 25,9918 | 0,80500 | 0,14636 |
| W55_5 | 25,9978 | 0,80502 | 0,14650 |
| DF2K MPS | 25,8458 | 0,79765 | **0,14229** |

W55_5 đạt chất lượng gần W55_4 với lượt fine-tune khoảng 3 phút; PSNR tăng nhẹ 0,006 dB. DF2K MPS có LPIPS tốt nhất trên ảnh này. Cặp LR/HR YouTube chưa được xác nhận đồng bộ tuyệt đối.

**GPU giúp mở thêm ngân sách thời gian để thử dữ liệu, số epoch và cấu hình nhằm tìm chất lượng tốt hơn.** Chất lượng cải thiện thông qua các lựa chọn huấn luyện đó; kết quả hiện tại chưa cho thấy W55_5 vượt rõ W55_4.

Nguồn: [cấu hình W55_4](../../ai/config_w55_4.toml), [DF2K MPS](../../ai/config.toml) và [W55_5](../../ai/config_w55_5.toml). CSV gốc lưu cục bộ tại `ai/outputs/predict/w55_5/videoframe_LR_k2n9dd88/metrics.csv`.
