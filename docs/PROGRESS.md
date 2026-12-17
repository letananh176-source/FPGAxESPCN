# Tiến độ · 17/12/2026

`ai/config.toml` và W55_5 dùng MPS, CPU PyTorch 4 luồng. W55_4 vẫn dùng CPU 4 luồng.

## VideoSR và dữ liệu cục bộ

- Đã xóa 900 PNG DIV2K, còn 3.450 PNG DF2K. Train và evaluate mặc định đã chuyển validation sang 40 HR VideoSR. Các cấu hình W55_1–4 vẫn cần DIV2K nếu chạy lại validation.
- PyAV 19.1.0 trong `ai/.venv`. Đã thử `make dataset` trên MP4 360p 30 fps và WebM 720p 60 fps tự tạo, xuất cặp tại 0 và 3 giây, chạy lại bỏ qua. Hiện có ảnh VideoSR video 001. W55_5 dùng 1.550 HR đầu để train, 40 HR từ 001600–001795 để validation; không trùng file. Loader vẫn tự tạo LR, chưa train theo cặp LR/HR có sẵn.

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

- Đã train MPS ngoài sandbox: DF2K MPS đủ 10 epoch, lưu `ai/checkpoints/df2k_mps/`; W55_5 đủ 12 epoch từ W55_4, lưu `ai/checkpoints/w55_5/`. W55_5 best tại epoch 12, validation bicubic 36,4873 dB / LPIPS 0,047459. Đã đối chiếu best với metadata last và xác nhận trọng số khác W55_4.
- [Báo cáo CPU/GPU](reports/CPU_GPU_ESPCN.md) tổng hợp dữ liệu, thời gian và chất lượng. Thời gian ước tính từ mốc ghi tệp: W55_4 khoảng 35 phút, DF2K MPS 22 phút, W55_5 3 phút; khối lượng train khác nhau, chưa tách tốc độ riêng của GPU. Checkpoint và ảnh đầu ra giữ cục bộ.
- Đã sửa predict W55_5 từ checkpoint DF2K sang `checkpoints/w55_5/best.pth`, thêm DF2K MPS để đối chiếu. `make predict CONFIG=ai/config_w55_5.toml` chạy thành công trên MPS với `videoframe_LR.png`. Kết quả và bảng tại `ai/outputs/predict/w55_5/videoframe_LR_k2n9dd88/comparison_report.md`. PSNR / SSIM / LPIPS: W55_5 25,9978 / 0,805023 / 0,146496; W55_4 25,9918 / 0,804998 / 0,146364; DF2K MPS 25,8458 / 0,797653 / 0,142289; bicubic 26,1228 / 0,810916 / 0,167104. W55_5 gần như ngang W55_4 trên ảnh này. Chưa đánh giá lại Set5 hay xác nhận đồng bộ cặp YouTube.
- Tiếp theo: kiểm tra nhiều cặp LR/HR thật cùng khung hình trước khi chọn model cho FPGA. Chưa đo sai số lượng tử hóa, chốt định dạng activation, bias, tích lũy hay xác minh RTL.
