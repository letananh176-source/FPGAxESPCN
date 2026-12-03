<!-- File: /Users/tananh/FPGAxESPCN/README.md
Mục đích: Tra cứu cách điều khiển số epoch, chọn checkpoint, đo PSNR và xem ảnh của project FPGAxESPCN. -->

# FPGAxESPCN — Hướng dẫn điều khiển huấn luyện và đánh giá

Các đường dẫn dưới đây tính từ thư mục project `~/FPGAxESPCN`. Trong VS Code, dùng **⌘ F** để tìm đoạn code theo tên biến. Lưu bằng **⌘ S** trước khi chạy.

## 1. Muốn train 10 hay 100 epoch?

Mở **`ai/train_more.py`**, tìm `for epoch in range(2, 11):`. Python lấy từ số đầu đến **trước** số cuối. Epoch 1 đã được huấn luyện và lưu bởi `train.py`.

| Mục tiêu | Checkpoint nạp lúc bắt đầu | Vòng lặp | Số epoch train thêm |
|---|---|---|---:|
| Từ epoch 1 đến hết epoch 10 | `espcn_x2_epoch_01.pth` | `range(2, 11)` | 9 |
| Từ epoch 1 đến hết epoch 100 | `espcn_x2_epoch_01.pth` | `range(2, 101)` | 99 |
| **Từ kết quả epoch 10 hiện tại đến hết epoch 100** | **Bản lưu riêng của epoch 10** | **`range(11, 101)`** | **90** |

**Epoch** là một lượt qua bộ train. Với 800 ảnh, một vùng cắt mỗi ảnh và batch 16, một epoch có 50 lần cập nhật weight và bias. Đánh giá 100 ảnh validation là một lượt đo chất lượng, không làm tăng số epoch.

### Ví dụ thực tế: tiếp tục từ epoch 10 đang có

Terminal của lượt chạy hiện tại xác nhận **checkpoint tốt nhất thuộc epoch 10**. Trong VS Code, nhân bản `ai/checkpoints/espcn_x2_best.pth` và đặt tên bản sao là `espcn_x2_epoch_10.pth`. File `.pth` hiện chỉ chứa tham số mạng; tên `best` tự nó không cho biết epoch.

Trong `train_more.py`, sửa **cả năm vị trí** sau. Các dòng nằm ở những chỗ khác nhau trong hàm `main()`.

| Tìm | Thay bằng |
|---|---|
| `first_path = checkpoints / "espcn_x2_epoch_01.pth"` | `first_path = checkpoints / "espcn_x2_epoch_10.pth"` |
| `best_path = checkpoints / "espcn_x2_best.pth"` | `best_path = checkpoints / "espcn_x2_best_ep10_100.pth"` |
| `best_epoch = 1` | `best_epoch = 10` |
| `Epoch 01` trong dòng in PSNR ban đầu | `Epoch 10` |
| `for epoch in range(2, 11):` | `for epoch in range(11, 101):` |

Giữ dòng `best_psnr = validate(model, valid_paths, device)` để chấm lại checkpoint xuất phát trên cùng tập ảnh. Script in kết quả ban đầu của epoch 10, sau đó train epoch 11 đến 100. File `espcn_x2_best_ep10_100.pth` giữ bộ tham số đạt PSNR validation cao nhất trong các epoch 10–100. Xem dòng **Checkpoint tốt nhất** để biết epoch thắng.

**Khi bấm chạy lại:** Script nạp file ở `first_path` và tạo mới Adam. Nó có thể học tiếp từ weight đã lưu. Muốn tiếp tục chính xác từ lần cập nhật cuối của một lượt bị ngắt, checkpoint phải lưu thêm epoch hiện hành, trọng số cuối và trạng thái optimizer. Script hiện tại chỉ lưu trọng số tốt nhất.

## 2. Chọn hai kết quả để so bằng PSNR

Mở **`ai/evaluate.py`**. Mỗi ảnh validation cung cấp một vùng HR 640×480; từ đó script tạo LR 320×240. Cả ESPCN và bicubic đều nhận cùng LR. Mỗi kết quả được chấm riêng với cùng HR, rồi lấy trung bình điểm PSNR của từng ảnh.

| Muốn đo | Sửa gì? |
|---|---|
| Bicubic và ESPCN epoch 1 | Chọn `checkpoint = ai_dir / "checkpoints" / "espcn_x2_epoch_01.pth"` |
| Bicubic và ESPCN tốt nhất đến epoch 100 | Đổi tên file ở dòng trên thành `espcn_x2_best_ep10_100.pth` |
| So hai checkpoint ESPCN | Chạy `evaluate.py` hai lần, mỗi lần chọn một checkpoint. Giữ nguyên ảnh, vùng cắt và nội suy rồi so hai dòng PSNR trung bình ESPCN. |
| So với bilinear thay cho bicubic | Ở dòng **phóng lên** `bicubic = lr.resize(hr.size, Image.Resampling.BICUBIC)`, đổi phương pháp thành `Image.Resampling.BILINEAR`. Đổi tên biến và nhãn kết quả tương ứng để báo cáo đúng tên phương pháp. |

**Có hai lệnh resize khác nhiệm vụ.** Lệnh `lr = hr.resize((320, 240), ...)` tạo ảnh đầu vào. Lệnh `bicubic = lr.resize(hr.size, ...)` tạo đối chứng. Khi chỉ đổi phương pháp đối chứng, hãy sửa lệnh thứ hai. Với cùng tập ảnh và cách xử lý, điểm bicubic sẽ giống nhau khi đổi checkpoint.

**Cách đọc điểm:** `PSNR ESPCN − PSNR bicubic` dương nghĩa là ESPCN có PSNR trung bình cao hơn; âm nghĩa là bicubic cao hơn. Lấy độ chênh từ log vì các điểm hiển thị đã làm tròn.

### Chốt đúng 100 ảnh khi báo cáo

Lượt đo từng hiện **101 ảnh**. Để chấm đúng tập 0801–0900 và có thể lặp lại phép đo, dùng cùng danh sách trong cả hai file:

- Trong `evaluate.py`, sau khi khai báo `valid_dir`, đặt `image_paths = [valid_dir / f"{i:04d}.png" for i in range(801, 901)]`.
- Trong `train_more.py`, đặt `valid_dir = ai_dir / "data" / "DIV2K_valid_HR"`, rồi `valid_paths = [valid_dir / f"{i:04d}.png" for i in range(801, 901)]`.

Chạy lại đánh giá checkpoint cũ để lấy mốc trên đúng 100 ảnh. Ghi vào báo cáo **PSNR trung bình trên vùng giữa 640×480, kênh Y, của 100 ảnh validation**. Muốn chạy thử một ảnh, dùng `range(801, 802)` trong `evaluate.py`, rồi khôi phục đủ 100 trước khi lấy số liệu.

## 3. Những chỗ thường đổi

| Muốn chỉnh | File và biến cần tìm | Tác dụng |
|---|---|---|
| Số cặp ảnh mỗi lần cập nhật | `ai/train_more.py` → `DataLoader(..., batch_size=16, ...)` | Với 800 mẫu, batch 16 cho 50 lần cập nhật/epoch; batch 8 cho 100 lần. Nếu train epoch 1 với cấu hình mới, chỉnh thêm trong `train.py`. |
| Learning rate | `ai/train_more.py` → `torch.optim.Adam(model.parameters(), lr=0.001)` | Điều chỉnh độ lớn bước cập nhật. Ghi giá trị đã dùng vào báo cáo nếu thay đổi. |
| Kiến trúc ESPCN | `ai/model.py` → `conv1`, `conv2`, `conv3`, `PixelShuffle` | Checkpoint hiện tại dùng ba lớp 3×3, kênh 1→16→8→4, hệ số ×2. Thay đổi kích thước lớp sẽ ảnh hưởng khả năng nạp checkpoint. |
| Ảnh phóng thử | `ai/preview_sr.py` → `image_path` | Chọn ảnh HR để tạo ví dụ LR/SR/HR; dùng cùng ảnh khi đối chiếu các epoch. |
| Trọng số và nơi lưu ảnh thử | `ai/preview_sr.py` → `checkpoint`, `output_dir` | Ví dụ nạp checkpoint tốt nhất mới và lưu ở `ai/samples/preview_best_ep10_100/`. |
| Bộ tham số muốn xem | `ai/inspect_weights.py` → `checkpoint` | In weight và bias từ đúng checkpoint đã chọn. |

## 4. Chạy từ Terminal trên Mac

Sau khi lưu các thay đổi, chạy từng lệnh theo mục đích:

```bash
cd ~/FPGAxESPCN/ai
source .venv/bin/activate
python train_more.py       # Train tiếp và chọn checkpoint tốt nhất
python evaluate.py         # Đo checkpoint đã chọn trong evaluate.py
python preview_sr.py       # Xuất ảnh với checkpoint đã chọn trong preview_sr.py
```

Mỗi script có biến `checkpoint` hoặc đường dẫn riêng. Sau khi train xong, chọn cùng file trọng số trong `evaluate.py` và `preview_sr.py` để số liệu và ảnh minh họa trong báo cáo thuộc cùng một mô hình.
