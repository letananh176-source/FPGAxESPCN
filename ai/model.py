# File: /Users/tananh/FPGAxESPCN/ai/model.py
# Mục đích: Định nghĩa mạng ESPCN rút gọn để phóng to kênh Y lên 2 lần.
# Đầu vào: Batch ảnh LR có kích thước (N, 1, H, W).
# Đầu ra: Batch ảnh dự đoán SR có kích thước (N, 1, 2H, 2W).
# Khi chạy trực tiếp: Kiểm tra kích thước đầu ra bằng một batch ảnh DIV2K.

import torch
from torch import nn


class ESPCN(nn.Module):
    def __init__(self):
        super().__init__()

        # Ba lớp tích chập 3×3 theo đề xuất khóa luận.
        # padding=1 giúp giữ nguyên chiều cao và chiều rộng qua mỗi lớp.
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 8, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(8, 4, kernel_size=3, padding=1)

        # Sắp 4 giá trị tại mỗi vị trí thành một ô 2×2 trên ảnh đầu ra.
        self.pixel_shuffle = nn.PixelShuffle(2)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.conv3(x)  # Theo đề xuất, lớp thứ ba không dùng ReLU.
        return self.pixel_shuffle(x)


if __name__ == "__main__":
    from pathlib import Path
    from torch.utils.data import DataLoader
    if __package__:
        from .dataset import DIV2KTrainDataset
    else:
        from dataset import DIV2KTrainDataset

    # Lấy một batch thật bằng bộ đọc dữ liệu đã viết ở bước 9.
    ai_dir = Path(__file__).resolve().parent
    dataset = DIV2KTrainDataset(ai_dir / "data" / "DIV2K_train_HR")
    loader = DataLoader(dataset, batch_size=16)
    lr_batch, hr_batch = next(iter(loader))

    # Chạy thử một lượt từ đầu vào đến đầu ra với trọng số khởi tạo.
    model = ESPCN()
    with torch.no_grad():
        sr_batch = model(lr_batch)

    print("LR - đầu vào:", tuple(lr_batch.shape))
    print("SR - dự đoán:", tuple(sr_batch.shape))
    print("HR - đáp án: ", tuple(hr_batch.shape))
