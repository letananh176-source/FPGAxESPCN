# File: /Users/tananh/FPGAxESPCN/ai/dataset.py
# Mục đích: Tạo các cặp ảnh LR–HR từ DIV2K để train ESPCN ×2.
# Đầu vào: Ảnh PNG trong thư mục ai/data/DIV2K_train_HR.
# Đầu ra: Tensor LR (1, 32, 32) và HR (1, 64, 64) trong RAM.
# Khi chạy trực tiếp: Lấy thử một batch gồm 16 cặp và in kích thước.

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class DIV2KTrainDataset(Dataset):
    def __init__(self, image_dir):
        # Lưu danh sách đường dẫn ảnh. Mỗi ảnh được mở khi cần lấy mẫu.
        self.image_paths = sorted(Path(image_dir).glob("*.png"))

        if not self.image_paths:
            raise FileNotFoundError(f"Không tìm thấy ảnh PNG trong {image_dir}")

    def __len__(self):
        # Mỗi epoch lấy một vùng từ mỗi ảnh gốc.
        return len(self.image_paths)

    def __getitem__(self, index):
        # Cắt ngẫu nhiên một vùng 64×64 nằm trọn trong ảnh gốc.
        with Image.open(self.image_paths[index]) as img:
            left = random.randint(0, img.width - 64)
            top = random.randint(0, img.height - 64)
            patch = img.crop((left, top, left + 64, top + 64))

        # HR là đáp án. LR là đầu vào được thu nhỏ từ chính đáp án đó.
        hr = patch.convert("YCbCr").getchannel("Y")
        lr = hr.resize((32, 32), Image.Resampling.BICUBIC)

        return self.to_tensor(lr), self.to_tensor(hr)

    @staticmethod
    def to_tensor(image):
        # Đổi mức sáng từ 0–255 sang 0–1.
        pixels = np.array(image, dtype=np.float32) / 255.0

        # Thêm chiều kênh: (cao, rộng) → (1, cao, rộng).
        return torch.from_numpy(pixels).unsqueeze(0)


# Phần này chạy khi sếp bấm ▶ trực tiếp trong file dataset.py.
if __name__ == "__main__":
    # File dataset.py nằm trong ai/, nên tìm thư mục data từ đây.
    ai_dir = Path(__file__).resolve().parent
    dataset = DIV2KTrainDataset(ai_dir / "data" / "DIV2K_train_HR")

    # Xáo trộn thứ tự ảnh và gom 16 cặp LR–HR vào mỗi batch.
    train_loader = DataLoader(dataset, batch_size=16, shuffle=True)

    # Lấy thử batch đầu tiên.
    lr_batch, hr_batch = next(iter(train_loader))

    print("Số ảnh gốc:", len(dataset))
    print("Số batch mỗi epoch:", len(train_loader))
    print("LR batch:", tuple(lr_batch.shape))
    print("HR batch:", tuple(hr_batch.shape))