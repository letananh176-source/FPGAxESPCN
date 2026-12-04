"""Đọc ảnh HR và tạo cặp patch LR/HR cho ESPCN ×2."""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def image_luma(image):
    """Đưa ảnh về kênh độ sáng 8 bit mà mạng ESPCN dùng làm đầu vào."""
    if image.mode.startswith("I;16"):
        # 0…65535 → 0…255, làm tròn trước khi đưa về uint8.
        pixels = np.asarray(image, dtype=np.uint32)
        return Image.fromarray(((pixels + 128) // 257).astype(np.uint8))
    if image.mode in {"1", "L", "LA", "I", "F"}:
        return image.convert("L")
    return image.convert("RGB").convert("YCbCr").getchannel("Y")


def image_paths(image_dir, image_pattern, max_images=0):
    """Lấy tối đa max_images ảnh theo thứ tự tên; 0 dùng tất cả ảnh khớp mẫu."""
    directory = Path(image_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {directory}")
    if type(max_images) is not int or max_images < 0:
        raise ValueError("max_images phải là số nguyên từ 0 trở lên.")
    if not image_pattern or Path(image_pattern).is_absolute():
        raise ValueError("image_pattern cần là mẫu tương đối, ví dụ *.png hoặc **/*.jpg.")

    paths = sorted(
        path for path in directory.glob(image_pattern)
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
    )
    if not paths:
        raise FileNotFoundError(f"Không tìm thấy ảnh khớp {image_pattern!r} trong {directory}")
    return paths[:max_images] if max_images else paths


class DIV2KTrainDataset(Dataset):
    """Mỗi ảnh HR cung cấp patches_per_image vùng cắt ngẫu nhiên trong mỗi epoch."""

    def __init__(self, image_dir, image_pattern="*.png", max_images=0,
                 patches_per_image=1, patch_size=64):
        if type(patches_per_image) is not int or patches_per_image < 1:
            raise ValueError("patches_per_image phải là số nguyên dương.")
        if type(patch_size) is not int or patch_size < 2 or patch_size % 2:
            raise ValueError("patch_size là cạnh patch HR và phải là số nguyên dương chẵn.")
        self.image_paths = image_paths(image_dir, image_pattern, max_images)
        self.patches_per_image = patches_per_image
        self.patch_size = patch_size

    def __len__(self):
        return len(self.image_paths) * self.patches_per_image

    def __getitem__(self, index):
        path = self.image_paths[index // self.patches_per_image]
        size = self.patch_size
        with Image.open(path) as image:
            if min(image.size) < size:
                raise ValueError(
                    f"Ảnh {path} có kích thước {image.width}×{image.height}, "
                    f"quá nhỏ để cắt patch_size={size}."
                )
            left = random.randint(0, image.width - size)
            top = random.randint(0, image.height - size)
            patch = image.crop((left, top, left + size, top + size))

        hr = image_luma(patch)
        lr = hr.resize((size // 2, size // 2), Image.Resampling.BICUBIC)
        return self.to_tensor(lr), self.to_tensor(hr)

    @staticmethod
    def to_tensor(image):
        pixels = np.array(image, dtype=np.float32) / 255.0
        return torch.from_numpy(pixels).unsqueeze(0)


if __name__ == "__main__":
    ai_dir = Path(__file__).resolve().parent
    dataset = DIV2KTrainDataset(ai_dir / "data" / "DIV2K_train_HR")
    train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
    lr_batch, hr_batch = next(iter(train_loader))
    print("Số ảnh gốc:", len(dataset.image_paths))
    print("Số batch mỗi epoch:", len(train_loader))
    print("LR batch:", tuple(lr_batch.shape))
    print("HR batch:", tuple(hr_batch.shape))
