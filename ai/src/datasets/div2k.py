"""Đọc ảnh HR và tạo cặp patch LR/HR cho ESPCN ×2."""

from concurrent.futures import ThreadPoolExecutor
import random
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ai.src.utils.bsrgan import bsrgan_x2
from ai.src.utils.degradation import downsample_x2, image_luma, image_rgb, to_luma_tensor


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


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
                 patches_per_image=1, patch_size=64, *, lr_degradation="bicubic",
                 bsrgan_probability=0.3):
        if type(patches_per_image) is not int or patches_per_image < 1:
            raise ValueError("patches_per_image phải là số nguyên dương.")
        if type(patch_size) is not int or patch_size < 2 or patch_size % 2:
            raise ValueError("patch_size là cạnh patch HR và phải là số nguyên dương chẵn.")
        if lr_degradation not in ("bicubic", "bsrgan", "mixed"):
            raise ValueError('train.lr_degradation phải là "bicubic", "bsrgan" hoặc "mixed".')
        if not 0 <= bsrgan_probability <= 1:
            raise ValueError("train.bsrgan_probability phải nằm trong [0, 1].")
        self.bsrgan_probability = bsrgan_probability
        self.patches = []
        self.image_paths = image_paths(image_dir, image_pattern, max_images)
        self.patches_per_image = patches_per_image
        self.patch_size = patch_size
        self.lr_degradation = lr_degradation

    def __len__(self):
        return len(self.image_paths) * self.patches_per_image

    def _crop(self, image, rng):
        size = self.patch_size
        if min(image.size) < size:
            raise ValueError(f"Ảnh {image.filename} quá nhỏ để cắt patch_size={size}.")
        left = rng.randint(0, image.width - size)
        top = rng.randint(0, image.height - size)
        return image.crop((left, top, left + size, top + size))

    def prepare_epoch(self, seed, workers):
        """Giải mã mỗi ảnh một lần, giữ các patch nhỏ trong RAM trước khi xáo trộn."""
        def crop_image(index):
            rng = random.Random(f"{seed}:{index}")
            with Image.open(self.image_paths[index]) as image:
                return [self._crop(image, rng) for _ in range(self.patches_per_image)]

        self.patches.clear()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for patches in pool.map(crop_image, range(len(self.image_paths))):
                self.patches.extend(patches)

    def __getitem__(self, index):
        if self.patches:
            patch = self.patches[index]
        else:
            with Image.open(self.image_paths[index // self.patches_per_image]) as image:
                patch = self._crop(image, random)

        hr = image_luma(patch)
        use_bsrgan = self.lr_degradation == "bsrgan"
        if self.lr_degradation == "mixed":
            use_bsrgan = random.random() < self.bsrgan_probability
        if use_bsrgan:
            rng = np.random.default_rng(random.getrandbits(64))
            lr = image_luma(bsrgan_x2(image_rgb(patch), rng))
        else:
            lr = downsample_x2(hr)
        return self.to_tensor(lr), self.to_tensor(hr)

    to_tensor = staticmethod(to_luma_tensor)


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parents[3]
    dataset = DIV2KTrainDataset(project_dir / "dataset" / "DIV2K" / "DIV2K_train_HR")
    train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
    lr_batch, hr_batch = next(iter(train_loader))
    print("Số ảnh gốc:", len(dataset.image_paths))
    print("Số batch mỗi epoch:", len(train_loader))
    print("LR batch:", tuple(lr_batch.shape))
    print("HR batch:", tuple(hr_batch.shape))
