"""Chuẩn hóa kênh Y và tạo ảnh LR ×2 bằng bicubic."""

import numpy as np
import torch
from PIL import Image


GRAYSCALE_MODES = {"1", "L", "LA", "I", "F"}


def image_luma(image):
    """Đưa ảnh về kênh độ sáng 8 bit mà mạng ESPCN dùng làm đầu vào."""
    if image.mode.startswith("I;16"):
        # 0…65535 → 0…255, làm tròn trước khi đưa về uint8.
        pixels = np.asarray(image, dtype=np.uint32)
        return Image.fromarray(((pixels + 128) // 257).astype(np.uint8))
    if image.mode in GRAYSCALE_MODES:
        return image.convert("L")
    return image.convert("RGB").convert("YCbCr").getchannel("Y")


def image_rgb(image):
    """Chuyển sang RGB 8 bit, dùng cùng chuẩn hóa mức xám như image_luma."""
    if image.mode.startswith("I;16") or image.mode in GRAYSCALE_MODES:
        image = image_luma(image)
    return image.convert("RGB")


def downsample_x2(image):
    return image.resize((image.width // 2, image.height // 2), Image.Resampling.BICUBIC)


def to_luma_tensor(image):
    pixels = np.array(image, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).unsqueeze(0)
