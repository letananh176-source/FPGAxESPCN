"""Phóng ảnh hoặc kênh Y bằng mô hình ESPCN ×2."""

import torch
from PIL import Image

from ai.src.utils.degradation import image_luma, to_luma_tensor


@torch.inference_mode()
def upscale_luma(model, luma, device):
    """Nhận kênh Y 8 bit và trả về kênh Y dự đoán ở kích thước ×2."""
    batch = to_luma_tensor(luma).unsqueeze(0).to(device)
    result = model(batch)[0, 0]
    pixels = (result.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    return Image.fromarray(pixels)


def restore_chroma(luma, cb, cr):
    """Ghép kênh Y đã phóng với hai kênh màu nội suy bicubic từ LR."""
    cb = cb.resize(luma.size, Image.Resampling.BICUBIC)
    cr = cr.resize(luma.size, Image.Resampling.BICUBIC)
    return Image.merge("YCbCr", (luma, cb, cr)).convert("RGB")


def upscale_image(model, image, device):
    if image.mode in ("1", "L", "LA", "I", "F") or image.mode.startswith("I;16"):
        result = upscale_luma(model, image_luma(image), device)
    else:
        luma, cb, cr = image.convert("RGB").convert("YCbCr").split()
        result = restore_chroma(upscale_luma(model, luma, device), cb, cr)

    if "A" in image.getbands() or "transparency" in image.info:
        alpha = image.convert("RGBA").getchannel("A")
        result.putalpha(alpha.resize(result.size, Image.Resampling.BICUBIC))
    return result
