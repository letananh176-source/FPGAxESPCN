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


def upscale_image(model, image, device):
    if image.mode in ("1", "L", "LA", "I", "F") or image.mode.startswith("I;16"):
        result = upscale_luma(model, image_luma(image), device)
    else:
        luma, cb, cr = image.convert("RGB").convert("YCbCr").split()
        sr = upscale_luma(model, luma, device)
        cb = cb.resize(sr.size, Image.Resampling.BICUBIC)
        cr = cr.resize(sr.size, Image.Resampling.BICUBIC)
        result = Image.merge("YCbCr", (sr, cb, cr)).convert("RGB")

    if "A" in image.getbands() or "transparency" in image.info:
        alpha = image.convert("RGBA").getchannel("A")
        result.putalpha(alpha.resize(result.size, Image.Resampling.BICUBIC))
    return result
