"""Phóng toàn bộ ảnh đầu vào ×2 bằng trọng số ESPCN đã chọn."""

from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import torch
from PIL import Image, ImageOps

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai.dataset import DIV2KTrainDataset, IMAGE_SUFFIXES, image_luma
from ai.model import ESPCN
from ai.runtime import choose_device, load_weights


@torch.inference_mode()
def upscale_luma(model, luma, device):
    """Nhận kênh Y 8 bit và trả về kênh Y dự đoán ở kích thước ×2."""
    batch = DIV2KTrainDataset.to_tensor(luma).unsqueeze(0).to(device)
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


def run(config):
    section = config["predict"]
    source = Path(section["input_image"])
    output = Path(section["output_image"])
    if not source.is_file():
        raise FileNotFoundError(f"Không tìm thấy ảnh đầu vào: {source}")
    if output.exists() and source.samefile(output):
        raise ValueError("Hãy chọn output_image khác ảnh đầu vào.")
    if output.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError("output_image cần có đuôi PNG, JPEG, TIFF, WebP hoặc BMP.")
    device = choose_device(section["device"])
    model = ESPCN()
    load_weights(model, section["checkpoint"])
    model.to(device).eval()
    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original)
        result = upscale_image(model, image, device)
    if "A" in result.getbands() and output.suffix.lower() in {".jpg", ".jpeg", ".bmp"}:
        background = Image.new("RGB", result.size, "white")
        background.paste(result.convert("RGB"), mask=result.getchannel("A"))
        result = background
        print("Vùng trong suốt được ghép lên nền trắng cho định dạng đầu ra.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=output.suffix, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        result.save(temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Checkpoint: {section['checkpoint']} | Thiết bị: {device}")
    print(f"Ảnh vào: {source} ({image.width}×{image.height})")
    print(f"Ảnh ×2: {output} ({result.width}×{result.height})")
    return output


if __name__ == "__main__":
    from ai.run import main
    main(default_mode="predict")
