"""Phóng ảnh ×2 và xuất ảnh đối chiếu giữa các phương pháp."""

import csv
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import torch
from PIL import Image, ImageOps

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai.comparison import display_rgb, save_comparison
from ai.dataset import DIV2KTrainDataset, IMAGE_SUFFIXES, image_luma
from ai.metrics import image_quality
from ai.model import ESPCN
from ai.runtime import choose_device, load_weights


ALGORITHMS = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}
QUALITY_COLUMNS = ("psnr_y_db", "ssim_y", "mae_y_8bit")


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


def _open_image(source):
    with Image.open(source) as original:
        return ImageOps.exif_transpose(original)


def _load_model(checkpoint, device):
    model = ESPCN()
    load_weights(model, checkpoint)
    return model.to(device).eval()


def _predict_single(section, source):
    output = Path(section["output_image"])
    if output.exists() and source.samefile(output):
        raise ValueError("Hãy chọn output_image khác ảnh đầu vào.")
    if output.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError("output_image cần có đuôi PNG, JPEG, TIFF, WebP hoặc BMP.")
    device = choose_device(section["device"])
    model = _load_model(section["checkpoint"], device)
    image = _open_image(source)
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


def _png_image(image):
    if image.mode in ("LA", "RGBA"):
        return image
    if "A" in image.getbands() or "transparency" in image.info:
        return image.convert("RGBA")
    if image.mode in ("1", "L", "I", "F") or image.mode.startswith("I;16"):
        return image_luma(image)
    return image.convert("RGB")


def _comparison_methods(section):
    methods = {}
    for name in section["algorithms"]:
        if not isinstance(name, str) or name not in ALGORITHMS:
            choices = ", ".join(ALGORITHMS)
            raise ValueError(f"Thuật toán {name!r} không hợp lệ. Chọn trong {choices}.")
        if name in methods:
            raise ValueError(f"Thuật toán {name!r} bị lặp trong [predict].algorithms.")
        methods[name] = None

    methods["espcn"] = section["checkpoint"]
    used_names = set(methods)
    for name, checkpoint in section["extra_checkpoints"].items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", name):
            raise ValueError(f"Tên checkpoint {name!r} cần dùng chữ, số, gạch ngang hoặc gạch dưới.")
        if name.lower() in used_names:
            raise ValueError(f"Tên phương pháp {name!r} đã được dùng trong bộ so sánh.")
        used_names.add(name.lower())
        methods[name] = checkpoint
    return methods


def _write_comparison(folder, image, reference, methods, device):
    lr_path = folder / "input_lr.png"
    image.save(lr_path)
    panels = [("LR input", lr_path, {})]
    size = (image.width * 2, image.height * 2)
    reference_y = image_luma(display_rgb(reference)) if reference is not None else None
    rows = []
    for name, checkpoint in methods.items():
        if checkpoint is None:
            label, method_device = name.capitalize(), "cpu"
            started = perf_counter()
            result = image.resize(size, ALGORITHMS[name])
        else:
            model = _load_model(checkpoint, device)
            label, method_device = ("ESPCN (main)" if name == "espcn" else name), str(device)
            started = perf_counter()
            result = upscale_image(model, image, device)
        elapsed_ms = (perf_counter() - started) * 1000
        path = folder / f"{name}_x2.png"
        result.save(path)
        scores = {}
        if reference_y is not None:
            scores = image_quality(image_luma(display_rgb(result)), reference_y)
        panels.append((label, path, scores))
        rows.append({
            "method": name, "checkpoint": checkpoint or "", "output": path.name,
            "device": method_device, "width": result.width, "height": result.height,
            "elapsed_ms": f"{elapsed_ms:.3f}", **scores,
        })

    if reference is not None:
        path = folder / "reference_hr.png"
        reference.save(path)
        panels.append(("HR reference", path, {}))

    fields = ("method", "checkpoint", "output", "device", "width", "height", "elapsed_ms")
    with (folder / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=(*fields, *QUALITY_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    save_comparison(panels, folder / "comparison.png")


def _predict_comparison(section, source):
    methods = _comparison_methods(section)
    device = choose_device(section["device"])
    image = _png_image(_open_image(source))
    size = (image.width * 2, image.height * 2)
    reference = None
    if section["reference_image"]:
        reference = _png_image(_open_image(Path(section["reference_image"])))
        if reference.size != size:
            raise ValueError(f"reference_image cần có kích thước {size[0]}×{size[1]} như ảnh SR, "
                             f"ảnh hiện tại là {reference.width}×{reference.height}.")

    output_dir = Path(section["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir, prefix=".predict-") as temporary:
        staging = Path(temporary)
        _write_comparison(staging, image, reference, methods, device)
        run_id = staging.name.removeprefix(".predict-")
        output = output_dir / f"{source.stem[:48]}_{run_id}"
        staging.rename(output)
    print(f"Ảnh vào: {source} ({image.width}×{image.height})")
    print(f"Ảnh ×2: {size[0]}×{size[1]} | Phương pháp: {', '.join(methods)} | ESPCN: {device}")
    print(f"Thư mục kết quả: {output}")
    print(f"Ảnh so sánh: {output / 'comparison.png'}")
    print(f"Số liệu: {output / 'metrics.csv'}")
    return output


def run(config):
    section = config["predict"]
    source = Path(section["input_image"])
    if not source.is_file():
        raise FileNotFoundError(f"Không tìm thấy ảnh đầu vào: {source}")
    if section.get("output_dir"):
        return _predict_comparison(section, source)
    return _predict_single(section, source)


if __name__ == "__main__":
    from ai.run import main
    main(default_mode="predict")
