"""Đo PSNR trên kênh Y với cùng quy trình cho validation và evaluate."""

import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai.dataset import image_luma, image_paths
from ai.model import ESPCN
from ai.runtime import choose_device, load_weights
from ai.scripts.predict import upscale_luma


def psnr(prediction, reference):
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    mse = np.mean(error ** 2)
    return math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def validation_paths(section):
    """image chọn một ảnh HR cụ thể, còn images_dir cho phép lọc cả tập."""
    if section["image"]:
        image = Path(section["image"])
        if not image.is_file():
            raise FileNotFoundError(f"Không tìm thấy ảnh để đo: {image}")
        return [image]

    paths = image_paths(section["images_dir"], section["image_pattern"])
    first, last, limit = (section[key] for key in ("first_id", "last_id", "max_images"))
    if any(type(value) is not int or value < 0 for value in (first, last, limit)):
        raise ValueError("first_id, last_id và max_images phải là số nguyên từ 0 trở lên.")
    if first and last and first > last:
        raise ValueError("first_id phải nhỏ hơn hoặc bằng last_id.")
    if first or last:
        paths = [
            path for path in paths if path.stem.isdecimal()
            and int(path.stem) >= first and (not last or int(path.stem) <= last)
        ]
    if not paths:
        raise ValueError("Không có ảnh khớp khoảng first_id và last_id đã chọn.")
    return paths[:limit] if limit else paths


def reference_luma(path, width, height):
    if any(type(value) is not int or value < 0 or value % 2 for value in (width, height)):
        raise ValueError("crop_width và crop_height phải là số nguyên chẵn từ 0 trở lên.")
    if (width == 0) != (height == 0):
        raise ValueError("Đặt cả crop_width và crop_height về 0 để đo toàn ảnh.")
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original)
        if width == height == 0:
            # Với ảnh có kích thước lẻ, bỏ cột hoặc hàng cuối để chia hết cho 2.
            width = image.width - image.width % 2
            height = image.height - image.height % 2
        if not (2 <= width <= image.width and 2 <= height <= image.height):
            raise ValueError(
                f"Ảnh {path} có kích thước {image.width}×{image.height}, "
                f"không đủ cho vùng đo {width}×{height}. "
                "Chọn crop nhỏ hơn hoặc đặt hai kích thước về 0 để đo toàn ảnh."
            )
        left = (image.width - width) // 2
        top = (image.height - height) // 2
        crop = image.crop((left, top, left + width, top + height))
        return image_luma(crop)


def score_model(model, paths, device, section, *, report_bicubic=False):
    width, height = section["crop_width"], section["crop_height"]
    model.eval()
    espcn_scores = []
    bicubic_scores = []
    for path in paths:
        hr = reference_luma(path, width, height)
        lr = hr.resize((hr.width // 2, hr.height // 2), Image.Resampling.BICUBIC)
        predicted = upscale_luma(model, lr, device)
        espcn_score = psnr(predicted, hr)
        espcn_scores.append(espcn_score)
        if report_bicubic:
            bicubic_score = psnr(lr.resize(hr.size, Image.Resampling.BICUBIC), hr)
            bicubic_scores.append(bicubic_score)
            print(f"{path.name} | ESPCN: {espcn_score:.2f} dB | Bicubic: {bicubic_score:.2f} dB")

    mean_espcn = float(np.mean(espcn_scores))
    if report_bicubic:
        mean_bicubic = float(np.mean(bicubic_scores))
        print(f"Số ảnh đã đánh giá: {len(paths)}")
        print(f"PSNR trung bình ESPCN: {mean_espcn:.2f} dB")
        print(f"PSNR trung bình bicubic: {mean_bicubic:.2f} dB")
        if math.isinf(mean_bicubic) and math.isinf(mean_espcn):
            print("Cả hai giá trị PSNR trung bình đều vô hạn.")
        else:
            print(f"Chênh lệch ESPCN − bicubic: {mean_espcn - mean_bicubic:+.2f} dB")
    return mean_espcn


def run(config, *, section_name="evaluate"):
    section = config[section_name]
    paths = validation_paths(section)
    device = choose_device(section["device"])
    model = ESPCN()
    load_weights(model, section["checkpoint"])
    model.to(device)
    print(f"Checkpoint: {section['checkpoint']} | Thiết bị: {device}")
    return score_model(model, paths, device, section, report_bicubic=True)


if __name__ == "__main__":
    from ai.run import main
    main(default_mode="evaluate")
