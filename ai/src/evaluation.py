"""Chọn ảnh HR và đánh giá PSNR trên kênh Y cùng LPIPS trên RGB."""

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageOps

from ai.src.datasets.div2k import image_paths
from ai.src.inference import restore_chroma, upscale_luma
from ai.src.utils.degradation import downsample_x2, image_luma, image_rgb
from ai.src.utils.metrics import LPIPSMetric, psnr


class Scores(NamedTuple):
    psnr: float
    lpips: float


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


def _reference_crop(path, width, height):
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
        return image.crop((left, top, left + width, top + height))


def reference_luma(path, width, height):
    return image_luma(_reference_crop(path, width, height))


def score_model(model, paths, device, section, *, lpips_metric=None, report_bicubic=False):
    width, height = section["crop_width"], section["crop_height"]
    if lpips_metric is None:
        lpips_metric = LPIPSMetric(device)
    model.eval()
    espcn_scores = []
    bicubic_scores = []
    for path in paths:
        crop = _reference_crop(path, width, height)
        hr_rgb = image_rgb(crop)
        hr_y = image_luma(crop)
        lr_y = downsample_x2(hr_y)
        _, hr_cb, hr_cr = hr_rgb.convert("YCbCr").split()
        lr_cb, lr_cr = downsample_x2(hr_cb), downsample_x2(hr_cr)

        espcn_y = upscale_luma(model, lr_y, device)
        espcn = Scores(psnr(espcn_y, hr_y), lpips_metric(restore_chroma(espcn_y, lr_cb, lr_cr), hr_rgb))
        espcn_scores.append(espcn)
        if report_bicubic:
            bicubic_y = lr_y.resize(hr_y.size, Image.Resampling.BICUBIC)
            bicubic = Scores(psnr(bicubic_y, hr_y), lpips_metric(restore_chroma(bicubic_y, lr_cb, lr_cr), hr_rgb))
            bicubic_scores.append(bicubic)
            print(f"{path.name} | ESPCN: PSNR {espcn.psnr:.2f} dB, LPIPS {espcn.lpips:.4f} | "
                  f"Bicubic: PSNR {bicubic.psnr:.2f} dB, LPIPS {bicubic.lpips:.4f}")

    mean_espcn = Scores(*map(float, np.mean(espcn_scores, axis=0)))
    if report_bicubic:
        mean_bicubic = Scores(*map(float, np.mean(bicubic_scores, axis=0)))
        print(f"Số ảnh đã đánh giá: {len(paths)}")
        print(f"PSNR trung bình ESPCN: {mean_espcn.psnr:.2f} dB")
        print(f"PSNR trung bình bicubic: {mean_bicubic.psnr:.2f} dB")
        if math.isinf(mean_bicubic.psnr) and math.isinf(mean_espcn.psnr):
            print("Cả hai giá trị PSNR trung bình đều vô hạn.")
        else:
            print(f"Chênh lệch PSNR ESPCN − bicubic: {mean_espcn.psnr - mean_bicubic.psnr:+.2f} dB")
        print(f"LPIPS trung bình ESPCN: {mean_espcn.lpips:.4f}")
        print(f"LPIPS trung bình bicubic: {mean_bicubic.lpips:.4f}")
    return mean_espcn
