# File: /Users/tananh/FPGAxESPCN/ai/evaluate.py
# Mục đích: So sánh PSNR của ESPCN sau 1 epoch với nội suy bicubic ×2.
# Đầu vào: ai/data/DIV2K_valid_HR/ và ai/checkpoints/espcn_x2_epoch_01.pth
# Đầu ra: In PSNR của ảnh 0801 và PSNR trung bình của tập validation ra Terminal.

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import ESPCN


def psnr(prediction, reference):
    # Cả hai ảnh đều có mức sáng từ 0 đến 255.
    # Đổi sang số thực trước khi trừ để tính đúng cả sai số âm.
    error = prediction.astype(np.float64) - reference.astype(np.float64)
    mse = np.mean(error ** 2)

    if mse == 0:
        return math.inf
    return 10 * math.log10(255 ** 2 / mse)


def main():
    ai_dir = Path(__file__).resolve().parent
    valid_dir = ai_dir / "data" / "DIV2K_valid_HR"
    checkpoint = ai_dir / "checkpoints" / "espcn_x2_best.pth"

    image_paths = sorted(valid_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"Không tìm thấy ảnh PNG trong {valid_dir}")

    # Nạp đúng bộ trọng số đã dùng để tạo ảnh con chim ở bước trước
    model = ESPCN()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()

    espcn_scores = []
    bicubic_scores = []

    with torch.inference_mode():
        for index, path in enumerate(image_paths, start=1):
            # Cắt cố định vùng giữa ảnh để lần sau đánh giá đúng cùng một vùng.
            with Image.open(path) as img:
                left = (img.width - 640) // 2
                top = (img.height - 480) // 2
                patch = img.crop((left, top, left + 640, top + 480))
                hr = patch.convert("YCbCr").getchannel("Y")

            lr = hr.resize((320, 240), Image.Resampling.BICUBIC)

            # Cách 1: phóng LR bằng bicubic.
            bicubic = lr.resize(hr.size, Image.Resampling.BICUBIC)

            # Cách 2: đưa cùng ảnh LR vào ESPCN.
            pixels = np.array(lr, dtype=np.float32) / 255.0
            lr_tensor = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)
            sr = model(lr_tensor)[0, 0]

            # Đổi SR về ảnh 8 bit giống bước lưu PNG trong preview_sr.py.
            sr_pixels = (sr.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
            hr_pixels = np.asarray(hr)

            espcn_db = psnr(sr_pixels, hr_pixels)
            bicubic_db = psnr(np.asarray(bicubic), hr_pixels)
            espcn_scores.append(espcn_db)
            bicubic_scores.append(bicubic_db)

            if path.stem == "0801":
                print(f"Ảnh 0801 | ESPCN: {espcn_db:.2f} dB | "
                      f"Bicubic: {bicubic_db:.2f} dB")

            if index % 20 == 0:
                print(f"Đã đánh giá {index}/{len(image_paths)} ảnh")

    mean_espcn = np.mean(espcn_scores)
    mean_bicubic = np.mean(bicubic_scores)

    print(f"\nSố ảnh đã đánh giá: {len(image_paths)}")
    print(f"PSNR trung bình ESPCN:   {mean_espcn:.2f} dB")
    print(f"PSNR trung bình bicubic: {mean_bicubic:.2f} dB")
    print(f"Chênh lệch ESPCN − bicubic: {mean_espcn - mean_bicubic:+.2f} dB")


if __name__ == "__main__":
    main()