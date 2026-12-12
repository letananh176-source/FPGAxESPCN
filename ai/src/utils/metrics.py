"""Đo độ chính xác trên kênh Y và độ tương đồng cảm nhận trên RGB."""

import math

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch.nn.functional import pad

from ai.src.utils.degradation import image_rgb


class LPIPSMetric:
    """Tái sử dụng LPIPS AlexNet v0.1 cho các cặp SR và HR trong một lượt đo."""

    def __init__(self, device):
        try:
            from lpips import LPIPS
        except ImportError as exc:
            raise RuntimeError(
                "Cần cài LPIPS bằng ai/.venv/bin/python -m pip install -r ai/requirements.txt."
            ) from exc
        try:
            self.model = LPIPS(net="alex", version="0.1", verbose=False)
        except OSError as exc:
            raise RuntimeError(f"Không nạp được trọng số AlexNet cho LPIPS: {exc}") from exc
        self.device = device
        self.model.to(device).eval().requires_grad_(False)

    def _input_tensor(self, image):
        rgb = image if image.mode == "RGB" else image_rgb(image)
        pixels = np.array(rgb, dtype=np.float32) / 127.5 - 1.0
        batch = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(self.device)
        # Các lớp pooling của AlexNet cần mỗi cạnh có ít nhất 31 pixel.
        extra_width = max(0, 31 - image.width)
        extra_height = max(0, 31 - image.height)
        if extra_width or extra_height:
            left, top = extra_width // 2, extra_height // 2
            batch = pad(batch, (left, extra_width - left, top, extra_height - top), mode="replicate")
        return batch

    @torch.inference_mode()
    def __call__(self, prediction, reference):
        if prediction.size != reference.size:
            raise ValueError("LPIPS cần ảnh SR và HR tham chiếu có cùng kích thước.")
        score = self.model(self._input_tensor(prediction), self._input_tensor(reference)).item()
        if not math.isfinite(score):
            raise ValueError("LPIPS không hữu hạn. Kiểm tra cặp ảnh SR và HR tham chiếu.")
        return score


def psnr(prediction, reference):
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    mse = np.mean(error ** 2)
    return math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def _ssim(prediction, reference):
    # Cửa sổ Gaussian 11×11, thu nhỏ cho ảnh có cạnh ngắn hơn 11 pixel.
    radius = min(5, (min(prediction.shape) - 1) // 2)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / 1.5) ** 2)
    kernel /= kernel.sum()

    def average(array):
        rows = np.einsum("...i,i->...", sliding_window_view(array, kernel.size, axis=1), kernel)
        return np.einsum("...i,i->...", sliding_window_view(rows, kernel.size, axis=0), kernel)

    mean_x, mean_y = average(prediction), average(reference)
    mean_x2, mean_y2, mean_xy = mean_x ** 2, mean_y ** 2, mean_x * mean_y
    variance_x = average(prediction ** 2) - mean_x2
    variance_y = average(reference ** 2) - mean_y2
    covariance = average(prediction * reference) - mean_xy
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    similarity = ((2 * mean_xy + c1) * (2 * covariance + c2)
                  / ((mean_x2 + mean_y2 + c1) * (variance_x + variance_y + c2)))
    return float(np.mean(similarity))


def image_quality(prediction, reference):
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    return {
        "psnr_y_db": psnr(prediction, reference),
        "ssim_y": _ssim(prediction, reference),
        "mae_y_8bit": float(np.mean(np.abs(prediction - reference))),
    }
