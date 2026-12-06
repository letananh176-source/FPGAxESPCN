"""Đo ảnh 8 bit trên kênh độ sáng Y."""

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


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
