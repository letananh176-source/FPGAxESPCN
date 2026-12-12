"""Suy giảm ảnh ×2 theo bản train công khai BSRGAN của Zhang và cộng sự.

Tham chiếu: https://github.com/cszn/BSRGAN/blob/main/utils/utils_blindsr.py
Các xác suất và thứ tự dựa trên degradation_bsrgan với isp_model=None.
"""

from io import BytesIO

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import interpolate


def _gaussian_kernel(size, variance_x, variance_y, angle=0):
    axis = np.arange(size) - size // 2
    x, y = np.meshgrid(axis, axis)
    cos, sin = np.cos(angle), np.sin(angle)
    u, v = cos * x + sin * y, -sin * x + cos * y
    kernel = np.exp(-0.5 * (u**2 / variance_x + v**2 / variance_y))
    return kernel / kernel.sum()


def _convolve(image, kernel):
    radius = kernel.shape[0] // 2
    padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    shape = padded.shape[:2]
    spectrum = np.fft.rfft2(padded, axes=(0, 1))
    spectrum *= np.fft.rfft2(kernel, s=shape, axes=(0, 1))[..., None]
    filtered = np.fft.irfft2(spectrum, s=shape, axes=(0, 1))
    # Vùng valid nằm ngoài phần chồng lấn do tích chập vòng của FFT.
    start = 2 * radius
    return filtered[start:, start:].astype(np.float32)


def _blur(image, rng):
    size = 2 * rng.integers(2, 12) + 3
    if rng.random() < 0.5:
        variance_x, variance_y = np.maximum(rng.uniform(0, 6, size=2), 1e-12)
        kernel = _gaussian_kernel(size, variance_x, variance_y, rng.uniform(0, np.pi))
    else:
        variance = max(rng.uniform(0, 2.4), 1e-6)**2
        kernel = _gaussian_kernel(size, variance, variance)
    return _convolve(image, kernel)


def _aligned_nearest_x2(image, rng):
    variance = rng.uniform(0.1, 1.2)**2
    kernel = _gaussian_kernel(25, variance, variance)
    # Dịch kernel nửa pixel bằng nội suy tuyến tính trước khi lấy mẫu tại 0, 2, …
    edge = np.pad(kernel, ((0, 1), (0, 1)), mode="edge")
    shifted = (edge[:-1, :-1] + edge[1:, :-1] + edge[:-1, 1:] + edge[1:, 1:]) / 4
    return _convolve(image, shifted / shifted.sum())[::2, ::2].clip(0, 1)


def _area_weights(source, target):
    edges = np.linspace(0, source, target + 1)[:, None]
    pixels = np.arange(source)
    overlap = np.minimum(edges[1:], pixels + 1) - np.maximum(edges[:-1], pixels)
    return (np.maximum(overlap, 0) * (target / source)).astype(np.float32)


def _resize(image, size, rng):
    method = rng.choice(("bilinear", "bicubic", "area"))
    height, width = image.shape[:2]
    if size == (height, width):
        return image.clip(0, 1)
    if method == "area":
        target_height, target_width = size
        rows = _area_weights(height, target_height)
        columns = _area_weights(width, target_width)
        resized = (rows @ image.transpose(2, 0, 1)) @ columns.T
        resized = resized.transpose(1, 2, 0)
    else:
        pixels = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        resized = interpolate(pixels, size=size, mode=method, align_corners=False)
        resized = resized[0].permute(1, 2, 0).numpy()
    return resized.clip(0, 1)


def _gaussian_noise(image, rng):
    sigma = rng.integers(2, 26) / 255
    kind = rng.random()
    if kind < 0.4:
        noise = rng.normal(0, sigma, (*image.shape[:2], 1))
    elif kind < 0.6:
        axes, _, _ = np.linalg.svd(rng.random((3, 3)))
        variances = np.diag(rng.random(3)) * (25 / 255)**2
        covariance = np.abs(axes.T @ variances @ axes)
        noise = rng.multivariate_normal(np.zeros(3), covariance, image.shape[:2])
    else:
        noise = rng.normal(0, sigma, image.shape)
    return (image + noise.astype(np.float32)).clip(0, 1)


def _jpeg(image, rng):
    pixels = np.rint(image.clip(0, 1) * 255).astype(np.uint8)
    quality = int(rng.integers(30, 96))
    with BytesIO() as stream:
        Image.fromarray(pixels).save(stream, format="JPEG", quality=quality, subsampling=2)
        stream.seek(0)
        with Image.open(stream) as decoded:
            return decoded.copy()


def bsrgan_x2(rgb, rng):
    """Tạo ảnh LR RGB từ patch RGB 8 bit có hai chiều chẵn."""
    width, height = rgb.size
    if rgb.mode != "RGB" or min(rgb.size) < 2 or width % 2 or height % 2:
        raise ValueError("BSRGAN ×2 cần patch RGB có chiều rộng và chiều cao chẵn, từ 2 pixel.")
    pixels = np.asarray(rgb, dtype=np.float32) / 255
    target_size = (height // 2, width // 2)
    steps = ["blur", "blur", "first_resize", "final_resize", "noise", "jpeg"]
    rng.shuffle(steps)
    first, final = steps.index("first_resize"), steps.index("final_resize")
    if first > final:
        steps[first], steps[final] = steps[final], steps[first]

    for step in steps:
        if step == "blur":
            pixels = _blur(pixels, rng)
        elif step == "first_resize":
            if rng.random() < 0.75:
                factor = rng.uniform(1, 4)
                intermediate = (max(1, int(height / factor)), max(1, int(width / factor)))
                pixels = _resize(pixels, intermediate, rng)
            else:
                pixels = _aligned_nearest_x2(pixels, rng)
        elif step == "final_resize":
            pixels = _resize(pixels, target_size, rng)
        elif step == "noise":
            pixels = _gaussian_noise(pixels, rng)
        elif step == "jpeg" and rng.random() < 0.9:
            pixels = np.asarray(_jpeg(pixels, rng), dtype=np.float32) / 255

    return _jpeg(pixels, rng)
