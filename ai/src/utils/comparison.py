"""Vẽ bảng đối chiếu toàn ảnh và cùng một vùng phóng chi tiết."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def display_rgb(image):
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", image.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def _font(size):
    for family in ("DejaVuSans.ttf", "Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _fit_size(size, bounds):
    scale = min(limit / side for limit, side in zip(bounds, size))
    return tuple(max(1, round(side * scale)) for side in size)


def _detail_crop(image):
    width, height = min(48, image.width), min(48, image.height)
    x_limit, y_limit = image.width - width, image.height - height
    left, top = x_limit // 2, y_limit // 2
    best_box = (left, top, left + width, top + height)
    best_score = 0
    luma = image.convert("L")
    for y in np.unique(np.linspace(0, y_limit, 11, dtype=int)):
        for x in np.unique(np.linspace(0, x_limit, 11, dtype=int)):
            box = (x, y, x + width, y + height)
            pixels = np.asarray(luma.crop(box), dtype=np.int16)
            score = np.abs(np.diff(pixels, axis=0)).sum() + np.abs(np.diff(pixels, axis=1)).sum()
            if score > best_score:
                best_box, best_score = box, score
    return best_box


def save_comparison(panels, output):
    """Mỗi panel chứa nhãn, đường dẫn PNG và các điểm chất lượng nếu có."""
    gap, margin = 16, 20
    columns = min(7, len(panels))
    tile = min(224, (1464 - 2 * margin - (columns - 1) * gap) // columns)
    rows = (len(panels) + columns - 1) // columns
    with Image.open(panels[0][1]) as original:
        lr = display_rgb(original)
    lr_width, lr_height = lr.size
    crop = _detail_crop(lr)
    crop_size = (crop[2] - crop[0], crop[3] - crop[1])
    overview = _fit_size(lr.size, (tile, 196))
    detail = _fit_size(crop_size, (tile, 224))
    lpips_height = 17 if any("lpips" in scores for _, _, scores in panels) else 0
    row_height = 58 + lpips_height + overview[1] + detail[1] + 26
    width = 2 * margin + columns * tile + (columns - 1) * gap
    height = 68 + rows * row_height

    canvas = Image.new("RGB", (width, height), "#f7f6f2")
    draw = ImageDraw.Draw(canvas)
    title, label, caption = _font(26), _font(17), _font(13)
    draw.text((margin, 13), "SR x2 comparison", fill="#192531", font=title)
    draw.text((margin, 44), f"{lr_width} x {lr_height} LR to {lr_width * 2} x {lr_height * 2} SR",
              fill="#47535e", font=caption)

    for index, (name, path, scores) in enumerate(panels):
        row, column = divmod(index, columns)
        x, y = margin + column * (tile + gap), 72 + row * row_height
        if draw.textlength(name, font=label) > tile:
            while draw.textlength(name + "...", font=label) > tile:
                name = name[:-1]
            name += "..."
        draw.text((x, y), name, fill="#192531", font=label)
        if scores:
            metrics = f"PSNR {scores['psnr_y_db']:.2f} dB  |  SSIM {scores['ssim_y']:.4f}"
            draw.text((x, y + 22), metrics, fill="#47535e", font=caption)
            if "lpips" in scores:
                draw.text((x, y + 39), f"LPIPS {scores['lpips']:.4f}", fill="#47535e", font=caption)

        is_lr = index == 0
        if is_lr:
            image = lr
        else:
            with Image.open(path) as original:
                image = display_rgb(original)
        scale = 1 if is_lr else 2
        size = (lr_width * scale, lr_height * scale)
        shrink = overview[0] < size[0] or overview[1] < size[1]
        preview_filter = Image.Resampling.LANCZOS if shrink and not is_lr else Image.Resampling.NEAREST
        x_overview, y_overview = x + (tile - overview[0]) // 2, y + 43 + lpips_height
        canvas.paste(image.resize(overview, preview_filter), (x_overview, y_overview))
        if is_lr and crop_size != lr.size:
            sx, sy = overview[0] / lr_width, overview[1] / lr_height
            box = (x_overview + int(crop[0] * sx), y_overview + int(crop[1] * sy),
                   x_overview + min(overview[0] - 1, int(crop[2] * sx)),
                   y_overview + min(overview[1] - 1, int(crop[3] * sy)))
            draw.rectangle(box, outline="#192531", width=3)
            draw.rectangle(box, outline="white")

        y_detail = y_overview + overview[1] + 20
        if column == 0:
            draw.text((x, y_detail - 17), "Same detail crop", fill="#47535e", font=caption)
        detail_box = tuple(edge * scale for edge in crop)
        zoom = image.crop(detail_box).resize(detail, Image.Resampling.NEAREST)
        canvas.paste(zoom, (x + (tile - detail[0]) // 2, y_detail))
    canvas.save(output)
