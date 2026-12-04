"""Xuất bộ ảnh LR, SR, HR của ảnh đầu tiên trong [evaluate] để so sánh."""

import argparse
from pathlib import Path

from PIL import Image

if __package__:
    from .run import DEFAULT_CONFIG, read_config
else:
    from run import DEFAULT_CONFIG, read_config

from ai.model import ESPCN
from ai.runtime import choose_device, load_weights
from ai.scripts.evaluate import reference_luma, validation_paths
from ai.scripts.predict import upscale_luma


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="File TOML dùng để đo")
    parser.add_argument("--output-dir", type=Path,
                        default=DEFAULT_CONFIG.parent / "samples/preview_epoch_10",
                        help="Thư mục lưu ba ảnh để mở cạnh nhau")
    args = parser.parse_args()
    options = read_config(args.config, "evaluate")["evaluate"]
    source = validation_paths(options)[0]
    hr = reference_luma(source, options["crop_width"], options["crop_height"])
    lr = hr.resize((hr.width // 2, hr.height // 2), Image.Resampling.BICUBIC)
    device = choose_device(options["device"])
    model = ESPCN()
    load_weights(model, options["checkpoint"])
    sr = upscale_luma(model.to(device).eval(), lr, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for label, image in (("LR", lr), ("SR", sr), ("HR", hr)):
        output = args.output_dir / f"{source.stem}_{label}.png"
        image.save(output)
        print(f"{label} {image.width}×{image.height}: {output}")


if __name__ == "__main__":
    main()
