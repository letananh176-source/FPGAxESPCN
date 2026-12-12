"""Xuất bộ ảnh LR, SR, HR của ảnh đầu tiên trong [evaluate] để so sánh."""

import argparse
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai.src.evaluation import reference_luma, validation_paths
from ai.src.inference import upscale_luma
from ai.src.models.espcn import ESPCN
from ai.src.utils.configuration import AI_DIR, default_config, read_config
from ai.src.utils.degradation import downsample_x2
from ai.src.utils.runtime import choose_device, load_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config(), help="File TOML dùng để đo")
    parser.add_argument("--output-dir", type=Path,
                        default=AI_DIR / "outputs" / "samples" / "preview_epoch_10",
                        help="Thư mục lưu ba ảnh để mở cạnh nhau")
    args = parser.parse_args()
    options = read_config(args.config, "evaluate")["evaluate"]
    source = validation_paths(options)[0]
    hr = reference_luma(source, options["crop_width"], options["crop_height"])
    lr = downsample_x2(hr)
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
