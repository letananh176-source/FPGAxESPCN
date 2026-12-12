"""Xuất một cặp ảnh LR–HR mẫu từ ảnh đầu tiên của DIV2K."""

from pathlib import Path
import sys

from PIL import Image

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai.src.utils.configuration import AI_DIR
from ai.src.utils.degradation import downsample_x2, image_luma


def main():
    image_path = AI_DIR.parent / "dataset" / "DIV2K" / "DIV2K_train_HR" / "0001.png"
    with Image.open(image_path) as image:
        y = image_luma(image)
    print("Kích thước kênh Y (rộng, cao):", y.size)

    left = (y.width - 64) // 2
    top = (y.height - 64) // 2
    hr = y.crop((left, top, left + 64, top + 64))
    lr = downsample_x2(hr)

    samples = AI_DIR / "outputs" / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    hr.save(samples / "0001_HR.png")
    lr.save(samples / "0001_LR.png")

    print("Ảnh đầu vào LR:", lr.size)
    print("Ảnh đáp án HR:", hr.size)


if __name__ == "__main__":
    main()
