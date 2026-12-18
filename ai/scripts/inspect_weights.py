"""In toàn bộ trọng số và bias của checkpoint ESPCN ×2."""

import argparse
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai.src.models.espcn import ESPCN
from ai.src.utils.configuration import DEFAULT_CONFIG, read_config
from ai.src.utils.runtime import load_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Đường dẫn file TOML")
    parser.add_argument("--checkpoint", type=Path, help="Chọn trực tiếp một file .pth hoặc .npz")
    args = parser.parse_args()
    try:
        path = args.checkpoint or read_config(args.config, "weights")["weights"]["checkpoint"]
        if path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                params = dict(archive)
        else:
            model = ESPCN()
            load_weights(model, path)
            params = {name: tensor.numpy() for name, tensor in model.state_dict().items()}
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Lỗi: {exc}\n")

    print(f"Checkpoint: {path}")
    print(f"Tổng số tham số: {sum(values.size for name, values in params.items() if not name.endswith('.scale'))}")
    for name, values in params.items():
        print(f"\n{name}  {values.shape}  {values.dtype}")
        print(np.array2string(values, threshold=values.size, floatmode="unique"))


if __name__ == "__main__":
    main()
