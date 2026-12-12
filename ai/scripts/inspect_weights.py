"""In toàn bộ trọng số và bias của checkpoint ESPCN ×2."""

import argparse
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai.src.models.espcn import ESPCN
from ai.src.utils.configuration import default_config, read_config
from ai.src.utils.runtime import load_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config(), help="Đường dẫn file TOML")
    parser.add_argument("--checkpoint", type=Path, help="Chọn trực tiếp một file .pth")
    args = parser.parse_args()
    try:
        path = args.checkpoint or read_config(args.config, "weights")["weights"]["checkpoint"]
        model = ESPCN()
        load_weights(model, path)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Lỗi: {exc}\n")

    params = model.state_dict()
    print(f"Checkpoint: {path}")
    print(f"Tổng số tham số: {sum(tensor.numel() for tensor in params.values())}")
    for name, tensor in params.items():
        values = tensor.numpy()
        print(f"\n{name}  {values.shape}")
        print(np.array2string(values, threshold=values.size, floatmode="unique"))


if __name__ == "__main__":
    main()
