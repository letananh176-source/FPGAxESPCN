"""Xem tensor trọng số của checkpoint đã chọn cho predict."""

import argparse
from pathlib import Path

if __package__:
    from .run import DEFAULT_CONFIG, read_config
else:
    from run import DEFAULT_CONFIG, read_config

from ai.model import ESPCN
from ai.runtime import load_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Đường dẫn file TOML")
    parser.add_argument("--checkpoint", type=Path, help="Chọn trực tiếp một file .pth")
    args = parser.parse_args()
    path = args.checkpoint or read_config(args.config, "predict")["predict"]["checkpoint"]
    model = ESPCN()
    load_weights(model, path)
    params = model.state_dict()
    print(f"Checkpoint: {path}")
    for name, tensor in params.items():
        print(f"{name:12}  {tuple(tensor.shape)}")
    print("\n9 trọng số của bộ lọc đầu tiên:")
    print(params["conv1.weight"][0, 0])
    print("\nBias của bộ lọc đó:")
    print(params["conv1.bias"][0].item())


if __name__ == "__main__":
    main()
