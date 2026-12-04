"""Chạy từ VS Code hoặc dùng: python -m ai.run {train,evaluate,test,predict}."""

import argparse
from pathlib import Path
import sys

if not __package__:  # Hỗ trợ nút Run Python File và python ai/run.py.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.configuration import read_config


# Khi bấm ▶ trong VS Code, đổi thành "train", "evaluate", "test" hoặc "predict".
MODE = "predict"
# Khi dùng Terminal, --config cho phép chọn file khác mà không cần sửa dòng này.
DEFAULT_CONFIG = Path(__file__).with_name("config.toml")
MODES = ("train", "evaluate", "test", "predict")


def main(argv=None, *, default_mode=None, continue_training=False):
    parser = argparse.ArgumentParser(description="Train, đo PSNR hoặc phóng ảnh bằng ESPCN ×2.")
    parser.add_argument("mode", nargs="?", choices=MODES,
                        default=default_mode or MODE, help="Tác vụ cần chạy")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="File TOML chứa đường dẫn và thông số (mặc định ai/config.toml)")
    args = parser.parse_args(argv)
    if args.mode not in MODES:
        parser.error("MODE phải là train, evaluate, test hoặc predict.")
    try:
        config = read_config(args.config, args.mode)
        print(f"Tác vụ: {args.mode} | Cấu hình: {args.config.expanduser().resolve()}", flush=True)
        if args.mode == "train":
            from ai.scripts.train import run

            train = config["train"]
            if continue_training and not (train["resume_from"] or train["init_weights"]):
                last = train["output_dir"] / "last.pth"
                if last.is_file():
                    train["resume_from"] = last
                else:
                    train["init_weights"] = DEFAULT_CONFIG.parent / "checkpoints/espcn_x2_epoch_01.pth"
        elif args.mode in {"evaluate", "test"}:
            from ai.scripts.evaluate import run as score

            score(config, section_name=args.mode)
            return
        else:
            from ai.scripts.predict import run
        run(config)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Lỗi: {exc}\n")


if __name__ == "__main__":
    main()
