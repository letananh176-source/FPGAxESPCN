"""Chạy các tác vụ ESPCN ×2 từ Terminal hoặc VS Code."""

import argparse
from pathlib import Path
import sys

if not __package__:  # Hỗ trợ nút Run Python File và python ai/run.py.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.src.utils.configuration import AI_DIR, DEFAULT_CONFIG, read_config


# Khi bấm ▶ trong VS Code, chọn một tác vụ trong MODES.
MODE = "predict"
MODES = ("train", "evaluate", "test", "predict", "quantize")


def main(argv=None, *, default_mode=None, continue_training=False):
    parser = argparse.ArgumentParser(description="Train, đo PSNR và LPIPS, phóng ảnh hoặc lượng tử hóa ESPCN ×2.")
    parser.add_argument("mode", nargs="?", choices=MODES,
                        default=default_mode or MODE, help="Tác vụ cần chạy")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="File TOML chứa đường dẫn và thông số (mặc định: %(default)s)")
    args = parser.parse_args(argv)
    if args.mode not in MODES:
        parser.error(f"MODE phải là một trong các tác vụ: {', '.join(MODES)}.")
    try:
        config = read_config(args.config, args.mode)
        if "cpu_threads" in config:
            import torch

            torch.set_num_threads(config["cpu_threads"])
            print(f"Luồng CPU PyTorch: {torch.get_num_threads()}", flush=True)
        print(f"Tác vụ: {args.mode} | Cấu hình: {args.config.expanduser().resolve()}", flush=True)
        if args.mode == "train":
            from ai.scripts.train import run

            train = config["train"]
            if continue_training and not (train["resume_from"] or train["init_weights"]):
                last = train["output_dir"] / "last.pth"
                if last.is_file():
                    train["resume_from"] = last
                else:
                    train["init_weights"] = AI_DIR.parent / "weights" / "fp32" / "espcn_x2_epoch_01.pth"
        elif args.mode in {"evaluate", "test"}:
            from ai.scripts.evaluate import run as score

            score(config, section_name=args.mode)
            return
        elif args.mode == "quantize":
            from ai.scripts.quantize import run
        else:
            from ai.scripts.inference import run
        run(config)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Lỗi: {exc}\n")


if __name__ == "__main__":
    main()
