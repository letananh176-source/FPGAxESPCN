"""Train tiếp từ last.pth hoặc khởi tạo từ trọng số đã có."""

from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai.run import main as run_cli


def main(argv=None):
    run_cli(argv, default_mode="train", continue_training=True)


if __name__ == "__main__":
    main()
