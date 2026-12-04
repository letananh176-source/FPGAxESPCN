"""Lối vào cũ cho lệnh evaluate và hàm psnr dùng trong các script khác."""

if __package__:
    from .run import main as run_cli
else:
    from run import main as run_cli

from ai.scripts.evaluate import psnr


def main(argv=None):
    run_cli(argv, default_mode="evaluate")


if __name__ == "__main__":
    main()
