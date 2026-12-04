"""Lối vào cũ cho lệnh train. Thông số nằm ở ai/config.toml."""

if __package__:
    from .run import main as run_cli
else:
    from run import main as run_cli


def main(argv=None):
    run_cli(argv, default_mode="train")


if __name__ == "__main__":
    main()
