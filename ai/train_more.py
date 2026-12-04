"""Train tiếp từ last.pth hoặc khởi tạo từ trọng số đã có."""

if __package__:
    from .run import main as run_cli
else:
    from run import main as run_cli


def main(argv=None):
    run_cli(argv, default_mode="train", continue_training=True)


if __name__ == "__main__":
    main()
