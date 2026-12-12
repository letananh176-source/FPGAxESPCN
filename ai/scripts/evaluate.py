"""Đo PSNR trên kênh Y và LPIPS trên RGB theo cấu hình evaluate hoặc test."""

from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai.src.evaluation import score_model, validation_paths
from ai.src.models.espcn import ESPCN
from ai.src.utils.runtime import choose_device, load_weights


def run(config, *, section_name="evaluate"):
    section = config[section_name]
    paths = validation_paths(section)
    device = choose_device(section["device"])
    model = ESPCN()
    load_weights(model, section["checkpoint"])
    model.to(device)
    print(f"Checkpoint: {section['checkpoint']} | Thiết bị: {device}")
    return score_model(model, paths, device, section, report_bicubic=True)


if __name__ == "__main__":
    from ai.run import main
    main(default_mode="evaluate")
