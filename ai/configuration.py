"""Đọc đúng những mục cấu hình mà lệnh đang dùng."""

from pathlib import Path
import tomllib


IMAGE_SELECTION = {
    "images_dir": str, "image_pattern": str, "image": str,
    "first_id": int, "last_id": int, "max_images": int,
    "crop_width": int, "crop_height": int,
}
SCORING = {**IMAGE_SELECTION, "checkpoint": str, "device": str}
TRAIN_DEFAULTS = {"scheduler_milestones": [], "scheduler_gamma": 0.1}
SECTIONS = {
    "train": {
        "images_dir": str, "image_pattern": str, "max_images": int,
        "patches_per_image": int, "patch_size": int, "epochs": int, "batch_size": int,
        "learning_rate": float, "seed": int, "device": str, "output_dir": str,
        "init_weights": str, "resume_from": str,
        "scheduler_milestones": list, "scheduler_gamma": float,
    },
    "validation": IMAGE_SELECTION,
    "evaluate": SCORING,
    "test": SCORING,
    "predict": {"input_image": str, "output_image": str, "checkpoint": str, "device": str},
    "weights": {"checkpoint": str},
}
PATH_KEYS = {
    "images_dir", "image", "checkpoint", "output_dir", "init_weights", "resume_from",
    "input_image", "output_image",
}


def read_config(path, mode):
    path = Path(path).expanduser().resolve()
    with path.open("rb") as handle:
        config = tomllib.load(handle)

    # Các cấu hình cũ chọn checkpoint để xem trọng số trong [predict].
    if mode == "weights" and "weights" not in config and isinstance(config.get("predict"), dict):
        config["weights"] = {"checkpoint": config["predict"].get("checkpoint", "")}

    for name in (("train", "validation") if mode == "train" else (mode,)):
        section = config.get(name)
        if not isinstance(section, dict):
            raise ValueError(f"Thiếu mục [{name}] trong {path}")
        if name == "train":
            section = config[name] = {**TRAIN_DEFAULTS, **section}
        schema = SECTIONS[name]
        for key in section.keys() - schema.keys():
            raise ValueError(f"Tham số [{name}].{key} không có trong cấu hình ESPCN.")
        for key, kind in schema.items():
            if name in {"evaluate", "test", "validation"} and section.get("image") and key in {
                "images_dir", "image_pattern", "first_id", "last_id", "max_images",
            }:
                continue  # Một ảnh chỉ định rõ không cần các tham số lọc thư mục.
            if key not in section:
                raise ValueError(f"Thiếu tham số [{name}].{key} trong {path}")
            value = section[key]
            if type(value) is not kind and not (kind is float and type(value) is int):
                label = {int: "số nguyên", float: "số", str: "chuỗi trong dấu ngoặc kép",
                         list: "danh sách trong dấu ngoặc vuông"}[kind]
                raise ValueError(f"[{name}].{key} phải là {label}.")
            if key in PATH_KEYS:
                if value:
                    section[key] = (path.parent / Path(value).expanduser()).resolve()
                elif key not in {"image", "resume_from", "init_weights"}:
                    raise ValueError(f"Hãy điền đường dẫn cho [{name}].{key} trong {path}.")
    return config
