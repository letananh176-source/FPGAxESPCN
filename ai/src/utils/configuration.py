"""Đọc đúng những mục cấu hình mà lệnh đang dùng."""

from pathlib import Path
import tomllib


AI_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = AI_DIR / "config.toml"
IMAGE_SELECTION = {
    "images_dir": str, "image_pattern": str, "image": str,
    "first_id": int, "last_id": int, "max_images": int,
    "crop_width": int, "crop_height": int,
}
SCORING = {**IMAGE_SELECTION, "checkpoint": str, "device": str}
TRAIN_DEFAULTS = {"scheduler_milestones": [], "scheduler_gamma": 0.1, "lr_degradation": "bicubic",
                  "loss": "mse", "bsrgan_probability": 0.3}
PREDICT_DEFAULTS = {
    "output_dir": "", "output_image": "", "reference_image": "",
    "algorithms": ["bicubic", "lanczos"], "extra_checkpoints": {},
}
SECTIONS = {
    "train": {
        "images_dir": str, "image_pattern": str, "max_images": int,
        "patches_per_image": int, "patch_size": int, "lr_degradation": str,
        "loss": str, "bsrgan_probability": float,
        "epochs": int, "batch_size": int,
        "learning_rate": float, "seed": int, "device": str, "output_dir": str,
        "init_weights": str, "resume_from": str,
        "scheduler_milestones": list, "scheduler_gamma": float,
    },
    "validation": IMAGE_SELECTION,
    "evaluate": SCORING,
    "test": SCORING,
    "predict": {
        "input_image": str, "checkpoint": str, "device": str,
        "output_dir": str, "output_image": str, "reference_image": str,
        "algorithms": list, "extra_checkpoints": dict,
    },
    "weights": {"checkpoint": str},
    "quantize": {"checkpoint": str, "output_file": str},
}
PATH_KEYS = {
    "images_dir", "image", "checkpoint", "output_dir", "init_weights", "resume_from",
    "input_image", "output_image", "reference_image", "output_file",
}
OPTIONAL_PREDICT_PATHS = {"output_dir", "output_image", "reference_image"}


def read_config(path, mode):
    path = Path(path).expanduser().resolve()
    with path.open("rb") as handle:
        config = tomllib.load(handle)

    if "cpu_threads" in config:
        threads = config["cpu_threads"]
        if type(threads) is not int or threads < 1:
            raise ValueError("cpu_threads phải là số nguyên dương.")

    # Các cấu hình cũ chọn checkpoint để xem trọng số trong [predict].
    if mode == "weights" and "weights" not in config and isinstance(config.get("predict"), dict):
        config["weights"] = {"checkpoint": config["predict"].get("checkpoint", "")}

    for name in (("train", "validation") if mode == "train" else (mode,)):
        section = config.get(name)
        if not isinstance(section, dict):
            raise ValueError(f"Thiếu mục [{name}] trong {path}")
        if name == "train":
            section = config[name] = {**TRAIN_DEFAULTS, **section}
        if name == "predict":
            section = config[name] = {**PREDICT_DEFAULTS, **section}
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
                         list: "danh sách trong dấu ngoặc vuông", dict: "bảng TOML"}[kind]
                raise ValueError(f"[{name}].{key} phải là {label}.")
            if key in PATH_KEYS:
                if value:
                    section[key] = (path.parent / Path(value).expanduser()).resolve()
                elif key not in {"image", "resume_from", "init_weights"} and not (
                    name == "predict" and key in OPTIONAL_PREDICT_PATHS
                ):
                    raise ValueError(f"Hãy điền đường dẫn cho [{name}].{key} trong {path}.")

    if mode == "predict":
        predict = config["predict"]
        if predict["output_dir"] and predict["output_image"]:
            raise ValueError("Trong [predict], chỉ chọn một trong hai mục output_dir và output_image.")
        if not (predict["output_dir"] or predict["output_image"]):
            predict["output_dir"] = AI_DIR / "outputs" / "predict"
        extra_checkpoints = {}
        for label, checkpoint in predict["extra_checkpoints"].items():
            if not isinstance(checkpoint, str) or not checkpoint.strip():
                raise ValueError(f"Hãy điền đường dẫn cho [predict.extra_checkpoints].{label}.")
            extra_checkpoints[label] = (path.parent / Path(checkpoint).expanduser()).resolve()
        predict["extra_checkpoints"] = extra_checkpoints
    return config
