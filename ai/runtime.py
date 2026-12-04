"""Thiết bị và checkpoint dùng chung cho ESPCN."""

from pathlib import Path
from pickle import UnpicklingError

import torch


def choose_device(name):
    name = name.lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if name not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Thiết bị '{name}' không hợp lệ. Chọn auto, cpu, mps hoặc cuda.")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("PyTorch trên máy này chưa dùng được CUDA. Hãy chọn auto hoặc cpu.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("PyTorch trên máy này chưa dùng được MPS. Hãy chọn auto hoặc cpu.")
    return torch.device(name)


def load_weights(model, path):
    """Nạp được cả state_dict cũ, best.pth và model trong last.pth."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise TypeError("Checkpoint phải chứa các tensor trọng số.")
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    except (RuntimeError, TypeError, ValueError, EOFError, UnpicklingError) as exc:
        raise ValueError(f"Không thể nạp trọng số ESPCN ×2 từ '{path}': {exc}") from exc
