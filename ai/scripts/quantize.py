"""Xuất kernel INT8 và bias FP32 của ESPCN ×2 vào tệp NumPy."""

from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ai.src.models.espcn import ESPCN
from ai.src.utils.runtime import load_weights


def run(config):
    section = config["quantize"]
    checkpoint = section["checkpoint"]
    output = section["output_file"]
    if output.suffix.lower() != ".npz" or output == checkpoint:
        raise ValueError("quantize.output_file phải là tệp .npz khác tệp checkpoint.")

    model = ESPCN()
    load_weights(model, checkpoint)
    arrays = {}
    for name, tensor in model.state_dict().items():
        values = tensor.numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"Tham số {name} chứa giá trị không hữu hạn.")
        if name.endswith(".weight"):
            peak = float(np.abs(values).max())
            scale = np.float32(max(peak / 127, np.finfo(np.float32).tiny)) if peak else np.float32(1)
            arrays[name] = np.rint(values / scale).clip(-127, 127).astype(np.int8)
            arrays[f"{name}.scale"] = scale
        else:
            arrays[name] = values

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez(handle, **arrays)
            handle.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Checkpoint: {checkpoint}")
    print(f"Trọng số INT8, hệ số và bias FP32: {output}")
    return output


if __name__ == "__main__":
    from ai.run import main

    main(default_mode="quantize")
