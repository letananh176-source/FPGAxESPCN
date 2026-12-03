# File: /Users/tananh/FPGAxESPCN/ai/train_more.py
# Mục đích: Train tiếp ESPCN từ checkpoint epoch 1 đến hết epoch 10.
# Đầu vào: Checkpoint epoch 1, ảnh DIV2K train và validation.
# Đầu ra: ai/checkpoints/espcn_x2_best.pth chứa tham số có PSNR validation cao nhất.

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from dataset import DIV2KTrainDataset
from evaluate import psnr
from model import ESPCN


@torch.inference_mode()
def validate(model, image_paths, device):
    """Đo PSNR trung bình theo cùng cách với evaluate.py ở bước 12."""
    model.eval()
    scores = []

    for path in image_paths:
        with Image.open(path) as img:
            left = (img.width - 640) // 2
            top = (img.height - 480) // 2
            patch = img.crop((left, top, left + 640, top + 480))
            hr = patch.convert("YCbCr").getchannel("Y")

        lr = hr.resize((320, 240), Image.Resampling.BICUBIC)
        pixels = np.array(lr, dtype=np.float32) / 255.0
        lr_tensor = torch.from_numpy(pixels)[None, None].to(device)

        sr = model(lr_tensor)[0, 0]
        sr_pixels = (sr.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        scores.append(psnr(sr_pixels, np.asarray(hr)))

    return float(np.mean(scores))


def save_weights(model, path):
    """Lưu weight và bias ở dạng có thể đọc lại trên CPU."""
    params = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }
    torch.save(params, path)


def main():
    ai_dir = Path(__file__).resolve().parent
    checkpoints = ai_dir / "checkpoints"
    first_path = checkpoints / "espcn_x2_epoch_01.pth"
    best_path = checkpoints / "espcn_x2_best.pth"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    train_set = DIV2KTrainDataset(ai_dir / "data" / "DIV2K_train_HR")
    loader = DataLoader(train_set, batch_size=16, shuffle=True)

    valid_paths = sorted((ai_dir / "data" / "DIV2K_valid_HR").glob("*.png"))
    if not valid_paths:
        raise FileNotFoundError("Không tìm thấy ảnh trong data/DIV2K_valid_HR")

    # Nạp lại trọng số sau 50 lần cập nhật của epoch 1.
    model = ESPCN()
    model.load_state_dict(torch.load(first_path, map_location="cpu", weights_only=True))
    model.to(device)

    # Checkpoint cũ chỉ lưu tham số mạng, nên tạo mới bộ tối ưu Adam.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    # Epoch 1 cũng được xét khi chọn checkpoint tốt nhất.
    best_epoch = 1
    best_psnr = validate(model, valid_paths, device)
    save_weights(model, best_path)
    print(f"Epoch 01 | PSNR validation: {best_psnr:.2f} dB", flush=True)

    for epoch in range(2, 11):
        model.train()
        total_loss = 0.0

        for lr_batch, hr_batch in loader:
            lr_batch = lr_batch.to(device)
            hr_batch = hr_batch.to(device)

            optimizer.zero_grad()
            sr_batch = model(lr_batch)
            loss = loss_fn(sr_batch, hr_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * lr_batch.size(0)

        mean_loss = total_loss / len(train_set)
        score = validate(model, valid_paths, device)
        print(
            f"Epoch {epoch:02d} | MSE train: {mean_loss:.6f} | "
            f"PSNR validation: {score:.2f} dB",
            flush=True,
        )

        if score > best_psnr:
            best_epoch = epoch
            best_psnr = score
            save_weights(model, best_path)

    print(f"Checkpoint tốt nhất: epoch {best_epoch}, PSNR {best_psnr:.2f} dB")
    print("Đã lưu:", best_path)


if __name__ == "__main__":
    main()