# File: /Users/tananh/FPGAxESPCN/ai/train.py
# Mục đích: Huấn luyện thử mạng ESPCN ×2 trong một epoch.
# Đầu vào: Các cặp ảnh LR–HR do dataset.py tạo từ DIV2K.
# Đầu ra: ai/checkpoints/espcn_x2_epoch_01.pth chứa weight và bias đã học.

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import DIV2KTrainDataset
from model import ESPCN


def main():
    ai_dir = Path(__file__).resolve().parent

    # Dùng GPU của Mac nếu PyTorch nhận được MPS.
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Thiết bị train:", device)

    # Mỗi epoch lấy một cặp LR–HR từ mỗi ảnh gốc.
    dataset = DIV2KTrainDataset(ai_dir / "data" / "DIV2K_train_HR")
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    model = ESPCN().to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    model.train()
    total_loss = 0.0

    # Duyệt hết các batch đúng một lần, tương ứng với một epoch.
    for batch_idx, (lr_batch, hr_batch) in enumerate(loader, start=1):
        lr_batch = lr_batch.to(device)
        hr_batch = hr_batch.to(device)

        optimizer.zero_grad()               # Xóa gradient của batch trước.
        sr_batch = model(lr_batch)          # Từ ảnh LR, dự đoán ảnh SR.
        loss = loss_fn(sr_batch, hr_batch)  # Tính MSE giữa dự đoán và đáp án.
        loss.backward()                     # Tính gradient cho weight và bias.
        optimizer.step()                    # Cập nhật weight và bias một lần.

        batch_loss = loss.item()
        total_loss += batch_loss * lr_batch.size(0)

        if batch_idx == 1 or batch_idx % 10 == 0:
            print(f"Batch {batch_idx}/{len(loader)} | MSE = {batch_loss:.6f}")

    print(f"MSE trung bình epoch 1: {total_loss / len(dataset):.6f}")

    # Lưu tham số của ba lớp tích chập để có thể đọc lại trên CPU.
    checkpoint = ai_dir / "checkpoints" / "espcn_x2_epoch_01.pth"
    checkpoint.parent.mkdir(exist_ok=True)
    torch.save(model.cpu().state_dict(), checkpoint)
    print("Đã lưu:", checkpoint)


if __name__ == "__main__":
    main()