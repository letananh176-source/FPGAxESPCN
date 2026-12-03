# File: /Users/tananh/FPGAxESPCN/ai/inspect_weights.py
# Mục đích: Đọc và kiểm tra các trọng số, bias của ESPCN sau một epoch.
# Đầu vào: ai/checkpoints/espcn_x2_epoch_01.pth
# Đầu ra: In tên, kích thước từng tensor và giá trị bộ lọc đầu tiên ra Terminal.

from pathlib import Path

import torch


ai_dir = Path(__file__).resolve().parent
checkpoint = ai_dir / "checkpoints" / "espcn_x2_epoch_01.pth"

# Đọc các tensor theo tên, ví dụ "conv1.weight" và "conv1.bias".
params = torch.load(checkpoint, map_location="cpu", weights_only=True)

print("Các tensor trong checkpoint:")
for name, tensor in params.items():
    print(f"{name:12}  {tuple(tensor.shape)}")

# Conv1 nhận một kênh Y.
# [0, 0] chọn bộ lọc đầu ra số 0 và kênh đầu vào số 0.
print("\n9 trọng số của bộ lọc đầu tiên:")
print(params["conv1.weight"][0, 0])

print("\nBias của bộ lọc đó:")
print(params["conv1.bias"][0].item())