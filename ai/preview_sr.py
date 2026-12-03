# File: /Users/tananh/FPGAxESPCN/ai/preview_sr.py
# Mục đích: Dùng ESPCN đã train 1 epoch để phóng thử một ảnh validation.
# Đầu vào: ai/data/DIV2K_valid_HR/0801.png và ai/checkpoints/espcn_x2_epoch_01.pth
# Đầu ra: Ba ảnh LR, SR và HR trong ai/samples/preview_epoch_01/.

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import ESPCN


ai_dir = Path(__file__).resolve().parent
image_path = ai_dir / "data" / "DIV2K_valid_HR" / "0801.png"
checkpoint = ai_dir / "checkpoints" / "espcn_x2_best.pth"

# 1. Cắt vùng giữa ảnh làm đáp án HR 640×480, rồi lấy kênh độ sáng Y.
with Image.open(image_path) as img:
    left = (img.width - 640) // 2
    top = (img.height - 480) // 2
    patch = img.crop((left, top, left + 640, top + 480))
    hr = patch.convert("YCbCr").getchannel("Y")

# 2. Thu nhỏ chính vùng đó thành ảnh LR 320×240 để đưa vào mạng.
lr = hr.resize((320, 240), Image.Resampling.BICUBIC)

# 3. Chuẩn hóa độ sáng về 0–1 như lúc train.
# Thêm hai chiều để được (1 ảnh, 1 kênh Y, cao 240, rộng 320).
pixels = np.array(lr, dtype=np.float32) / 255.0
lr_tensor = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)

# 4. Tạo mạng theo model.py rồi nạp weight và bias từ checkpoint.
model = ESPCN()
params = torch.load(checkpoint, map_location="cpu", weights_only=True)
model.load_state_dict(params)
model.eval()

# 5. Chạy dự đoán, lấy ảnh đầu tiên và kênh Y duy nhất.
with torch.inference_mode():
    sr_tensor = model(lr_tensor)[0, 0]

# 6. Đưa độ sáng về số nguyên 0–255 để lưu thành ảnh PNG.
sr_pixels = (sr_tensor.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
sr = Image.fromarray(sr_pixels)

output_dir = ai_dir / "samples" / "preview_epoch_10"
output_dir.mkdir(parents=True, exist_ok=True)

lr.save(output_dir / "0801_LR.png")
sr.save(output_dir / "0801_SR.png")
hr.save(output_dir / "0801_HR.png")

print("LR - đầu vào:", lr.size)
print("SR - ESPCN dự đoán:", sr.size)
print("HR - đáp án gốc:", hr.size)
print("Đã lưu ảnh tại:", output_dir)