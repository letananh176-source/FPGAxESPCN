# File: /Users/tananh/FPGAxESPCN/check_image.py
# Mục đích: Đọc ảnh màu đầu tiên của DIV2K và hiển thị riêng kênh độ sáng Y.

from pathlib import Path
from PIL import Image

# Tìm ảnh từ vị trí của file .py để có thể chạy từ bất kỳ thư mục nào.
project_dir = Path(__file__).resolve().parent
image_path = project_dir / "ai" / "data" / "DIV2K_train_HR" / "0001.png"

with Image.open(image_path) as img:
    # Chuyển sang YCbCr rồi lấy kênh Y. Cb và Cr chứa thông tin màu.
    y = img.convert("YCbCr").getchannel("Y")

print("Kích thước kênh Y (rộng, cao):", y.size)
#y.show()

# Cắt một vùng 64×64 ở giữa ảnh Y để làm ảnh đáp án (HR).
left = (y.width - 64) // 2
top = (y.height - 64) // 2
hr = y.crop((left, top, left + 64, top + 64))

# Thu nhỏ chính vùng đó bằng bicubic để tạo ảnh đầu vào (LR).
lr = hr.resize((32, 32), Image.Resampling.BICUBIC)

# Lưu hai ảnh mẫu để có thể mở lại và so sánh.
sample_dir = project_dir / "ai" / "samples"
sample_dir.mkdir(exist_ok=True)
hr.save(sample_dir / "0001_HR.png")
lr.save(sample_dir / "0001_LR.png")

print("Ảnh đầu vào LR:", lr.size)
print("Ảnh đáp án HR:", hr.size)