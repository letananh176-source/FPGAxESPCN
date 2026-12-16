# Bộ nhớ dự án

- Khi bắt đầu tác vụ đáng kể trong dự án, đọc [bối cảnh](docs/PROJECT_CONTEXT.md). Khi tiếp tục công việc, đọc thêm [tiến độ](docs/PROGRESS.md). Tận dụng nội dung còn mới trong phiên. Dùng ghi chú làm chỉ mục. Xác minh chi tiết trong mã và cấu hình hiện hành.
- Không quét toàn kho theo mặc định. Giới hạn `git ls-files -- <thư mục>`, `git grep` hoặc `rg` theo mô-đun và ký hiệu liên quan.
- Chỉ mở môi trường ảo, `dataset/`, cache, `ai/checkpoints/`, `weights/`, tệp nhị phân, `ai/outputs/`, dữ liệu sinh tự động và sản phẩm mô phỏng hoặc build khi tác vụ trực tiếp cần, kể cả khi Git theo dõi.
- Sau thay đổi đáng kể về triển khai hoặc kiến trúc, cập nhật phần liên quan trước khi bàn giao. Ghi cấu trúc, cấu hình và lệnh vào bối cảnh. Ghi trạng thái, kiểm chứng, vướng mắc và bước kế vào tiến độ.
- Thay thông tin lỗi thời, đánh dấu điều chưa kiểm chứng, bỏ lịch sử chat. Giữ tổng ba tệp dưới khoảng 2.000 token khi có thể.
