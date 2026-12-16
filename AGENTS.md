# Project Memory

1. Đầu mỗi phiên, đọc `docs/PROJECT_CONTEXT.md` rồi `docs/PROGRESS.md` trước khi tìm kiếm hay mở source. Dùng hai tệp này để chọn phạm vi làm việc.
2. Chỉ đọc source liên quan trực tiếp đến yêu cầu. Nếu cần tìm thêm, giới hạn `git ls-files -- <đường-dẫn>` hoặc `rg` vào module liên quan. Bỏ qua `dataset/`, `.venv/`, cache, `ai/checkpoints/`, `weights/`, `ai/outputs/` và các đầu ra sinh tự động, kể cả khi Git theo dõi chúng, trừ khi tác vụ cần đến.
3. Sau mỗi thay đổi quan trọng, tự cập nhật Project Memory trước khi kết thúc tác vụ. Cập nhật `PROJECT_CONTEXT.md` khi kiến trúc, cấu hình hoặc lệnh đổi. Cập nhật `PROGRESS.md` khi trạng thái, kết quả kiểm chứng, vướng mắc hoặc bước tiếp theo đổi.
4. Thay thông tin cũ bằng trạng thái mới nhất. Chỉ ghi điều đã xác minh, đánh dấu phần chưa kiểm chứng, bỏ lịch sử chat và giữ tổng ba tệp khoảng 2.000 token trở xuống.
