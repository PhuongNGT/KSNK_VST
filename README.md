# KSNK_VST – Nghiên cứu vệ sinh tay

Repository nghiên cứu. Bản công khai được tạo ngày 31/12/2026 từ Google Drive của chủ dự án. Đây là bản nhập một phần, chưa kiểm thử vận hành hoặc phát hành production.

## Nội dung đã nhập

- Mã nguồn Python, cấu hình dự án và cấu hình mẫu `flaskcam.yml`.
- Các thư mục `.vscode`, `roi`, `static`, `templates`, `templates_backup` (đã rà soát và loại các file nhạy cảm).
- Bốn model YOLO tại thư mục gốc.
- Model RTMPose và hai checkpoint YOLO handwash trong [GitHub Releases](https://github.com/PhuongNGT/KSNK_VST/releases/tag/public-import-20261231).

## Khôi phục các model lớn

1. Tải [dw-ll_ucoco_384.onnx](https://github.com/PhuongNGT/KSNK_VST/releases/download/public-import-20261231/dw-ll_ucoco_384.onnx) và lưu đúng đường dẫn `models/rtmpose_wholebody_l/dw-ll_ucoco_384.onnx`. Xem hướng dẫn kiểm tra SHA-256 tại [README model](models/rtmpose_wholebody_l/README.md).
2. Tải [KSNK_yolov8m_handwash_best_last.zip](https://github.com/PhuongNGT/KSNK_VST/releases/download/public-import-20261231/KSNK_yolov8m_handwash_best_last.zip) và giải nén ngay thư mục gốc. ZIP chứa đúng hai file nguyên gốc `runs/yolov8m_handwash/weights/best.pt` và `runs/yolov8m_handwash/weights/last.pt`. SHA-256 của ZIP: `bfc7caebd9072415bdd10bf9f094ec02ce34e0f9d3ae3ae88021fe8ba0960a5a`.

## Phạm vi công khai

Đã thay các thông tin xác thực và địa chỉ nội bộ được phát hiện bằng giá trị mẫu hoặc bỏ file chứa chúng. Các cơ sở dữ liệu vận hành, nhật ký, dữ liệu hình ảnh/video chưa rà soát, môi trường `.venv`, cache, cấu hình cục bộ, các checkpoint epoch và thư mục huấn luyện còn lại chưa được nhập. Không sử dụng cấu hình mẫu để vận hành hệ thống thật nếu chưa thiết lập lại thông tin phù hợp. Việc rà soát không thay thế kiểm toán bảo mật đầy đủ.

Xem chi tiết tại [PUBLIC_IMPORT_NOTES.md](PUBLIC_IMPORT_NOTES.md) và [PUBLIC_FOLDER_IMPORT_NOTES.md](PUBLIC_FOLDER_IMPORT_NOTES.md).
