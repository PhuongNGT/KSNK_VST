# Nhập cấu hình mạng khi triển khai

Bản nghiên cứu công khai không chứa IP vận hành thật đã phát hiện. Các địa chỉ trong `app_run.py` và các cấu hình liên quan dùng hostname giữ chỗ `nhap-ip-*.invalid` (tên không định tuyến được trên DNS công cộng). Đây là nhãn **NHẬP THÔNG TIN**, không phải địa chỉ thật. Các giá trị localhost, cổng và giao thức gốc vẫn giữ để không thay đổi logic.

| Nhãn | Thông tin cần nhập |
|---|---|
| `nhap-ip-dau-ghi-01.invalid` đến `nhap-ip-dau-ghi-03.invalid` | IP/tên máy chủ của đầu ghi tương ứng |
| `nhap-ip-camera-01.invalid` đến `nhap-ip-camera-10.invalid` | IP/tên máy chủ camera tương ứng |
| `nhap-ip-adapter.invalid` | IP/tên máy chủ Adapter |
| `nhap-ip-vi-du.invalid` | Địa chỉ minh họa, chỉ điền nếu sử dụng chức năng tương ứng |
| `NHAP_CIDR_01` đến `NHAP_CIDR_03` | Dải mạng CIDR dành riêng cho script `find_camera.py`, chỉ cấu hình trong mạng anh được phép quản lý |

**Cấu hình trên bản sao triển khai riêng, không push thông tin thật lên Public:**

1. Sao chép `network.example.json` thành `network.local.json` và nhập IP hoặc hostname thật vào những trường cần dùng; điền dải CIDR hợp lệ nếu dùng `find_camera.py`.
2. Có thể sửa thủ công các nhãn trong `app_run.py`, `app_run-10-10-2026.py`, `templates_backup/app_run.py`, `roi/camera_registry.json`, `roi/camera_source_registry_v96.json`, `excuted.py`, `openapi_auto.yaml`, `templates/roi_label.html`, `find_camera.py`. Một nhãn phải được thay bằng cùng một giá trị ở mọi file để giữ nguyên định danh camera/đầu ghi.
3. Không nhập thông tin xác thực thật vào repository công khai. Tạo tài khoản, khóa, token trong môi trường triển khai riêng; không dùng giá trị minh họa hoặc mật khẩu rỗng.
4. Kiểm tra cấu hình RTSP/NVR, ROI, đồng hồ và `camera_uid` trước khi bật pipeline. Không chạy script dò mạng nếu chưa nhập CIDR được phép.

Không đổi cổng, channel, định danh AI hay thứ tự xử lý. Hiện chưa kiểm thử kết nối thiết bị thật.
