# KSNK_VST – Nghiên cứu vệ sinh tay


## Pipeline

```mermaid
flowchart LR
    A[Camera / NVR / video] --> B[Segment 60 phút và hàng đợi]
    B --> C[FAST Scan CPU]
    C --> D[Deep Scan: YOLO + RTMPose + Step]
    D --> E[PID / SID, bước vệ sinh tay]
    E --> F[VLM tùy cấu hình và finalizer]
    F --> G[Audit / báo cáo / IPC tùy cấu hình]
```

Xem [PIPELINE.md](PIPELINE.md) để biết hai giai đoạn, thông số mặc định, thành phần và luồng tích hợp thực tế.

## Môi trường và cách khởi động

- Conda và Python 3.10, FFmpeg; chọn bản PyTorch/ONNX Runtime phù hợp CUDA hoặc CPU. `flaskcam.yml` là môi trường gốc, đã bỏ prefix máy cũ để dễ tái tạo. Kiểm tra phụ thuộc hệ điều hành/GPU trước khi chạy.
- Clone repository:

```bash
git lfs install
git clone https://github.com/PhuongNGT/KSNK_VST.git
cd KSNK_VST
conda env create -f flaskcam.yml
conda activate flaskcam
```

- Nhập IP/hostname, CIDR và thiết lập thông tin xác thực **trên bản triển khai riêng**, theo [NETWORK_CONFIG.md](NETWORK_CONFIG.md). Các nhãn `nhap-ip-*.invalid` trong `app_run.py`/ROI là thông tin cần nhập, không phải IP thật. Không push cấu hình riêng lên Public.
- Chạy `git lfs pull` để lấy trọng số lớn và kiểm tra đường dẫn ở bảng bên dưới. Xác minh dữ liệu thử đã ẩn danh, ROI, quyền kết nối và đồng hồ camera. Sau khi cấu hình và kiểm tra phụ thuộc, chạy `python app_run.py --port 5000`; truy cập `http://localhost:5000/summary`. Không chạy thử với mạng thiết bị thật khi chưa được phép.
- Adapter/IPC chỉ bật nếu có môi trường tích hợp riêng và thông tin xác thực phù hợp.

## Model và checkpoint

| File cần dùng | Nơi lưu |
|---|---|
| `yolo11n.pt`, `yolo26n.pt`, `yolo26m.pt`, `yolov8n.pt` | Repo |
| `runs/yolov8n_steps/weights/best.pt`, `last.pt` | Repo |
| `models/rtmpose_wholebody_l/dw-ll_ucoco_384.onnx` |  [Git LFS trong repo](models/rtmpose_wholebody_l/dw-ll_ucoco_384.onnx) |
| `runs/yolov8m_handwash/weights/best.pt`, `last.pt` |  [Repo](runs/yolov8m_handwash/weights) |

Các trọng số được lưu trực tiếp theo cấu trúc Drive; một số tập lớn dùng Git LFS. Một số metadata riêng tư được làm sạch mà không chạy checkpoint hoặc thay đổi dữ liệu tensor; báo cáo [TRANSFER_REPORT.json](TRANSFER_REPORT.json) ghi trạng thái và SHA-256 gốc/công khai. SHA-256 archive handwash dự phòng: `bfc7caebd9072415bdd10bf9f094ec02ce34e0f9d3ae3ae88021fe8ba0960a5a`.

## Cấu trúc

- `app_run.py`: AI chính; `app_run-10-10-2026.py`: snapshot trước.
- `roi/`, `static/`, `templates/`, `templates_backup/`: cấu hình ROI, tài nguyên và giao diện.
- `models/`, `runs/`: trọng số và kết quả nghiên cứu.
- `integration_adapter*.py`, `ipc_*.py`: tích hợp và giám sát IPC.
- `.github/workflows/validate-research.yml`: kiểm tra tĩnh mã nguồn Python và JSON.

## Phạm vi chia sẻ

Bản công khai chỉ gồm nội dung nghiên cứu đã rà soát. Không đưa mật khẩu/token, cơ sở dữ liệu vận hành hay ảnh/video chưa ẩn danh lên Public; dữ liệu gốc cần giữ ở nơi sao lưu kiểm soát truy cập. Các môi trường/cache và phạm vi loại trừ được ghi rõ trong [PUBLIC_IMPORT_NOTES.md](PUBLIC_IMPORT_NOTES.md) và [PUBLIC_FOLDER_IMPORT_NOTES.md](PUBLIC_FOLDER_IMPORT_NOTES.md). Đối chiếu số lượng, đường dẫn còn thiếu (nếu có) và SHA-256 tại [TRANSFER_REPORT.json](TRANSFER_REPORT.json). Đây là bản công khai đã rà soát, không phải bản sao lưu toàn bộ dữ liệu vận hành.
