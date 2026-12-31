# KSNK_VST – Nghiên cứu vệ sinh tay

Hệ thống nghiên cứu phân tích hình ảnh/video nhằm hỗ trợ nhận diện hoạt động vệ sinh tay, theo dõi phiên theo camera và cung cấp dữ liệu minh chứng phục vụ đánh giá KSNK. Bản công khai từ Google Drive của chủ dự án (31/12/2026) là snapshot nghiên cứu, chưa nghiệm thu production.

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
git clone https://github.com/PhuongNGT/KSNK_VST.git
cd KSNK_VST
conda env create -f flaskcam.yml
conda activate flaskcam
```

- Nhập IP/hostname, CIDR và thiết lập thông tin xác thực **trên bản triển khai riêng**, theo [NETWORK_CONFIG.md](NETWORK_CONFIG.md). Các nhãn `nhap-ip-*.invalid` trong `app_run.py`/ROI là thông tin cần nhập, không phải IP thật. Không push cấu hình riêng lên Public.
- Khôi phục các trọng số ở bảng bên dưới. Xác minh dữ liệu thử đã ẩn danh, ROI, quyền kết nối và đồng hồ camera. Sau khi cấu hình và kiểm tra phụ thuộc, chạy `python app_run.py --port 5000`; truy cập `http://localhost:5000/summary`. Không chạy thử với mạng thiết bị thật khi chưa được phép.
- Adapter/IPC chỉ bật nếu có môi trường tích hợp riêng và thông tin xác thực phù hợp.

## Model và checkpoint

| File cần dùng | Nơi lưu |
|---|---|
| `yolo11n.pt`, `yolo26n.pt`, `yolo26m.pt`, `yolov8n.pt` | Repo |
| `runs/yolov8n_steps/weights/best.pt`, `last.pt` | Repo |
| `models/rtmpose_wholebody_l/dw-ll_ucoco_384.onnx` | [Release asset](https://github.com/PhuongNGT/KSNK_VST/releases/download/public-import-20261231/dw-ll_ucoco_384.onnx), xem [hướng dẫn SHA-256](models/rtmpose_wholebody_l/README.md) |
| `runs/yolov8m_handwash/weights/best.pt`, `last.pt` | [Archive release](https://github.com/PhuongNGT/KSNK_VST/releases/download/public-import-20261231/KSNK_yolov8m_handwash_best_last.zip), giải nén ở thư mục gốc |

Các trọng số được lưu nguyên bản; không thực thi checkpoint trong quá trình nhập/kiểm tra. SHA-256 archive handwash: `bfc7caebd9072415bdd10bf9f094ec02ce34e0f9d3ae3ae88021fe8ba0960a5a`.

## Cấu trúc

- `app_run.py`: AI chính; `app_run-10-10-2026.py`: snapshot trước.
- `roi/`, `static/`, `templates/`, `templates_backup/`: cấu hình ROI, tài nguyên và giao diện.
- `models/`, `runs/`: trọng số và kết quả nghiên cứu.
- `integration_adapter*.py`, `ipc_*.py`: tích hợp và giám sát IPC.
- `.github/workflows/validate-research.yml`: kiểm tra tĩnh mã nguồn Python và JSON.

## Phạm vi chia sẻ

Bản công khai chỉ gồm nội dung nghiên cứu đã rà soát. Không đưa mật khẩu/token, cơ sở dữ liệu vận hành hay ảnh/video chưa ẩn danh lên Public; dữ liệu gốc cần giữ ở nơi sao lưu kiểm soát truy cập. Các môi trường/cache và phần checkpoint/dữ liệu huấn luyện chưa nhập đủ vẫn được ghi rõ trong [PUBLIC_IMPORT_NOTES.md](PUBLIC_IMPORT_NOTES.md) và [PUBLIC_FOLDER_IMPORT_NOTES.md](PUBLIC_FOLDER_IMPORT_NOTES.md). Không coi bản công khai là bản sao nguyên vẹn của Drive cho đến khi đối chiếu toàn bộ danh mục.
