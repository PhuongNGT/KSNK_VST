# KSNK_VST – Nghiên cứu vệ sinh tay

[Tiếng Việt](#môi-trường-và-cách-khởi-động) · [Hướng dẫn vẽ ROI](#hướng-dẫn-vẽ-roi-region-of-interest) · [English setup guide](#english-setup-guide) · [English ROI guide](#roi-drawing-guide-region-of-interest)


## Pipeline

[![Pipeline AI giám sát vệ sinh tay – sơ đồ widget hai giai đoạn](docs/pipeline-orange.svg)](docs/pipeline-orange.svg)

*Nhấn vào sơ đồ để xem bản đầy đủ và phóng to.*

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

## Hướng dẫn vẽ ROI (Region of Interest)

ROI xác định vùng vật thể cố định tại vị trí vệ sinh tay trên từng camera, hỗ trợ pipeline nhận biết tương tác với bồn rửa, vòi nước và xà phòng. Chỉ dùng ảnh/video được phép xử lý, đúng góc nhìn camera; không đưa ảnh có thông tin nhận dạng lên repository công khai.

### 1. Chuẩn bị ảnh tham chiếu

- Chọn ảnh rõ, thấy toàn bộ vị trí rửa tay và thiết bị liên quan. Không cắt hoặc xoay ảnh so với khung hình phân tích.
- Có thể đặt video theo thư mục camera, ví dụ `dataset_images/cam1/`, rồi trích một ảnh mỗi 10 giây bằng [extract_frames_all_cams.py](extract_frames_all_cams.py):

```bash
python extract_frames_all_cams.py --root dataset_images --out frames_out --every_sec 10
```

Ảnh được lưu theo thư mục camera trong `frames_out/`; nếu đã có ảnh phù hợp, bỏ qua bước này.

### 2. Vẽ ROI bằng giao diện web (khuyến nghị)

1. Khởi động `python app_run.py --port 5000`. Mở [http://localhost:5000/roi_label](http://localhost:5000/roi_label), đăng nhập bằng tài khoản được cấp nếu hệ thống yêu cầu.
2. Chọn đúng **Camera** (không chọn `all`). Bấm **Mở File Explorer** để chọn thư mục ảnh trên máy chạy ứng dụng; dùng **Lưu thư mục** nếu cần. Nếu không có hộp thoại desktop, dùng công cụ OpenCV ở mục 3.
3. Chọn ảnh rõ nhất, bấm **Dùng ảnh hiện tại làm ảnh ROI chuẩn** để lần sau mở đúng ảnh này.
4. Chọn **Class**, nhấn giữ chuột trái và kéo từ một góc đến góc đối diện để tạo hộp chữ nhật sát vật thể. Chọn hộp để di chuyển; kéo tay nắm ở góc để đổi kích thước; nhấn Delete/Backspace để xóa hộp đã chọn.
5. Rà soát **Objects** và **ROI JSON review**, bấm **Save ROI JSON** (Ctrl+S) hoặc **Save & Next**. Không dùng **Clear Boxes** nếu chưa chắc muốn xóa toàn bộ hộp.
6. Mở lại camera, kiểm tra các hộp đã lưu và thử một đoạn video để xác nhận ROI đúng camera/góc quay.

Phím tắt: N/P (ảnh tiếp/trước), +/− (zoom), 0 (reset zoom), Ctrl+S (lưu). ROI lưu theo camera tại `roi/<camera>.json`; giữ đúng mã kỹ thuật và mapping của pipeline, không chỉ dựa vào tên hiển thị.

### 3. Vẽ ROI trực tiếp bằng OpenCV

Chạy từ thư mục gốc repository trong môi trường `flaskcam` trên máy có giao diện đồ họa. Thay `cam1` và các đường dẫn ví dụ bằng dữ liệu của mình; sao lưu ROI trước khi chỉnh sửa.

```bash
# Từ ảnh tĩnh
python roi_draw.py --cam cam1 --image "frames_out/cam1/reference.jpg"
# Từ video, bắt đầu tại giây thứ 60
python roi_draw.py --cam cam1 --video "dataset_images/cam1/sample.mp4" --sec 60
# Tùy chọn: heatmap hỗ trợ xác định vị trí người đứng
python roi_draw.py --cam cam1 --video "dataset_images/cam1/sample.mp4" --sec 60 --assist --model yolo11n.pt
```

| Phím | Nhãn ROI | Vùng cần khoanh |
|---|---|---|
| 1 | `sink` | Toàn bộ khu vực bồn rửa |
| 2 | `sink_basin` | Lòng/chậu bồn rửa |
| 3 | `tap` | Vòi nước |
| 4 | `soap` | Xà phòng/dung dịch rửa tay |
| 5 | `soap_dispenser` | Bình hoặc thiết bị cấp xà phòng |
| 6 | `mirror_ignore` | Vùng gương/phản chiếu cần bỏ qua |

Chọn nhãn 1–6, kéo chuột trái để vẽ; d xóa hộp dưới con trỏ, u hoàn tác, n/p tua ±10 giây, N/P tua ±60 giây (video); h bật/tắt heatmap khi dùng `--assist`. Nhấn s để lưu, q/Esc để thoát. Công cụ tự sao lưu JSON cũ trước khi lưu. Heatmap chỉ là gợi ý, không tự động xác định ROI.

### 4. Kiểm tra ROI JSON

Hai cách sử dụng `image_size` (chiều rộng/cao ảnh) và `fixed_objects` (tọa độ pixel của hộp `x1,y1,x2,y2`). Ví dụ minh họa, **không dùng các tọa độ này cho camera thực**:

```json
{
  "image_size": {"w": 1920, "h": 1080},
  "fixed_objects": {
    "sink": [{"x1": 600, "y1": 420, "x2": 1100, "y2": 780}],
    "tap": [{"x1": 810, "y1": 380, "x2": 880, "y2": 470}]
  }
}
```

Kiểm tra các hộp nằm trong khung hình và đúng vật thể; xem alias camera trong [roi_draw.py](roi_draw.py) trước khi lưu. Khi camera đổi góc, zoom hoặc vị trí, cần rà soát/vẽ lại ROI. Xác nhận ứng dụng đã nạp cấu hình mới bằng video thử; nếu chưa, khởi động lại ứng dụng tại thời điểm an toàn.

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

---

## English setup guide

KSNK_VST is a research implementation of an AI-assisted hand hygiene monitoring pipeline. It processes camera or uploaded video, selects relevant windows via CPU FAST Scan, performs deep analysis with person detection/tracking, RTMPose WholeBody and hand hygiene step models, and produces event evidence, audits and reports. VLM verification and IPC/Adapter integration are optional. See the [two-stage pipeline](PIPELINE.md) and [diagram](docs/pipeline-orange.svg).

### Installation and startup

1. Install Git, Git LFS, Conda and FFmpeg. The supplied environment uses Python 3.10; choose compatible PyTorch and ONNX Runtime builds for CPU or CUDA GPU.
2. Clone the repository, retrieve large model files and create the environment:

```bash
git lfs install
git clone https://github.com/PhuongNGT/KSNK_VST.git
cd KSNK_VST
git lfs pull
conda env create -f flaskcam.yml
conda activate flaskcam
```

3. Follow [NETWORK_CONFIG.md](NETWORK_CONFIG.md) to enter your camera/NVR hostnames, IP addresses, CIDR and authorized credentials on a **private deployment copy**. The `nhap-ip-*.invalid` values are placeholders. Verify the camera UID, mapping, clock and ROI. Never commit credentials or private configuration.
4. Confirm that the required model weights are present (not Git LFS pointer files):

| Model/checkpoint | Repository path |
|---|---|
| YOLO base weights | `yolo11n.pt`, `yolo26n.pt`, `yolo26m.pt`, `yolov8n.pt` |
| RTMPose WholeBody | `models/rtmpose_wholebody_l/dw-ll_ucoco_384.onnx` |
| Step Live | `runs/yolov8n_steps/weights/best.pt` |
| Step Score | `runs/yolov8m_handwash/weights/best.pt` |

Other training checkpoints and results are in [runs/](runs/). The [transfer report](TRANSFER_REPORT.json) records file status and checksums.

5. Configure authorized test inputs and dependencies, then run:

```bash
python app_run.py --port 5000
```

Open [http://localhost:5000/summary](http://localhost:5000/summary) for the dashboard or [http://localhost:5000/roi_label](http://localhost:5000/roi_label) for ROI labeling. Use only authorized data and devices. Enable IPC/Adapter only after configuring and verifying a separate integration environment.

### ROI drawing guide (Region of Interest)

**Prepare a reference frame:** use a clear, authorized frame from the exact camera view to be analyzed. Do not crop or rotate it relative to the inference frame. If needed, extract images from videos organized by camera (e.g. `dataset_images/cam1/`):

```bash
python extract_frames_all_cams.py --root dataset_images --out frames_out --every_sec 10
```

**Method A – Web ROI labeling**

1. Start the application and open `http://localhost:5000/roi_label`; sign in with an authorized account if required.
2. Select a specific camera (not `all`). Click **Mở File Explorer** (Open File Explorer) to select the image folder on the application host. Click **Lưu thư mục** (Save folder) if needed. If a desktop folder dialog is unavailable, use Method B.
3. Select the clearest image and click **Dùng ảnh hiện tại làm ảnh ROI chuẩn** (Use current image as reference ROI image).
4. Select a class, then left-click and drag a rectangle around the target. Move a box by dragging it, resize with its corner handle, or select it and press Delete/Backspace. Review **Objects** and **ROI JSON review**.
5. Click **Save ROI JSON** (Ctrl+S) or **Save & Next**. Reopen the camera and confirm the saved boxes match the target objects. N/P: next/previous image; +/−: zoom; 0: reset zoom. ROI is saved in `roi/<camera>.json`; verify the technical camera ID and alias mapping.

**Method B – Standalone OpenCV tool**

Run from the repository root in the activated environment on a graphical desktop. Replace camera IDs and paths with your own local authorized inputs.

```bash
python roi_draw.py --cam cam1 --image "frames_out/cam1/reference.jpg"
python roi_draw.py --cam cam1 --video "dataset_images/cam1/sample.mp4" --sec 60
# Optional position heatmap assistance
python roi_draw.py --cam cam1 --video "dataset_images/cam1/sample.mp4" --sec 60 --assist --model yolo11n.pt
```

| Key | ROI class | Target region |
|---|---|---|
| 1 | `sink` | Entire sink area |
| 2 | `sink_basin` | Sink basin |
| 3 | `tap` | Faucet/tap |
| 4 | `soap` | Soap/handwashing solution |
| 5 | `soap_dispenser` | Soap dispenser |
| 6 | `mirror_ignore` | Mirror/reflection exclusion zone |

Select a class using keys 1–6, left-click and drag to draw. Use d to delete the box under the cursor, u to undo, n/p to seek ±10 seconds, N/P to seek ±60 seconds, and h to toggle the optional heatmap. Press s to save or q/Esc to exit. The tool backs up an existing ROI JSON before saving. The heatmap is a visual aid, not automatic ROI annotation.

**Validation:** ROI files contain reference `image_size` and `fixed_objects` with pixel coordinates `x1,y1,x2,y2`. Confirm every box is inside the image and accurately covers the intended object. Check camera IDs/aliases in [roi_draw.py](roi_draw.py), back up ROI files and validate using a short test video. Review the ROI whenever the camera position, zoom or field of view changes. Confirm that the application has loaded the new ROI; restart safely if required.

### Repository layout and limitations

- `app_run.py`: main AI application; `app_run-10-10-2026.py`: earlier snapshot.
- `roi/`, `static/`, `templates/` and `templates_backup/`: ROI configurations and UI resources.
- `models/` and `runs/`: model weights, training and evaluation results.
- `integration_adapter*.py` and `ipc_*.py`: IPC integration and monitoring.
- `.github/workflows/validate-research.yml`: static Python and JSON syntax checks, not an inference or production deployment test.

This public repository contains reviewed research files only. Credentials, operational databases and non-anonymized camera data must remain private. Some private metadata was removed without modifying tensor data. See [public import notes](PUBLIC_IMPORT_NOTES.md), [folder import notes](PUBLIC_FOLDER_IMPORT_NOTES.md) and [the file reconciliation report](TRANSFER_REPORT.json). The public repository is not a complete operational backup.
