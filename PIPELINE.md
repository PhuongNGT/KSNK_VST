# Pipeline nghiên cứu KSNK – Vệ sinh tay

Tài liệu mô tả mã `app_run.py` ở snapshot GitHub, build `V99-DEEP3-RR-RECLAIM-PIDSTATUS-20261012`. Đây là luồng logic được đối chiếu tĩnh với code, **không phải chứng nhận chạy production**.

## Luồng tổng thể

```mermaid
flowchart TD
    A[Camera RTSP / đầu ghi NVR] --> B[Định danh nguồn: camera_uid, semantic ID, thời gian, ROI]
    B --> C[Thu video hoặc lấy lại video nguồn]
    C --> D[Segment MP4 đã đóng 60 phút]
    U[Video upload / dữ liệu nghiên cứu] --> E[Hàng đợi và lịch phân tích]
    D --> E
    E --> F[FAST Scan CPU: tìm cửa sổ có người và hoạt động liên quan]
    F --> G{Cần phân tích sâu?}
    G -->|Có| H[Deep pipeline: person detection và tracking]
    H --> I[RTMPose WholeBody 133 keypoints, ROI và Step Live]
    I --> J[Theo dõi PID / SID và bằng chứng theo thời gian]
    J --> K[Phân loại hoạt động / bước vệ sinh tay]
    K --> L[Hậu kiểm VLM khi cấu hình và điều kiện cho phép]
    L --> M[Finalizer: chuẩn hóa sự kiện, clip và metadata]
    G -->|Không| N[Ghi nhận bỏ qua / hoàn thành segment]
    M --> O[Audit, báo cáo, video minh chứng]
    O --> P[IPC / Adapter nếu bật và đã cấu hình]
    P --> Q[Đối chiếu phản hồi và trạng thái truyền]
```

## Giai đoạn 1: Thu nhận, chuẩn hóa và chọn khoảng cần phân tích

- NVR là nguồn truy xuất khi khả năng playback đã xác minh; RTSP là nguồn live/fallback. Kiểm tra `camera_uid`, thời gian và mapping độc lập trước khi đối chiếu dữ liệu.
- `v96_segment_source_recorder` tạo/thu segment; `V93327_SEGMENT_MINUTES = 60`. Phân tích MAIN đọc MP4 đã đóng (`OFFLINE_HOURLY_MODE=True`, `V84_HYBRID_REALTIME_PRIMARY=False`). Các chú thích 15/30 phút trong code còn là lịch sử, không phải mặc định hiện tại.
- Hàng đợi chọn segment/upload theo trạng thái, thứ tự ưu tiên và khả năng xử lý; có checkpoint, recovery và cơ chế tránh phân tích cùng segment đồng thời.
- `_v96_fast_scan_segment`: phát hiện cửa sổ liên quan, bỏ khoảng không cần Deep Scan. Mặc định `V96_FAST_SCAN_DEVICE=cpu`, tối đa 3 worker (có thể chỉnh qua biến môi trường), không tranh CUDA với Deep Scan.

## Giai đoạn 2: Phân tích AI, phiên và kết quả

- `producer_loop_hourly_offline` / `producer_loop` đưa frame đã chuẩn bị vào queue; `cutter_loop` xử lý luồng video, ranh giới phiên và clip.
- Detector người/tracking mặc định dùng `yolo26n.pt`; RTMPose WholeBody133 sử dụng ONNX để phân tích keypoint thích ứng theo hoạt động. Step Live: `runs/yolov8n_steps/weights/best.pt`; Step Score: `runs/yolov8m_handwash/weights/best.pt`. Detector COCO riêng và các model hand/pose/arm legacy đã tắt trong snapshot này.
- Phân tích theo ROI và bằng chứng thời gian, theo dõi PID/SID, `infer_step_for_pid`, `classify_wash_type`, `_r4_classify_owner_activity_temporal`. Giữ đúng liên hệ giữa frame, camera, sự kiện và thời điểm.
- Tối đa mặc định 8 video pipeline, 3 Deep pipeline, có phân lượt và giải phóng tài nguyên. `V98_EARLY_LIGHT_ENABLE` giảm tải khi phù hợp; finalizer bất đồng bộ mặc định bật.
- Hậu kiểm VLM là nhánh tùy cấu hình/điều kiện, thông qua `_v96_run_vlm_pair_bounded` và local AI/Ollama; riêng hậu kiểm toàn segment hourly (`V17_HOURLY_DOUBLE_CHECK_ENABLE`) mặc định **tắt**. Không coi kết quả VLM là kết quả bắt buộc khi dịch vụ không sẵn sàng.
- `_r4_finalize_event_variants`, `transcode_worker`, audit và báo cáo ghi nhận kết quả, clip/metadata; đối chiếu IPC là nhánh tích hợp riêng, chỉ bật sau khi cấu hình và xác minh kết nối.

## Thành phần triển khai

| Thành phần | Luồng/đường dẫn |
|---|---|
| AI / Flask | `app_run.py`, cổng mặc định 5000, `/summary`, `/pipeline_cams`, `/camera_management`, `/api/v96/diagnostics` |
| ROI | `roi/`, `roi_config.json`, `/roi_label` |
| Tích hợp IPC | `integration_adapter*.py`, `START_ADAPTER.py`, `ipc_camera_mapping.py`, `ipc_feedback_bridge.py`, `ipc_priority_queue.py`, `ipc_transfer_monitor.py` |
| Môi trường | `flaskcam.yml` (Python 3.10.18 trong snapshot), FFmpeg, PyTorch, Ultralytics, ONNX Runtime; CUDA nếu có và bản cài phù hợp |
| Cấu hình mạng | [NETWORK_CONFIG.md](NETWORK_CONFIG.md) |

## Pipeline kiểm tra mã trên GitHub

Workflow `validate-research.yml` chỉ phân tích cú pháp Python và JSON đã commit, không import/chạy app, không kết nối camera/IPC, không thực thi checkpoint. Kiểm tra này không đảm bảo inference hoặc hệ thống vận hành thành công.
