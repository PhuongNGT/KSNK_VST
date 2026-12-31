# -*- coding: utf-8 -*-
import os, time, csv, math, threading, subprocess, mimetypes, re, json, shutil
from datetime import datetime, timedelta
from collections import deque
from typing import Dict, Any, List, Tuple, Optional
from queue import Queue, Full, Empty
from collections import deque
import cv2
import io
from PIL import Image
import numpy as np
from flask import Flask, Response, render_template_string, request, jsonify, send_file
from urllib.parse import quote, unquote
from typing import Dict, List, Tuple
import signal
import argparse
import sys
import psutil
import gc
# ==============================
# APP
# ==============================
app = Flask(__name__)

# ==============================
# TORCH / YOLO IMPORT (safe load)
# ==============================
import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn import tasks, modules
import builtins
import traceback

torch.serialization.add_safe_globals([
    tasks.DetectionModel,
    modules.head.Detect,
    tasks.PoseModel,
    modules.head.Pose,
    nn.Sequential, nn.ModuleList, nn.Conv2d, nn.BatchNorm2d,
    nn.SiLU, nn.MaxPool2d, nn.Upsample,
    modules.conv.Conv, modules.conv.Concat,
    modules.block.C2f, modules.block.Bottleneck,
    modules.block.SPPF, modules.block.DFL,
    builtins.getattr
])
# ==============================
# GPU / CUDA CHECK - FIXED
# ==============================
if torch.cuda.is_available():
    device = 'cuda'  # hoặc 'cuda:0'
    print(f"🚀 GPU detected: {torch.cuda.get_device_name(0)}")
else:
    device = 'cpu'
    print("⚠️ CUDA not available, falling back to CPU.")
# ==============================
# CONFIG
# ==============================
CAMERAS = {
     #"cam1": "rtsp://localhost:8554/cam1",
    #"cam1": "video_test/cam1_20260317.mp4",
    #"cam2": "video_test/cam2_20260317.mp4",
    #"cam3": "video_test/cam3_20260317.mp4",
    #"cam4": "video_test/cam4_20260317.mp4",
    #"cam5": "video_test/cam5_12h.mp4", 
    #"cam6": "video_test/cam6_20260317.mp4",
    #"cam7": "video_test/cam7_09h.mp4",
    "cam1": "rtsp://admin@nhap-ip-camera-01.invalid:554/user=admin_password=_channel=1_stream=0.sdp?real_stream",
    "cam2": "rtsp://admin@nhap-ip-camera-02.invalid:554/user=admin_password=_channel=1_stream=0.sdp?real_stream",
    "cam3": "rtsp://admin@nhap-ip-camera-03.invalid:554/user=admin_password=_channel=1_stream=0.sdp?real_stream",
    "cam4": "rtsp://admin@nhap-ip-camera-04.invalid:554/user=admin_password=_channel=1_stream=0.sdp?real_stream",
    "cam5": "rtsp://admin@nhap-ip-camera-05.invalid:554/user=admin_password=_channel=1_stream=0.sdp?real_stream", 
    "cam6": "rtsp://admin@nhap-ip-camera-06.invalid:554/user=admin_password=_channel=1_stream=0.sdp?real_stream",
    "cam7": "rtsp://admin@nhap-ip-camera-07.invalid:554/user=admin_password=_channel=1_stream=0.sdp?real_stream",
}
DEFAULT_CAM = "cam1"
#==============================================#
# ROI
ROI_DIR = "roi"
MIN_PERSON_OVERLAP_RATIO = 0.03
#==============================================#
# CAMERA AUTO-ROTATION (tự động từ ROI sink)
# CAM_PREPROCESS được điền bởi auto_detect_cam_rotation() lúc khởi động.
# Nguyên lý: tính tâm ROI sink so với tâm frame để suy ra góc xoay.
#   dy < 0 và |dy| >= |dx| → sink ở TRÊN  → ROTATE_180
#   dx < 0 và |dx| >  |dy| → sink ở TRÁI  → ROTATE_90_CLOCKWISE
#   dx > 0 và |dx| >  |dy| → sink ở PHẢI  → ROTATE_90_COUNTERCLOCKWISE
#   dy > 0                  → sink ở DƯỚI  → không xoay (đúng rồi)
CAM_PREPROCESS = {}  # sẽ được điền bởi auto_detect_cam_rotation()
# ======================================================
# OVERRIDE THỦ CÔNG cho từng camera (ghi đè auto-detect)
# None  = để auto_detect quyết định
# False = KHÔNG xoay (bỏ qua auto-detect)
# cv2.ROTATE_90_CLOCKWISE / ROTATE_90_COUNTERCLOCKWISE / ROTATE_180
# ======================================================
CAM_ROTATION_OVERRIDE = {
    "cam1": False,   # cam1 GÓC NGHIÊNG THỰC TẾ — KHÔNG xoay thêm
    # "cam2": False,
    # "cam3": cv2.ROTATE_180,
}
def preprocess_frame(frame, cam_id):
    """Xoay/flip frame theo config tự động từng camera."""
    cfg = CAM_PREPROCESS.get(cam_id)
    if not cfg:
        return frame
    if cfg.get("rotate") is not None:
        frame = cv2.rotate(frame, cfg["rotate"])
    if cfg.get("flip") is not None:
        frame = cv2.flip(frame, cfg["flip"])
    return frame

def auto_detect_cam_rotation():
    """
    Đọc ROI sink của từng camera, tính tâm ROI so với tâm frame,
    tự động chọn rotate và điền vào CAM_PREPROCESS.
    Chạy 1 lần khi khởi động — không cần config tay.
    """
    print("\U0001f504 Auto-detecting camera rotation from sink ROI...")
    for cam_id in CAMERAS:
        # ── OVERRIDE thủ công: ưu tiên tuyệt đối ──
        if cam_id in CAM_ROTATION_OVERRIDE:
            ov = CAM_ROTATION_OVERRIDE[cam_id]
            if ov is False:
                CAM_PREPROCESS[cam_id] = {"rotate": None, "flip": None}
                print(f"  🔒 {cam_id}: OVERRIDE → KHÔNG xoay (manual)")
            else:
                CAM_PREPROCESS[cam_id] = {"rotate": ov, "flip": None}
                print(f"  🔒 {cam_id}: OVERRIDE → rotate={ov} (manual)")
            continue
        # ── Auto-detect từ ROI sink ──
        roi_path = os.path.join(ROI_DIR, f"{cam_id}.json")
        if not os.path.exists(roi_path):
            print(f"  \u26a0\ufe0f  {cam_id}: Không có ROI file -> không xoay")
            CAM_PREPROCESS[cam_id] = {"rotate": None, "flip": None}
            continue
        try:
            with open(roi_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            img_size = data.get("image_size", {}) or {}
            src_w = int(img_size.get("w", WIDTH))
            src_h = int(img_size.get("h", HEIGHT))

            fixed = data.get("fixed_objects", {}) or {}
            sink_boxes = fixed.get("sink", []) + fixed.get("sink_basin", [])

            if not sink_boxes:
                print(f"  \u26a0\ufe0f  {cam_id}: Không có sink ROI -> không xoay")
                CAM_PREPROCESS[cam_id] = {"rotate": None, "flip": None}
                continue

            # Tính tâm trung bình của tất cả sink ROI box
            cx_list, cy_list = [], []
            for b in sink_boxes:
                if not isinstance(b, dict):
                    continue
                x1, y1 = b.get("x1", 0), b.get("y1", 0)
                x2, y2 = b.get("x2", src_w), b.get("y2", src_h)
                cx_list.append((x1 + x2) / 2)
                cy_list.append((y1 + y2) / 2)

            if not cx_list:
                CAM_PREPROCESS[cam_id] = {"rotate": None, "flip": None}
                continue

            cx_roi   = sum(cx_list) / len(cx_list)
            cy_roi   = sum(cy_list) / len(cy_list)
            cx_frame = src_w / 2
            cy_frame = src_h / 2
            dx = cx_roi - cx_frame  # >0: phải, <0: trái
            dy = cy_roi - cy_frame  # >0: dưới (OK), <0: trên

            threshold_x = src_w * 0.15
            threshold_y = src_h * 0.15

            rotate = None
            reason = "sink đúng vị trí -> không xoay"

            if dy < -threshold_y and abs(dy) >= abs(dx):
                rotate = cv2.ROTATE_180
                reason = f"sink ở TRÊN (dy={dy:.0f}) -> ROTATE_180"
            elif dx < -threshold_x and abs(dx) > abs(dy):
                rotate = cv2.ROTATE_90_CLOCKWISE
                reason = f"sink ở TRÁI (dx={dx:.0f}) -> ROTATE_90_CW"
            elif dx > threshold_x and abs(dx) > abs(dy):
                rotate = cv2.ROTATE_90_COUNTERCLOCKWISE
                reason = f"sink ở PHẢI (dx={dx:.0f}) -> ROTATE_90_CCW"

            CAM_PREPROCESS[cam_id] = {"rotate": rotate, "flip": None}
            print(f"  \u2705 {cam_id}: {reason}")

        except Exception as e:
            print(f"  \u274c {cam_id}: Lỗi ({e}) -> không xoay")
            CAM_PREPROCESS[cam_id] = {"rotate": None, "flip": None}

    print("\u2705 Camera rotation detection done.")
    r_summary = {k: ("None" if v["rotate"] is None else str(v["rotate"])) for k, v in CAM_PREPROCESS.items()}
    print(f"   Config: {r_summary}")
#==============================================#
# WASHING MODE CONFIG
WASHING_BUFFER_SEC = 15
MIN_OVERLAP_NORMAL = 0.02
MIN_OVERLAP_WASHING = 0.02
#==============================================#
# Models
HAND_MODEL_PATH   = "runs/yolov8n_hand/weights/best.pt"

# step model tách riêng cho 2 mục đích
STEP_MODEL_PATH_SCORE = "runs/yolov8m_handwash/weights/best.pt"   # dùng cho /score
STEP_MODEL_PATH_LIVE  = "runs/yolov8n_steps/weights/best.pt"      # dùng cho realtime live

POSE_MODEL_PATH   = "runs/yolov8n_pose/weights/best.pt"
PERSON_MODEL_PATH = "yolo11n.pt"
ARM_MODEL_PATH    = "runs/yolov8n_arm_pose/weights/best.pt"
#==============================================#
# Stream / fps
CONF_HAND = 0.40
CONF_STEP = 0.15   # yolov8m_handwash — kaggle dataset, lower conf for camera angle
CONF_PERSON_TRACK = 0.3
#==============================================#
FPS_SAVE = 4
WIDTH, HEIGHT = 640, 360
#==============================================#
# Reconnect
RECONNECT_EVERY_SEC = 8
MAX_BAD_READS = 30
#==============================================#
# Pre/Post buffer
PRE_SEC  = 20   # tối ưu RAM: đủ để kéo lùi clip nhưng không giữ raw buffer quá dài
POST_SEC = 30   # tối ưu RAM/độ trễ: tránh kéo dài session và buffer quá mức
PRE_FRAMES  = PRE_SEC * FPS_SAVE
POST_FRAMES = POST_SEC * FPS_SAVE
#==============================================#
# Hold logic
TRACK_PERSIST   = True
PERSON_HOLD_SEC = POST_SEC - 30
ROI_HOLD_SEC    = POST_SEC 
PID_MERGE_SEC = 5       # FIX: tăng từ 3→5s để merge PID tốt hơn
PID_LOST_HOLD_SEC = POST_SEC - 10  # FIX: từ POST_SEC-30 → POST_SEC-10
PID_MERGE_IOU = 0.35    # FIX: tăng từ 0.2→0.35 để merge aggressive hơn
#==============================================#
# Event clip buffer
EVENT_CLIP_PRE  = PRE_SEC
EVENT_CLIP_POST = POST_SEC
MIN_IN_SINK_SEC_TO_START = 1.0
START_WAIT_STRONG_SEC = 0.75
START_WAIT_WEAK_SEC = 1.50
DUPLICATE_SESSION_WINDOW_SEC = 20.0
DUPLICATE_SESSION_DIST_PX = 160.0
#==============================================#
# Output dirs
BASE_DIR = "runs/video_output"
SEG_DIR  = os.path.join(BASE_DIR, "sessions")
CLEAN_SESSION_DIR = os.path.join(BASE_DIR, "clean_sessions")
RAW_DIR  = os.path.join(BASE_DIR, "raw_event_clips")
EVENT_DIR = os.path.join(BASE_DIR, "event_clips")
HOURLY_DIR = os.path.join(BASE_DIR, "hourly_record")
VIDEO_ROOT = BASE_DIR
DEBUG_LOG_DIR = os.path.join(BASE_DIR, "debug_logs")

for d in [BASE_DIR, SEG_DIR, CLEAN_SESSION_DIR, RAW_DIR, EVENT_DIR, HOURLY_DIR, DEBUG_LOG_DIR]:
    os.makedirs(d, exist_ok=True)
#==============================================#
# ROI colors
ROI_COLORS = {
    "sink": (255, 255, 0),
    "sink_basin": (0, 255, 255),
    "soap": (255, 0, 255),
    "tap": (0, 128, 255),
    "soap_dispenser": (200, 200, 200),
}

# Tracker option
DEFAULT_TRACKER = "bytetrack.yaml"

# ==============================
# GLOBAL STATE
# ==============================
ACTIVE_CAM_LOCK = threading.Lock()
ACTIVE_CAM = DEFAULT_CAM
STOP_EVENT = threading.Event()

# Shared resources
latest_frames = {cam_id: None for cam_id in CAMERAS.keys()}
camera_locks = {cam_id: threading.Lock() for cam_id in CAMERAS.keys()}
frame_queues = {cam_id: Queue(maxsize=max(8, FPS_SAVE * 4)) for cam_id in CAMERAS.keys()}
tracks_lock = threading.Lock()
latest_tracks_by_cam = {cam_id: [] for cam_id in CAMERAS.keys()}

# ==============================
# SIGNAL HANDLER
# ==============================
def _shutdown(sig=None, frame=None):
    print(f"\n🛑 Signal {sig} -> STOP_EVENT set -> exiting...")
    
    # Dọn dẹp FFmpeg
    try:
        # Chỉ kill FFmpeg do Python này sinh ra (an toàn hơn)
        import psutil
        current_process = psutil.Process()
        for child in current_process.children(recursive=True):
            if 'ffmpeg' in child.name():
                child.terminate()
        print("🧹 Đã dọn dẹp FFmpeg processes")
    except:
        # Fallback nếu không có psutil
        subprocess.run("pkill -f ffmpeg", shell=True)
    
    STOP_EVENT.set()
    time.sleep(0.8)
    os._exit(0)

# ==============================
# LOAD MODELS (once)
# ==============================

print(f"🔄 Loading models on device: {device}...")
hand_model       = YOLO(HAND_MODEL_PATH).to(device)

# tách riêng 2 step model
step_model_live  = YOLO(STEP_MODEL_PATH_LIVE).to(device)
step_model_score = YOLO(STEP_MODEL_PATH_SCORE).to(device)

pose_model       = YOLO(POSE_MODEL_PATH).to(device)
person_model     = YOLO(PERSON_MODEL_PATH).to(device)
arm_model        = YOLO(ARM_MODEL_PATH).to(device)

try:
    print("📋 STEP MODEL LIVE NAMES :", step_model_live.names)
except Exception as e:
    print(f"⚠️ Không đọc được step_model_live.names: {e}")

try:
    print("📋 STEP MODEL SCORE NAMES:", step_model_score.names)
except Exception as e:
    print(f"⚠️ Không đọc được step_model_score.names: {e}")
# === THÊM DÒNG NÀY ===
# Giải phóng cache GPU sau khi load models
if device == 'cuda':
    torch.cuda.empty_cache()
    print(f"🧹 Đa don cache GPU, memory allocated: {torch.cuda.memory_allocated(0)/1024**2:.2f} MB")
# =====================
# ==============================
# HELPER FUNCTIONS
# ==============================
def set_active_cam(cam_name: str):
    global ACTIVE_CAM
    with ACTIVE_CAM_LOCK:
        ACTIVE_CAM = cam_name
#==============================================#
def get_active_cam() -> str:
    with ACTIVE_CAM_LOCK:
        return ACTIVE_CAM
#==============================================#
def get_rtsp_url(cam_name: str) -> str:
    return CAMERAS.get(cam_name, CAMERAS[DEFAULT_CAM])
#==============================================#
def cam_ip_from_rtsp(rtsp: str) -> str:
    m = re.search(r"rtsp://[^@]*@([^:/]+)", rtsp)
    if m: return m.group(1)
    m = re.search(r"rtsp://([^:/]+)", rtsp)
    return m.group(1) if m else "unknown"
#==============================================#
def clamp_xyxy(x1, y1, x2, y2, W, H):
    x1 = max(0, min(int(x1), W - 1))
    y1 = max(0, min(int(y1), H - 1))
    x2 = max(0, min(int(x2), W - 1))
    y2 = max(0, min(int(y2), H - 1))
    if x2 <= x1: x2 = min(W - 1, x1 + 1)
    if y2 <= y1: y2 = min(H - 1, y1 + 1)
    return (x1, y1, x2, y2)
#==============================================#
def safe_set_latest_frame(cam_name: str, frame: np.ndarray):
    """Giảm nguy cơ vỡ RAM: không copy frame và nuốt MemoryError cục bộ."""
    try:
        with camera_locks[cam_name]:
            latest_frames[cam_name] = frame
        return True
    except MemoryError:
        print(f"⚠️ [CAM:{cam_name}] MemoryError khi cập nhật latest_frames -> bỏ frame này")
        return False
    except Exception as e:
        print(f"⚠️ [CAM:{cam_name}] Lỗi cập nhật latest_frames: {e}")
        return False
#==============================================#
def safe_put_frame_queue(cam_name: str, frame: np.ndarray):
    """Đẩy frame vào queue với chính sách drop-oldest, tránh nổ RAM dây chuyền."""
    try:
        frame_queues[cam_name].put_nowait(frame)
        return True
    except Full:
        try:
            _ = frame_queues[cam_name].get_nowait()
        except Exception:
            pass
        try:
            frame_queues[cam_name].put_nowait(frame)
            return True
        except Exception:
            return False
    except MemoryError:
        print(f"⚠️ [CAM:{cam_name}] MemoryError khi put queue -> drop frame")
        return False
    except Exception:
        return False
#==============================================#
def _roi_scale(v, src, dst):
    return int(round(float(v) * float(dst) / float(src)))
#==============================================#
def scale_roi_box(box, src_w, src_h, dst_w, dst_h):
    x1, y1, x2, y2 = box
    x1 = _roi_scale(x1, src_w, dst_w)
    x2 = _roi_scale(x2, src_w, dst_w)
    y1 = _roi_scale(y1, src_h, dst_h)
    y2 = _roi_scale(y2, src_h, dst_h)
    return clamp_xyxy(x1, y1, x2, y2, dst_w, dst_h)
#==============================================#
def load_all_rois(cam_name: str, dst_w: int, dst_h: int) -> Dict[str, List[Tuple[int, int, int, int]]]:
    roi_path = os.path.join(ROI_DIR, f"{cam_name}.json")
    if not os.path.exists(roi_path):
        return {}

    try:
        with open(roi_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except:
        return {}

    img_size = data.get("image_size", {}) or {}
    src_w = int(img_size.get("w", dst_w))
    src_h = int(img_size.get("h", dst_h))

    fixed = data.get("fixed_objects", {}) or {}
    out: Dict[str, List[Tuple[int, int, int, int]]] = {}

    for name, boxes in fixed.items():
        if not isinstance(boxes, list):
            continue
        scaled = []
        for b in boxes:
            if not isinstance(b, dict):
                continue
            if not all(k in b for k in ["x1", "y1", "x2", "y2"]):
                continue
            raw_box = [b["x1"], b["y1"], b["x2"], b["y2"]]
            sb = scale_roi_box(raw_box, src_w, src_h, dst_w, dst_h)
            scaled.append(sb)
        out[name] = scaled

    return out
#==============================================#
def overlap_ratio(person_box, roi_box):
    px1, py1, px2, py2 = person_box
    rx1, ry1, rx2, ry2 = roi_box

    inter_x1 = max(px1, rx1)
    inter_y1 = max(py1, ry1)
    inter_x2 = min(px2, rx2)
    inter_y2 = min(py2, ry2)

    iw = max(0, inter_x2 - inter_x1)
    ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0

    roi_area = max(1, (rx2 - rx1) * (ry2 - ry1))
    return float(inter) / float(roi_area)
#==============================================#
def get_start_sink_boxes(rois):
    return (rois.get("sink", []) or []) + (rois.get("sink_basin", []) or [])
#==============================================#
def get_washing_zone_boxes(rois):
    boxes = []
    for k in ["sink", "sink_basin", "tap", "soap", "soap_dispenser"]:
        boxes.extend(rois.get(k, []) or [])
    return boxes
#==============================================#
def person_in_sink(person_box, sink_boxes, pid_state=None, current_time=None):
    if not sink_boxes:
        return False

    max_ratio = 0.0
    for rb in sink_boxes:
        ratio = overlap_ratio(person_box, rb)
        max_ratio = max(max_ratio, ratio)

    if max_ratio >= MIN_OVERLAP_NORMAL:
        return True

    if max_ratio >= MIN_OVERLAP_WASHING:
        if pid_state is not None and current_time is not None:
            last_any = max(
                pid_state.get("last_step_ts", 0),
                pid_state.get("last_hand_ts", 0),
                pid_state.get("last_forearm_ts", 0)
            )
            if (current_time - last_any) < 120:
                return True

    return False

def person_in_washing_zone(person_box, washing_boxes, pid_state=None, current_time=None):
    if not washing_boxes:
        return False

    max_ratio = 0.0
    min_dist = float('inf')

    px_center = (person_box[0] + person_box[2]) / 2.0
    py_bottom = person_box[3]

    for rb in washing_boxes:
        ratio = overlap_ratio(person_box, rb)
        if ratio > max_ratio:
            max_ratio = ratio

        rx_center = (rb[0] + rb[2]) / 2.0
        ry_center = (rb[1] + rb[3]) / 2.0
        dist = ((px_center - rx_center) ** 2 + (py_bottom - ry_center) ** 2) ** 0.5
        if dist < min_dist:
            min_dist = dist

    if max_ratio >= 0.02:
        return True

    if pid_state is not None and current_time is not None:
        last_any = max(
            float(pid_state.get("last_step_ts", 0) or 0),
            float(pid_state.get("last_hand_ts", 0) or 0),
            float(pid_state.get("last_forearm_ts", 0) or 0),
        )
        time_since_last_action = current_time - last_any
        if time_since_last_action < 15.0 and min_dist < 250.0:
            return True

    return False

#==============================================#

def draw_rois(frame, rois: Dict[str, List[Tuple[int, int, int, int]]]):
   
    # Không vẽ bất kỳ ROI nào
    return frame
"""  
def draw_rois(frame, rois: Dict[str, List[Tuple[int, int, int, int]]]):
    if not rois:
        return frame

    for name, boxes in rois.items():
        color = ROI_COLORS.get(name, (200, 200, 200))
        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, name, (x1, max(20, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return frame

"""
#==============================================#
def check_water_stream(frame, rois, prev_gray_tap=None):
    if "tap" not in rois: return False, None
    
    # Lấy tọa độ vòi
    tx1, ty1, tx2, ty2 = rois["tap"][0]
    # Mở rộng vùng kiểm tra dài hơn một chút (80px) để bắt được tia nước phía dưới tay
    water_zone = frame[ty2:min(HEIGHT, ty2+80), tx1:tx2]
    
    if water_zone.size == 0: return False, None
    
    gray_zone = cv2.cvtColor(water_zone, cv2.COLOR_BGR2GRAY)
    # Tăng độ tương phản để tia nước rõ hơn
    gray_zone = cv2.equalizeHist(gray_zone) 
    gray_zone = cv2.GaussianBlur(gray_zone, (5, 5), 0)
    
    if prev_gray_tap is None: return False, gray_zone
    
    diff = cv2.absdiff(prev_gray_tap, gray_zone)
    # Hạ ngưỡng nhạy xuống 20 thay vì 25
    _, thresh = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
    
    change_ratio = np.count_nonzero(thresh) / thresh.size
    
    # Debug để xem con số thực tế là bao nhiêu
    # print(f"💧 Water Change Ratio: {change_ratio:.4f}") 
    
    return (change_ratio > 0.04), gray_zone # Hạ xuống 4% cho nhạy
# ==============================
# DEBUG LOGGING
# ==============================
DEBUG_MODE = False  # Bật/tắt debug
DEBUG_LOG_FILE = os.path.join(BASE_DIR, "debug_logs", f"debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
#==============================================#
def debug_log(msg, level="INFO", pid=None, cam=None):
    """Ghi log debug vào file và console"""
    if not DEBUG_MODE:
        return
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    
    # Thêm thông tin camera nếu có
    cam_str = f"[CAM:{cam}]" if cam else ""
    pid_str = f"[PID:{pid}]" if pid else ""
    
    log_msg = f"[{timestamp}] [{level}] {cam_str} {pid_str} {msg}"
    
    # Ghi ra console
    print(log_msg)
    
    # Ghi ra file
    try:
        os.makedirs(os.path.dirname(DEBUG_LOG_FILE), exist_ok=True)
        with open(DEBUG_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(log_msg + "\n")
    except Exception as e:
        print(f"❌ Không thể ghi debug log: {e}")
#==============================================#
def debug_step(pid, step_label, confidence, streak, total_steps, status, cam=None):
    """Ghi log chi tiết về step detection"""
    msg = (f"STEP_DETECTION: label={step_label}, conf={confidence:.3f}, "
           f"streak={streak}, total={total_steps}, status={status}")
    debug_log(msg, "STEP", pid, cam)


#==============================================#
def debug_session_start(session_data):
    """Ghi log khi bắt đầu session"""
    pid = session_data.get('tracker_pid_current', 'unknown')
    sid = session_data.get('sid', 0)
    msg = (f"SESSION_START: SID={sid}, original_pid={session_data.get('original_pid')}, "
           f"tracker_pid={pid}, time={session_data.get('session_start_ts')}")
    debug_log(msg, "SESSION", pid)
#==============================================#
def debug_session_end(session_data, reason):
    """Ghi log khi kết thúc session"""
    pid = session_data.get('tracker_pid_current', 'unknown')
    sid = session_data.get('sid', 0)
    msg = (f"SESSION_END: SID={sid}, reason={reason}, "
           f"active_sec={session_data.get('active_in_sink_sec', 0):.1f}, "
           f"step_counts={session_data.get('step_counts', 0)}")
    debug_log(msg, "SESSION", pid)
#==============================================#
def debug_hand_detection(pid, has_hands, num_hands, cam=None):
    """Ghi log phát hiện tay"""
    msg = f"HAND_DETECTION: has_hands={has_hands}, num_hands={num_hands}"
    debug_log(msg, "HAND", pid, cam)
#==============================================#
def debug_zone_status(pid, in_sink, in_washing, ratio):
    """Ghi log trạng thái zone"""
    msg = (f"ZONE_STATUS: in_sink={in_sink}, in_washing={in_washing}, "
           f"overlap_ratio={ratio:.3f}")
    debug_log(msg, "ZONE", pid)
    
#==============================================#    
def get_date_hour():
    now = datetime.now()
    return now.strftime("%Y%m%d"), now.strftime("%Hh")
#==============================================#
def csv_paths(cam_name, date, hour):
    return {
        "day": os.path.join(BASE_DIR, f"final_summary_{cam_name}_{date}.csv"),
        "hour": os.path.join(BASE_DIR, f"final_summary_{cam_name}_{date}_{hour}.csv"),
    }
#==============================================#
def init_csv():
    date, hour = get_date_hour()
    header = ["STT", "Gio_bat_dau", "Gio_ket_thuc", "Video", "Su_dung_DD_VST_NK4_percent", "Su_dung_DD_VST_Thuong_quy", "Ghi_chu", "Thời lượng", "Xem_video"]

    for cam_name in CAMERAS.keys():
        for path in csv_paths(cam_name, date, hour).values():
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                if not os.path.exists(path) or os.path.getsize(path) == 0:
                    with open(path, "w", encoding="utf-8", newline="") as f:
                        csv.writer(f).writerow(header)
                    print(f"📄 [System] Initialized CSV: {os.path.basename(path)}")
            except Exception as e:
                print(f"⚠️ Warning: Could not init CSV {path}: {e}")
#==============================================#
def get_next_stt(path):
    if not os.path.exists(path):
        return 1
    try:
        with open(path, "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
            return 1 if len(rows) <= 1 else len(rows)
    except PermissionError:
        backup_path = path.replace(".csv", "_backup.csv")
        if os.path.exists(backup_path):
            try:
                with open(backup_path, "r", encoding="utf-8") as f:
                    rows = list(csv.reader(f))
                    return 1 if len(rows) <= 1 else len(rows)
            except:
                pass
        return 999
    except Exception:
        return 1
#==============================================#
def center_xy(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
#==============================================#
def dist2(a, b):
    ax, ay = a
    bx, by = b
    dx = ax - bx
    dy = ay - by
    return dx * dx + dy * dy
#==============================================#
def parse_sid_from_filename(fn: str) -> int:
    m = re.search(r"_SID(\d+)", fn)
    return int(m.group(1)) if m else 0
#==============================================#
def parse_pid_from_filename(fn: str) -> int:
    m = re.search(r"_PID(\d+)", fn)
    return int(m.group(1)) if m else -1
#==============================================#
def parse_cam_from_filename(fn: str) -> str:
    m = re.search(r"_(cam\d+)_(?:PID\d+|SID\d+)", fn, re.IGNORECASE)
    if m:
        cam = m.group(1).lower()
        return cam if cam in CAMERAS else DEFAULT_CAM
    return DEFAULT_CAM
#==============================================#
def parse_date_from_filename(fn: str) -> str:
    m = re.search(r"video_(\d{8})_\d{6}", fn)
    return m.group(1) if m else datetime.now().strftime("%Y%m%d")
#==============================================#
def get_fixed_pid_from_session(s: dict, fallback_pid: int = -1) -> int:
    try:
        return int(s.get("session_pid") or s.get("original_pid") or fallback_pid)
    except:
        return fallback_pid
#==============================================#
def write_debug_log(base_name: str, content: str):
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        debug_filename = f"{os.path.splitext(base_name)[0]}_debug_{timestamp}.txt"
        debug_path = os.path.join(DEBUG_LOG_DIR, debug_filename)

        with open(debug_path, "w", encoding="utf-8") as f:
            f.write(f"DEBUG LOG FOR: {base_name}\n")
            f.write(f"TIMESTAMP: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            f.write(content)
            f.write("\n" + "=" * 80 + "\n")

        print(f"📝 DEBUG LOG SAVED: {debug_path}")
        return debug_path
    except Exception as e:
        print(f"⚠️ Không thể ghi debug log: {e}")
        return None
#==============================================#
def classify_wash_type(active_sec, step_counts, motion_v=0, pose_ratio=0, water_sec=0):
    """
    Chấm mềm hơn cho video test / close-up
    """
    s_time = min(100, (active_sec / 20.0) * 100)
    s_step = min(100, (step_counts / 7.0) * 100)
    s_motion = min(100, (motion_v / 0.5) * 100)
    s_pose = pose_ratio * 100
    s_water = min(100, (water_sec / 10.0) * 100)

    final_score = (
        s_time * 0.35 +
        s_step * 0.25 +
        s_motion * 0.15 +
        s_pose * 0.15 +
        s_water * 0.10
    )

    if active_sec >= 60 and step_counts >= 6 and water_sec >= 8 and final_score >= 70:
        wash_type = "Ngoai_khoa"
        result_text = "ĐẠT CHUẨN NGOẠI KHOA"
    elif active_sec >= 15 and step_counts >= 5 and final_score >= 40:
        wash_type = "Thuong_quy"
        result_text = "ĐẠT CHUẨN THƯỜNG QUY"
    elif active_sec >= 10:
        if water_sec < 2:
            wash_type = "Rua_tay_khong_dung_quy_trinh"
            result_text = "KHÔNG ĐẠT (Thiếu nước/Rửa khô)"
        else:
            wash_type = "Rua_tay_khong_dung_quy_trinh"
            result_text = "KHÔNG ĐẠT (Sai quy trình/Sơ sài)"
    elif active_sec > 0:
        wash_type = "Tiep_xuc_bon_khong_rua_tay"
        result_text = "KHÔNG ĐẠT (Tiếp xúc ngắn)"
    else:
        wash_type = "Khong_rua_tay"
        result_text = "KHÔNG ĐẠT (Bỏ sót)"

    reason = (
        f"{result_text} | Tổng: {final_score:.1f}/100 | "
        f"Chi tiết: [T:{s_time:.0f}đ, S:{s_step:.0f}đ, M:{s_motion:.0f}đ, "
        f"P:{s_pose:.0f}đ, W:{s_water:.0f}đ]"
    )

    print(f"📊 {reason} - Water: {water_sec:.1f}s")
    return wash_type, reason
  
# ==============================
# MODEL INFERENCE FUNCTIONS
# ==============================
def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a_area = max(1, (ax2 - ax1) * (ay2 - ay1))
    b_area = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(a_area + b_area - inter)
#==============================================#
def forearm_ratio(frame, box, s=None):
    try:
        x1, y1, x2, y2 = box
    except:
        return 0.0

    ph = max(1, y2 - y1)

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0

    try:
        # Đảm bảo predict trên GPU
        with torch.no_grad():
            res = arm_model.predict(
                crop, 
                conf=0.10, 
                verbose=False,
                device=device  # Thêm device parameter
            )
        if not res:
            return 0.0
        pr = res[0]
    except Exception as e:
        return 0.0

    if not hasattr(pr, "keypoints") or pr.keypoints is None:
        return 0.0
    if not hasattr(pr.keypoints, "xy"):
        return 0.0

    try:
        # Chuyển về CPU để xử lý numpy
        kps = pr.keypoints.xy[0].cpu().numpy()
    except:
        return 0.0

    if kps.shape[0] < 6:
        return 0.0

    vals = []
    for e, w in [(1, 2), (4, 5)]:
        try:
            ex, ey = kps[e]
            wx, wy = kps[w]
            d = math.sqrt((ex - wx) ** 2 + (ey - wy) ** 2)
            if d > 0:
                vals.append(d)
        except:
            continue

    if not vals:
        return 0.0

    result = float(np.mean(vals)) / float(ph)

    if result > 0.03 and s is not None:
        s["last_forearm_ts"] = time.time()

    return result
#==============================================#
def hand_above_elbow_ratio_arm(frame, person_box):
    try:
        x1, y1, x2, y2 = person_box
    except:
        return 0.0, False

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0, False

    try:
        with torch.no_grad():
            res = arm_model.predict(
                crop, 
                conf=0.10, 
                verbose=False,
                device=device
            )
        if not res:
            return 0.0, False
        pr = res[0]
    except:
        return 0.0, False

    if not hasattr(pr, "keypoints") or pr.keypoints is None:
        return 0.0, False
    if not hasattr(pr.keypoints, "xy"):
        return 0.0, False

    try:
        kps = pr.keypoints.xy[0].cpu().numpy()
    except:
        return 0.0, False

    if kps.shape[0] < 6:
        return 0.0, False

    ok = 0
    total = 0

    ex, ey = kps[1]
    wx, wy = kps[2]
    if ex > 0 and ey > 0 and wx > 0 and wy > 0:
        total += 1
        if wy < ey:
            ok += 1

    ex, ey = kps[4]
    wx, wy = kps[5]
    if ex > 0 and ey > 0 and wx > 0 and wy > 0:
        total += 1
        if wy < ey:
            ok += 1

    if total == 0:
        return 0.0, False

    return float(ok) / float(total), True
#=====================================================#
def extract_pose_keypoints(frame, person_box):
    x1, y1, x2, y2 = person_box
    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    try:
        with torch.no_grad():
            pres = pose_model.predict(
                crop, 
                conf=0.3, 
                verbose=False,
                device=device
            )[0]
    except:
        return None

    if pres.keypoints is None or len(pres.keypoints) == 0:
        return None

    # Chuyển về CPU để xử lý numpy
    kpts = pres.keypoints.xy[0].cpu().numpy()

    result = []
    for (kx, ky) in kpts:
        if kx <= 0 and ky <= 0:
            result.append(None)
        else:
            result.append((float(kx + x1), float(ky + y1)))

    return result
#=====================================================#
def extract_person_features(frame, person_box, pose_kpts=None, arm_kpts=None):
    """
    Trích xuất đặc trưng sâu: Hình thể, Màu sắc trang phục, Đặc điểm vùng đầu
    """
    x1, y1, x2, y2 = person_box
    person_crop = frame[y1:y2, x1:x2]
    if person_crop.size == 0:
        return None
    
    features = {}
    h = y2 - y1
    w = x2 - x1
    
    # 1. Kích thước & Tỷ lệ khung hình (Giữ nguyên code cũ)
    features['height_norm'] = h / HEIGHT
    features['width_norm'] = w / WIDTH
    features['aspect_ratio'] = w / h if h > 0 else 0
    
    # 2. Đặc trưng từ YOLO Pose (Nâng cấp)
    if pose_kpts is not None and len(pose_kpts) >= 17:
        head = pose_kpts[0]
        left_ankle = pose_kpts[15]
        right_ankle = pose_kpts[16]
        foot_y = None
        if left_ankle and right_ankle: foot_y = max(left_ankle[1], right_ankle[1])
        elif left_ankle: foot_y = left_ankle[1]
        elif right_ankle: foot_y = right_ankle[1]
        
        if head and foot_y:
            pose_height = foot_y - head[1]
            features['pose_height_ratio'] = pose_height / h
        
        # Sải tay
        left_wrist, right_wrist = pose_kpts[9], pose_kpts[10]
        if left_wrist and right_wrist:
            features['arm_span_ratio'] = math.dist(left_wrist, right_wrist) / h
        
        # Tỷ lệ Vai/Hông (Rất quan trọng để phân biệt người nam/nữ hoặc dáng người)
        l_sh, r_sh = pose_kpts[5], pose_kpts[6]
        l_hip, r_hip = pose_kpts[11], pose_kpts[12]
        if l_sh and r_sh and l_hip and r_hip:
            sh_w = math.dist(l_sh, r_sh)
            hip_w = math.dist(l_hip, r_hip)
            features['shoulder_hip_ratio'] = sh_w / hip_w if hip_w > 0 else 0

    # 3. Đặc trưng từ Arm model (Giữ nguyên code cũ)
    if arm_kpts is not None and len(arm_kpts) >= 6:
        left_elbow, left_wrist = arm_kpts[1], arm_kpts[2]
        if left_elbow and left_wrist:
            features['forearm_len_ratio'] = math.dist(left_elbow, left_wrist) / h

    # 4. Phân tích màu sắc đa vùng (Bổ sung: Vùng Đầu và Vùng Thân)
    # Vùng ĐẦU (15% trên cùng): Nhận diện Mũ y tế / Tóc
    head_crop = person_crop[0:int(h*0.15), :]
    if head_crop.size > 0:
        hsv_head = cv2.cvtColor(head_crop, cv2.COLOR_BGR2HSV)
        hist_head = cv2.calcHist([hsv_head], [0, 1], None, [8, 8], [0, 180, 0, 256])
        features['head_color_hist'] = cv2.normalize(hist_head, hist_head).flatten()

    # Vùng THÂN (Áo Blue/Trang phục): lấy từ 25% đến 60% chiều cao
    torso_crop = person_crop[int(h*0.25):int(h*0.6), :]
    if torso_crop.size > 0:
        hsv_torso = cv2.cvtColor(torso_crop, cv2.COLOR_BGR2HSV)
        hist_torso = cv2.calcHist([hsv_torso], [0, 1], None, [8, 8], [0, 180, 0, 256])
        features['color_hist'] = cv2.normalize(hist_torso, hist_torso).flatten()
    
    return features
#=====================================================#
def get_reliable_features(session):
    """
    Lấy features đáng tin cậy nhất từ session
    - Nếu có history, lấy trung bình của 5 frame gần nhất
    - Nếu không, trả về feature mới nhất
    """
    if 'features_history' in session and len(session['features_history']) > 0:
        history = session['features_history']
        
        # Lấy 5 frame gần nhất (hoặc tất cả nếu ít hơn)
        recent = history[-min(5, len(history)):]
        
        # Tính trung bình cho các feature số
        avg_features = {}
        numeric_keys = ['height_norm', 'width_norm', 'aspect_ratio', 
                        'pose_height_ratio', 'arm_span_ratio', 
                        'shoulder_hip_ratio', 'forearm_len_ratio']
        
        for key in numeric_keys:
            values = [f[key] for f in recent if key in f]
            if values:
                avg_features[key] = sum(values) / len(values)
        
        # Với histogram màu, lấy cái gần nhất (vì ánh sáng thay đổi)
        if 'color_hist' in recent[-1]:
            avg_features['color_hist'] = recent[-1]['color_hist']
        
        return avg_features
    
    return session.get('latest_features')
#=====================================================#
def compute_similarity(feat_a, feat_b):
    """
    So sánh độ tương đồng dựa trên trọng số: Màu áo (40%), Vai/Hông (30%), Đầu/Mũ (20%), Chiều cao (10%)
    """
    if feat_a is None or feat_b is None:
        return 0.5
    
    score = 0.0
    total_w = 0.0

    # 1. So sánh màu áo (Torso) - Trọng số 0.4
    if 'color_hist' in feat_a and 'color_hist' in feat_b:
        sim_torso = cv2.compareHist(feat_a['color_hist'], feat_b['color_hist'], cv2.HISTCMP_CORREL)
        sim_torso = max(0, sim_torso)
        # Nếu màu áo khác nhau hoàn toàn (ví dụ áo xanh vs áo trắng), trừ điểm cực nặng
        if sim_torso < 0.4: score -= 0.5 
        score += sim_torso * 0.4
        total_w += 0.4

    # 2. So sánh màu vùng đầu (Mũ/Tóc) - Trọng số 0.2
    if 'head_color_hist' in feat_a and 'head_color_hist' in feat_b:
        sim_head = cv2.compareHist(feat_a['head_color_hist'], feat_b['head_color_hist'], cv2.HISTCMP_CORREL)
        score += max(0, sim_head) * 0.2
        total_w += 0.2

    # 3. So sánh tỷ lệ nhân trắc (Vai/Hông) - Trọng số 0.3
    if 'shoulder_hip_ratio' in feat_a and 'shoulder_hip_ratio' in feat_b:
        diff = abs(feat_a['shoulder_hip_ratio'] - feat_b['shoulder_hip_ratio'])
        sim_sh = max(0, 1 - diff * 5) # Lệch 0.2 là coi như người khác
        score += sim_sh * 0.3
        total_w += 0.3

    # 4. Chiều cao chuẩn hóa - Trọng số 0.1
    if 'height_norm' in feat_a and 'height_norm' in feat_b:
        diff = abs(feat_a['height_norm'] - feat_b['height_norm'])
        sim_h = max(0, 1 - diff * 10)
        score += sim_h * 0.1
        total_w += 0.1

    if total_w == 0: return 0.5
    final_sim = score / total_w
    return max(0, min(1.0, final_sim))
#=====================================================#
def detect_jewelry_from_pose(pose_keypoints, person_box):
    """
    Phát hiện đồ trang sức dựa trên bất thường của keypoints
    """
    if not pose_keypoints or len(pose_keypoints) < 11:
        return []
    
    x1, y1, x2, y2 = person_box
    person_width = x2 - x1
    person_height = y2 - y1
    
    left_wrist = pose_keypoints[9]
    right_wrist = pose_keypoints[10]
    left_elbow = pose_keypoints[7]
    right_elbow = pose_keypoints[8]
    
    jewelry_flags = []
    
    # 1. Kiểm tra khoảng cách bất thường giữa cổ tay và khuỷu tay
    if left_wrist and left_elbow:
        dist_left = math.sqrt((left_wrist[0] - left_elbow[0])**2 + 
                              (left_wrist[1] - left_elbow[1])**2)
        # Nếu khoảng cách quá lớn so với chiều cao người -> có thể đeo đồng hồ
        if dist_left > person_height * 0.4:
            jewelry_flags.append({
                'type': 'possible_watch',
                'side': 'left',
                'confidence': min(1.0, dist_left / (person_height * 0.5))
            })
    
    if right_wrist and right_elbow:
        dist_right = math.sqrt((right_wrist[0] - right_elbow[0])**2 + 
                               (right_wrist[1] - right_elbow[1])**2)
        if dist_right > person_height * 0.4:
            jewelry_flags.append({
                'type': 'possible_watch',
                'side': 'right',
                'confidence': min(1.0, dist_right / (person_height * 0.5))
            })
    
    # 2. Kiểm tra độ dày của cổ tay (dùng hand box size)
    # Nếu hand box quá to so với bình thường -> có thể đeo vòng
    
    return jewelry_flags
# =====================================================#
def detect_brush_in_frame(frame, rois):
    """
    Phát hiện bàn chải trong toàn bộ khung hình (không chỉ trong tay)
    """
    if frame.size == 0:
        return False
    
    # Chuyển sang grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Làm mờ để giảm nhiễu
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Phát hiện cạnh
    edges = cv2.Canny(blurred, 50, 150)
    
    # Tìm contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    brush_count = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 500:  # Bỏ qua vùng quá nhỏ
            continue
            
        # Tính bounding box
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / h if h > 0 else 0
        
        # Đặc điểm của bàn chải
        if (aspect_ratio < 0.2 or aspect_ratio > 3.0) and area > 600:
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                if circularity < 0.6:
                    brush_count += 1
                    
                    # Vẽ khung để debug (nếu cần)
                    # cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    
    return brush_count > 0
# =====================================================#
def detect_brush_by_shape(hand_crop):
    """
    Phát hiện bàn chải dựa trên hình dạng đặc trưng
    Trả về True nếu phát hiện bàn chải
    """
    if hand_crop.size == 0:
        return False
    
    # Chuyển sang grayscale
    gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
    
    # Làm mờ để giảm nhiễu
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Phát hiện cạnh
    edges = cv2.Canny(blurred, 50, 150)
    
    # Tìm contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 500:  # Bỏ qua vùng quá nhỏ
            continue
            
        # Tính bounding box
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / h if h > 0 else 0
        
        # Đặc điểm của bàn chải: dài, hẹp (aspect_ratio < 0.5 hoặc > 2.0)
        # Bàn chải thường có dạng hình chữ nhật dài
        if (aspect_ratio < 0.2 or aspect_ratio > 3.0) and area > 600:
            # Kiểm tra thêm độ thẳng của cạnh
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                # Bàn chải không phải hình tròn (circularity thấp)
                if circularity < 0.6:
                    return True
    
    return False


# =====================================================#
def detect_foreign_object_by_color(hand_crop, is_brush=False):
    """
    Cải tiến: Bỏ qua bọt xà phòng trắng nếu đang trong quá trình chà tay
    """
    if hand_crop.size == 0: return None
    if is_brush: return None
    
    hsv = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
    
    # 1. Màu da người
    skin_lower = np.array([0, 20, 70], dtype=np.uint8)
    skin_upper = np.array([20, 150, 255], dtype=np.uint8)
    skin_mask = cv2.inRange(hsv, skin_lower, skin_upper)
    
    # 2. Nhận diện màu TRẮNG (Bọt xà phòng)
    # Trong HSV, màu trắng có Saturation thấp và Value cao
    white_mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 50, 255]))
    
    total_pixels = hand_crop.shape[0] * hand_crop.shape[1]
    skin_pixels = cv2.countNonZero(skin_mask)
    white_pixels = cv2.countNonZero(white_mask)
    
    # Tỷ lệ vùng không phải da và cũng KHÔNG phải bọt xà phòng
    foreign_pixels = total_pixels - skin_pixels - white_pixels
    non_skin_ratio = foreign_pixels / total_pixels
    
    # Nếu vùng không phải da và không phải bọt > 35% -> Mới báo vật lạ (điện thoại, chai lọ)
    if non_skin_ratio > 0.35: 
        return {
            'object_detected': True,
            'non_skin_ratio': non_skin_ratio,
            'type': 'possible_foreign_object'
        }
    return None

#=====================================================#
def detect_watch_by_reflection(hand_crop):
    """
    Phát hiện đồng hồ/vòng qua vùng sáng phản chiếu kim loại.
    Hạ ngưỡng để nhạy hơn với ánh sáng phòng mổ.
    """
    if hand_crop.size == 0:
        return False

    gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)

    # Tìm vùng sáng bất thường (hạ ngưỡng từ 200 xuống 170)
    _, bright_mask = cv2.threshold(gray, 170, 255, cv2.THRESH_BINARY)

    kernel = np.ones((3, 3), np.uint8)
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200:   # Hạ từ 500 xuống 200
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / h if h > 0 else 0
        # Đồng hồ/vòng: hình tròn hoặc chữ nhật nhỏ
        if 0.3 < aspect_ratio < 3.0 and area > 200:
            return True

    return False


def detect_goggles_on_person(frame, person_box):
    """
    Phát hiện kính bảo hộ trên vùng mặt của người.
    Kính bảo hộ: vùng sáng lớn phản chiếu ở vùng mắt (15-35% chiều cao bbox).
    """
    try:
        x1, y1, x2, y2 = person_box
        h = y2 - y1
        w = x2 - x1
        if h <= 0 or w <= 0:
            return False

        # Vùng mắt: 15-35% chiều cao bbox
        eye_y1 = y1 + int(h * 0.15)
        eye_y2 = y1 + int(h * 0.35)
        eye_crop = frame[eye_y1:eye_y2, x1:x2]

        if eye_crop.size == 0:
            return False

        gray = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2GRAY)

        # Kính bảo hộ tạo vùng sáng lớn (phản chiếu đèn phòng mổ)
        _, bright = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
        bright_ratio = cv2.countNonZero(bright) / (eye_crop.shape[0] * eye_crop.shape[1] + 1)

        # Kính bảo hộ: vùng sáng chiếm > 8% vùng mắt
        if bright_ratio > 0.08:
            return True

        # Thêm: kiểm tra màu xanh/trắng đặc trưng của kính bảo hộ y tế
        hsv = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2HSV)
        # Màu xanh dương của kính bảo hộ
        blue_mask = cv2.inRange(hsv, np.array([95, 30, 80]), np.array([125, 255, 255]))
        blue_ratio = cv2.countNonZero(blue_mask) / (eye_crop.shape[0] * eye_crop.shape[1] + 1)
        if blue_ratio > 0.15:
            return True

    except Exception:
        pass
    return False
#=====================================================#
def detect_abnormal_motion(hand_positions_history):
    """
    Phát hiện chuyển động bất thường (có thể do cầm đồ)
    """
    if len(hand_positions_history) < 10:
        return False
    
    # Tính độ biến thiên
    x_positions = [p[0] for p in hand_positions_history]
    y_positions = [p[1] for p in hand_positions_history]
    
    x_std = np.std(x_positions)
    y_std = np.std(y_positions)
    
    # Nếu tay di chuyển quá ít hoặc quá đều đặn -> có thể đang cầm đồ cố định
    if x_std < 5 and y_std < 5:
        return True  # Tay gần như không di chuyển
    
    return False
#=====================================================#
def hand_contact_from_pose(frame, person_box):
    x1, y1, x2, y2 = person_box
    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return False, None

    try:
        with torch.no_grad():
            pres = pose_model.predict(
                crop, 
                conf=0.4, 
                verbose=False,
                device=device
            )[0]
        
        if pres.keypoints is None:
            return False, None
            
        kps = pres.keypoints.xy
        if kps is None or len(kps) == 0:
            return False, None

        # Chuyển về CPU để xử lý numpy
        kps_cpu = kps.cpu()
        pts = kps_cpu[0].numpy()
        
        # Kiểm tra đủ keypoints
        if len(pts) < 11:
            return False, None
            
        left_wrist = pts[9]
        right_wrist = pts[10]

        # Kiểm tra giá trị hợp lệ
        if left_wrist[0] <= 0 or left_wrist[1] <= 0 or right_wrist[0] <= 0 or right_wrist[1] <= 0:
            return False, None

        # Tính khoảng cách
        dist = np.linalg.norm(left_wrist - right_wrist)
        h = max(1, y2 - y1)
        dist_norm = dist / float(h)
        
        contact = dist_norm < 0.18
        
        # Log debug (giảm tần suất)
        if np.random.random() < 0.01:
            print(f"📊 [HAND_CONTACT] dist={dist:.2f}, h={h}, dist_norm={dist_norm:.3f}, contact={contact}")
        
        return contact, dist_norm

    except Exception as e:
        print(f"❌ [HAND_CONTACT_ERROR] {e}")
        import traceback
        traceback.print_exc()
        return False, None
#==============================================#
def motion_vertical_ratio_from_hand(orig, person_box, hand_boxes, s):
    if person_box is None:
        s["prev_hand_gray"] = None
        return None

    px1, py1, px2, py2 = person_box

    hands_in_person = []
    for (hx1, hy1, hx2, hy2) in hand_boxes:
        cx = (hx1 + hx2) * 0.5
        cy = (hy1 + hy2) * 0.5
        if (px1 <= cx <= px2) and (py1 <= cy <= py2):
            area = max(1, (hx2 - hx1) * (hy2 - hy1))
            hands_in_person.append((area, (hx1, hy1, hx2, hy2)))

    if not hands_in_person:
        s["prev_hand_gray"] = None
        return None

    hands_in_person.sort(key=lambda x: x[0], reverse=True)
    hx1, hy1, hx2, hy2 = hands_in_person[0][1]

    pad = 0.25
    bw = max(2, hx2 - hx1)
    bh = max(2, hy2 - hy1)
    hx1 = max(0, int(hx1 - pad * bw))
    hy1 = max(0, int(hy1 - pad * bh))
    hx2 = min(WIDTH - 1, int(hx2 + pad * bw))
    hy2 = min(HEIGHT - 1, int(hy2 + pad * bh))

    crop = orig[hy1:hy2, hx1:hx2]
    if crop.size == 0:
        s["prev_hand_gray"] = None
        return None

    crop = cv2.resize(crop, (96, 96))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    prev = s.get("prev_hand_gray", None)
    s["prev_hand_gray"] = gray

    if prev is None:
        return None

    try:
        flow = cv2.calcOpticalFlowFarneback(
            prev, gray,
            None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )
        fx = flow[..., 0]
        fy = flow[..., 1]
        mx = float(np.mean(np.abs(fx)))
        my = float(np.mean(np.abs(fy)))
        denom = mx + my + 1e-6
        return my / denom
    except:
        return None
# =====================================================#
def is_hand_near_person(hand_box, person_box):
    """
    Kiểm tra xem hand box có gần person box không
    """
    if not hand_box or not person_box:
        return False
    
    hx1, hy1, hx2, hy2 = hand_box
    px1, py1, px2, py2 = person_box
    
    # Tính tâm của hand box
    h_center_x = (hx1 + hx2) / 2
    h_center_y = (hy1 + hy2) / 2
    
    # Mở rộng person box thêm 50px để kiểm tra hand box gần đó
    expanded_person = [
        px1 - 50,
        py1 - 50,
        px2 + 50,
        py2 + 50
    ]
    
    # Kiểm tra xem tâm hand box có nằm trong person box mở rộng không
    return (expanded_person[0] <= h_center_x <= expanded_person[2] and 
            expanded_person[1] <= h_center_y <= expanded_person[3])
# =====================================================#
def inspect_step_model_labels():
    """Xem labels của cả 2 model step"""
    out = {}
    try:
        model_live = YOLO(STEP_MODEL_PATH_LIVE)
        out["live"] = model_live.names
        print("📋 Labels STEP LIVE:")
        for idx, name in model_live.names.items():
            print(f"  LIVE  {idx}: {name}")
    except Exception as e:
        print(f"❌ Không thể đọc model live: {e}")

    try:
        model_score = YOLO(STEP_MODEL_PATH_SCORE)
        out["score"] = model_score.names
        print("📋 Labels STEP SCORE:")
        for idx, name in model_score.names.items():
            print(f"  SCORE {idx}: {name}")
    except Exception as e:
        print(f"❌ Không thể đọc model score: {e}")

    return out
#==============================================#  
def normalize_step_label(raw_label, cls_id=None, mapping=None):
    mapping = mapping or STEP_MAPPING_SCORE

    if raw_label is not None:
        key = str(raw_label).strip()
        if key in mapping:
            return mapping[key]

        key_low = key.lower()
        for mk, mv in mapping.items():
            if str(mk).lower() == key_low:
                return mv

    if cls_id is not None:
        try:
            cid = str(int(cls_id))
            if cid in mapping:
                return mapping[cid]

            n = int(cls_id)
            if 0 <= n <= 6:
                return str(n + 1)
        except:
            pass

    return None
#==============================================#         
def infer_step_for_pid(orig, person_box, hand_boxes, s, do_step=True, cam_name=None):
    """
    Phát hiện và tính điểm tích lũy các bước rửa tay trên GPU.
    Fix:
    - numeric fallback
    - Left/Right label fallback
    - debug nhãn YOLO
    - bỏ lỗi step_res / cls_id / conf undefined
    """
    global WIDTH, HEIGHT

    if not do_step or person_box is None:
        return

    pid = s.get('tracker_pid_current', 'unknown')
    cam = cam_name or s.get('cam_name', 'unknown')
    px1, py1, px2, py2 = person_box

    # 1) tìm hand box nằm trong person box
    hands_in_person = []
    for (hx1, hy1, hx2, hy2) in hand_boxes:
        cx, cy = (hx1 + hx2) * 0.5, (hy1 + hy2) * 0.5
        if (px1 <= cx <= px2) and (py1 <= cy <= py2):
            area = max(1, (hx2 - hx1) * (hy2 - hy1))
            hands_in_person.append((area, (hx1, hy1, hx2, hy2)))

    if not hands_in_person:
        # Fallback: tim tay gan person_box (cam goc nghieng, tay rut ra xa)
        # Khi nguoi cha tay (buoc 5,6,7) tay duoi ra ngoai person_box
        person_w = max(1, px2 - px1)
        person_h_val = max(1, py2 - py1)
        expand_x = person_w      # mo rong 1x chieu rong
        expand_y = person_h_val  # mo rong 1x chieu cao
        for (hx1, hy1, hx2, hy2) in hand_boxes:
            hcx = (hx1 + hx2) * 0.5
            hcy = (hy1 + hy2) * 0.5
            if (px1 - expand_x <= hcx <= px2 + expand_x and
                    py1 - expand_y <= hcy <= py2 + expand_y):
                area = max(1, (hx2 - hx1) * (hy2 - hy1))
                hands_in_person.append((area, (hx1, hy1, hx2, hy2)))
        if not hands_in_person:
            return  # thuc su khong co tay gan nguoi

    hands_in_person.sort(key=lambda x: x[0], reverse=True)
    hx1, hy1, hx2, hy2 = hands_in_person[0][1]

    # 2) crop rộng hơn để lấy đủ vùng 2 tay
    pad = 0.6
    bw, bh = max(1, hx2 - hx1), max(1, hy2 - hy1)
    cx, cy = (hx1 + hx2) // 2, (hy1 + hy2) // 2

    person_h = max(1, py2 - py1)
    est_hand_size = max(bw, bh, int(person_h * 0.25))
    half = int(est_hand_size * (1 + pad))

    x1c = max(0, cx - half)
    y1c = max(0, cy - half)
    x2c = min(WIDTH,  cx + half)
    y2c = min(HEIGHT, cy + half)

    hand_crop = orig[y1c:y2c, x1c:x2c]
    if hand_crop.size == 0 or hand_crop.shape[0] < 10 or hand_crop.shape[1] < 10:
        return

    hand_crop = cv2.resize(hand_crop, (640, 640), interpolation=cv2.INTER_LINEAR)

    try:
        with torch.no_grad():
            sres = step_model_live.predict(
                hand_crop,
                imgsz=640,
                conf=0.10,
                verbose=False,
                device=device
            )[0]

        if sres.boxes is None or len(sres.boxes) == 0:
            return

        # init state
        if "step_scores" not in s:
            s["step_scores"] = {str(i): 0.0 for i in range(1, 8)}
        if "steps_seen" not in s:
            s["steps_seen"] = set()
        if "_debug_step_labels_once" not in s:
            s["_debug_step_labels_once"] = set()

        confs = sres.boxes.conf.cpu().numpy()
        cls_ids = sres.boxes.cls.cpu().numpy().astype(int)

        now_ts = time.time()
        yolo_votes = {}

        # map toàn bộ detections
        for i in range(len(cls_ids)):
            cls_id = int(cls_ids[i])
            conf_val = float(confs[i])

            raw_label = sres.names.get(cls_id, str(cls_id))
            step_label = normalize_step_label(raw_label, cls_id, STEP_MAPPING_SCORE)

            dbg_key = f"{cls_id}::{raw_label}"
            if dbg_key not in s["_debug_step_labels_once"]:
                print(f"🧪 STEP LABEL DEBUG realtime cam={cam} pid={pid}: cls_id={cls_id} raw='{raw_label}' -> mapped='{step_label}'")
                s["_debug_step_labels_once"].add(dbg_key)

            if step_label in {"1", "2", "3", "4", "5", "6", "7"}:
                yolo_votes[step_label] = yolo_votes.get(step_label, 0.0) + conf_val
                s["step_scores"][step_label] += conf_val

        if not yolo_votes:
            return

        # lấy bước mạnh nhất frame hiện tại
        best_step = max(yolo_votes, key=yolo_votes.get)
        best_conf = yolo_votes[best_step]

        # streak
        if best_step == s.get("last_step_label"):
            s["step_streak"] = s.get("step_streak", 0) + 1
        else:
            s["last_step_label"] = best_step
            s["step_streak"] = 1

        # cho debug trước: >=1 để không miss step
        if s["step_streak"] >= 1:
            s["last_step_ts"] = now_ts
            s["last_hand_box"] = (hx1, hy1, hx2, hy2)

            if best_step not in s["steps_seen"]:
                s["steps_seen"].add(best_step)
                s["step_counts"] = len(s["steps_seen"])
                print(f"🔥 [PID:{pid}] DETECT NEW STEP: {best_step} | total_unique={s['step_counts']} | conf={best_conf:.3f}")

    except Exception as e:
        debug_log(f"Step detection error: {str(e)}", "ERROR", pid, cam)
#==============================================#
def draw_pose_on_overlay(frame, person_box, color=(0, 255, 255)):
    try:
        x1, y1, x2, y2 = person_box
    except:
        return frame

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return frame

    try:
        with torch.no_grad():
            res = pose_model.predict(crop, conf=0.10, verbose=False, device=device)
        if not res:
            return frame
        pr = res[0]
    except:
        return frame

    if not hasattr(pr, "keypoints") or pr.keypoints is None:
        return frame
    if not hasattr(pr.keypoints, "xy"):
        return frame

    try:
        kps = pr.keypoints.xy[0].cpu().numpy()
    except:
        return frame

    if kps.shape[0] < 11:
        return frame

    for i in range(min(len(kps), 17)):
        px, py = kps[i]
        px = int(px + x1)
        py = int(py + y1)
        cv2.circle(frame, (px, py), 3, color, -1)

    pairs = [(7, 9), (8, 10)]
    for a, b in pairs:
        try:
            ax, ay = kps[a]
            bx, by = kps[b]
            ax, ay = int(ax + x1), int(ay + y1)
            bx, by = int(bx + x1), int(by + y1)
            cv2.line(frame, (ax, ay), (bx, by), color, 2)
        except:
            continue

    return frame


#==============================================#
def draw_arm_pose_on_overlay(frame, person_box, color=(0, 200, 0)):
    try:
        x1, y1, x2, y2 = person_box
    except:
        return frame

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return frame

    try:
        with torch.no_grad():
            res = arm_model.predict(crop, conf=0.10, verbose=False, device=device)
        if not res:
            return frame
        pr = res[0]
    except:
        return frame

    if not hasattr(pr, "keypoints") or pr.keypoints is None:
        return frame
    if not hasattr(pr.keypoints, "xy"):
        return frame

    try:
        kps = pr.keypoints.xy[0].cpu().numpy()
    except:
        return frame

    if kps.shape[0] < 6:
        return frame

    for i in range(6):
        px, py = kps[i]
        px = int(px + x1)
        py = int(py + y1)
        cv2.circle(frame, (px, py), 4, color, -1)

    pairs = [(0, 1), (1, 2), (3, 4), (4, 5)]
    for a, b in pairs:
        try:
            ax, ay = kps[a]
            bx, by = kps[b]
            ax, ay = int(ax + x1), int(ay + y1)
            bx, by = int(bx + x1), int(by + y1)
            cv2.line(frame, (ax, ay), (bx, by), color, 2)
        except:
            continue

    return frame

# ==============================
# FFMPEG RAWVIDEO READER
# ==============================
def restart_camera(state: Dict[str, Any]):
    if state.get("cap") is not None:
        try:
            if hasattr(state["cap"], 'kill'):
                state["cap"].kill()
            elif hasattr(state["cap"], 'release'):
                state["cap"].release()
        except:
            pass

    source = state["rtsp_url"]

    is_file = False
    if os.path.exists(source):
        is_file = True
    elif os.path.exists(os.path.join(os.getcwd(), source)):
        is_file = True
        source = os.path.join(os.getcwd(), source)

    if is_file:
        print(f"📁 [cam {state['cam_name']}] Đang đọc từ FILE: {source}")
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"❌ [cam {state['cam_name']}] Không thể mở file: {source}")
            state["cap"] = None
            return

        fps_video = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"📊 [cam {state['cam_name']}] Video info: {frame_count} frames, {fps_video:.2f} fps, {width}x{height}")

        state["cap"] = cap
        state["is_file_source"] = True
        state["bad_reads"] = 0
        state["last_frame_ts"] = time.time()
        state["last_connect_ts"] = time.time()
        print(f"✅ [cam {state['cam_name']}] Đã mở file thành công")
        return

    print(f"📡 [cam {state['cam_name']}] Đang kết nối RTSP: {source}")
    cmd = [
        "ffmpeg",
        "-rtsp_transport", "tcp",
        
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-use_wallclock_as_timestamps", "1",
        "-i", source,
        "-vf", f"fps={FPS_SAVE},scale={WIDTH}:{HEIGHT}",
        "-pix_fmt", "bgr24",
        "-vcodec", "rawvideo",
        "-an", "-sn",
        "-f", "rawvideo", "-"
    ]
    state["cap"] = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10 ** 8)
    state["is_file_source"] = False
    state["bad_reads"] = 0
    state["last_frame_ts"] = time.time()
    state["last_connect_ts"] = time.time()
#==============================================#
def producer_loop(cam_name):
    global latest_frames
    print(f"📡 Producer started for {cam_name}")
    frame_bytes = WIDTH * HEIGHT * 3

    state = {
        "cap": None,
        "bad_reads": 0,
        "last_connect_ts": 0,
        "last_frame_ts": time.time(),
        "cam_name": cam_name,
        "rtsp_url": get_rtsp_url(cam_name),
        "is_file_source": False,
    }

    def watchdog():
        while not STOP_EVENT.is_set():
            time.sleep(3)
            if state["cap"] is not None and not state.get("is_file_source", False):
                if time.time() - state["last_frame_ts"] > 15:
                    print(f"🚨 WATCHDOG [{cam_name}]: Camera bị treo mạng! Đang giải phóng...")
                    try:
                        if hasattr(state["cap"], 'kill'):
                            state["cap"].kill()
                        else:
                            state["cap"].release()
                    except:
                        pass
                    state["last_frame_ts"] = time.time()

    threading.Thread(target=watchdog, daemon=True).start()

    restart_camera(state)

    while not STOP_EVENT.is_set():
        cap = state["cap"]
        if cap is None:
            print(f"⚠️ [cam {cam_name}] Cap is None, restarting...")
            restart_camera(state)
            time.sleep(1)
            continue

        if state.get("is_file_source", False):
            ret, fr = cap.read()
            if not ret:
                print(f"📁 [cam {cam_name}] Hết video, quay lại đầu...")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.1)
                continue

            # Auto-rotate theo góc camera đã detect từ ROI sink
            fr = preprocess_frame(fr, cam_name)

            if fr.shape[1] != WIDTH or fr.shape[0] != HEIGHT:
                fr = cv2.resize(fr, (WIDTH, HEIGHT))

            state["bad_reads"] = 0
            state["last_frame_ts"] = time.time()

            safe_set_latest_frame(cam_name, fr)
            safe_put_frame_queue(cam_name, fr)

            time.sleep(1.0 / FPS_SAVE)
            continue

        if cap.poll() is not None:
            print(f"❌ Producer [{cam_name}]: ffmpeg dead (code: {cap.poll()}) -> reconnect")
            restart_camera(state)
            time.sleep(0.5)
            continue

        try:
            raw = cap.stdout.read(frame_bytes)
            if not raw or len(raw) != frame_bytes:
                state["bad_reads"] += 1
                if state["bad_reads"] > MAX_BAD_READS:
                    print(f"⚠️ [{cam_name}] Too many bad reads, reconnecting...")
                    restart_camera(state)
                continue
        except Exception as e:
            print(f"❌ [{cam_name}] Read error: {e}")
            restart_camera(state)
            continue

        state["bad_reads"] = 0
        state["last_frame_ts"] = time.time()

        fr = np.frombuffer(raw, np.uint8).reshape((HEIGHT, WIDTH, 3))

        # giải phóng bộ nhớ tạm định kỳ trên Windows khi nhiều camera chạy song song
        if int(time.time()) % 30 == 0:
            gc.collect()

        # Auto-rotate theo góc camera đã detect từ ROI sink
        fr = preprocess_frame(fr, cam_name)

        with camera_locks[cam_name]:
            latest_frames[cam_name] = fr

        try:
            frame_queues[cam_name].put_nowait(fr)
        except Full:
            try:
                _ = frame_queues[cam_name].get_nowait()
                frame_queues[cam_name].put_nowait(fr)
            except:
                pass

    print(f"🧹 Producer [{cam_name}] stopping...")
    if state.get("cap") is not None:
        try:
            if state.get("is_file_source", False):
                state["cap"].release()
            else:
                state["cap"].terminate()
                state["cap"].kill()
        except:
            pass

# ==============================
# MJPEG STREAM
# ==============================
def mjpeg_stream(cam_name: str, tracker_cfg: str):
    rois = load_all_rois(cam_name, WIDTH, HEIGHT)
    sinks = get_start_sink_boxes(rois)
    print(f"📌 MJPEG Viewer started for {cam_name}")

    while not STOP_EVENT.is_set():
        with camera_locks[cam_name]:
            fr = None if latest_frames[cam_name] is None else latest_frames[cam_name].copy()

        if fr is None:
            time.sleep(0.02)
            continue

        draw = fr.copy()
        draw = draw_rois(draw, rois)

        with tracks_lock:
            tracks = latest_tracks_by_cam.get(cam_name, [])[:]

        for tr in tracks:
            x1, y1, x2, y2 = tr["box"]
            tid = tr["id"]
            in_sink = person_in_sink(tr["box"], sinks)

            if in_sink:
                col = (0, 255, 0)
                label = f"PID:{tid} IN_SINK"
            else:
                col = (0, 0, 255)
                label = f"PID:{tid}"

            cv2.rectangle(draw, (x1, y1), (x2, y2), col, 2)
            cv2.putText(draw, label, (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

        ok, jpg = cv2.imencode(".jpg", draw, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
        if not ok:
            continue

        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n\r\n"
        time.sleep(1.0 / FPS_SAVE)
#==============================================#

def mjpeg_stream_custom(cam_name: str, tracker_cfg: str, config: dict, show_boxes: bool = True):
    """MJPEG stream với kích thước tùy chỉnh"""
    rois = load_all_rois(cam_name, WIDTH, HEIGHT)
    sinks = get_start_sink_boxes(rois)
    
    target_w = config['width']
    target_h = config['height']
    target_fps = config['fps']
    
    frame_time = 1.0 / target_fps
    error_count = 0
    max_errors = 10
    
    while not STOP_EVENT.is_set():
        try:
            start_time = time.time()
            
            # Lấy frame với lock
            with camera_locks[cam_name]:
                fr = None if latest_frames[cam_name] is None else latest_frames[cam_name].copy()

            # Kiểm tra frame có tồn tại không
            if fr is None:
                error_count += 1
                if error_count > max_errors:
                    print(f"⚠️ {cam_name}: Không có frame trong {max_errors} lần")
                    time.sleep(1)
                    error_count = 0
                else:
                    time.sleep(0.02)
                continue

            # Reset error count khi có frame
            error_count = 0

            # Kiểm tra frame có hợp lệ không
            if fr.size == 0 or fr.shape[0] == 0 or fr.shape[1] == 0:
                print(f"⚠️ {cam_name}: Frame không hợp lệ (size=0)")
                time.sleep(0.02)
                continue

            # Resize theo chất lượng yêu cầu
            try:
                if fr.shape[1] != target_w or fr.shape[0] != target_h:
                    fr = cv2.resize(fr, (target_w, target_h))
            except Exception as e:
                print(f"❌ {cam_name}: Lỗi resize: {e}")
                time.sleep(0.02)
                continue

            # Copy frame để vẽ
            draw = fr.copy()
            
            # Chỉ vẽ ROI và tracks nếu show_boxes = True
            if show_boxes:
                try:
                    # Vẽ ROI
                    if rois:
                        for name, boxes in rois.items():
                            color = ROI_COLORS.get(name, (200, 200, 200))
                            for (x1, y1, x2, y2) in boxes:
                                # Scale box theo kích thước mới
                                scale_x = target_w / WIDTH
                                scale_y = target_h / HEIGHT
                                sx1 = int(x1 * scale_x)
                                sy1 = int(y1 * scale_y)
                                sx2 = int(x2 * scale_x)
                                sy2 = int(y2 * scale_y)
                                cv2.rectangle(draw, (sx1, sy1), (sx2, sy2), color, 2)
                                cv2.putText(draw, name, (sx1, max(20, sy1 - 5)),
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                    # Vẽ tracks
                    with tracks_lock:
                        tracks = latest_tracks_by_cam.get(cam_name, [])[:]

                    scale_x = target_w / WIDTH
                    scale_y = target_h / HEIGHT

                    for tr in tracks:
                        x1, y1, x2, y2 = tr["box"]
                        # Scale box theo kích thước mới
                        sx1 = int(x1 * scale_x)
                        sy1 = int(y1 * scale_y)
                        sx2 = int(x2 * scale_x)
                        sy2 = int(y2 * scale_y)
                        
                        tid = tr["id"]
                        in_sink = person_in_sink(tr["box"], sinks)

                        if in_sink:
                            col = (0, 255, 0)
                            label = f"PID:{tid}"
                        else:
                            col = (0, 0, 255)
                            label = f"PID:{tid}"

                        cv2.rectangle(draw, (sx1, sy1), (sx2, sy2), col, 2)
                        cv2.putText(draw, label, (sx1, max(18, sy1 - 6)),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
                except Exception as e:
                    print(f"❌ {cam_name}: Lỗi khi vẽ: {e}")
                    # Nếu lỗi khi vẽ, vẫn tiếp tục với frame gốc
                    draw = fr.copy()

            # Kiểm tra draw có hợp lệ không
            if draw is None or draw.size == 0:
                print(f"⚠️ {cam_name}: Draw frame rỗng, bỏ qua")
                time.sleep(0.02)
                continue

            # Nén JPEG
            quality_param = 75 if target_w > 800 else 65
            try:
                ok, jpg = cv2.imencode(".jpg", draw, [int(cv2.IMWRITE_JPEG_QUALITY), quality_param])
                if not ok or jpg is None or len(jpg) == 0:
                    print(f"⚠️ {cam_name}: Lỗi nén JPEG")
                    time.sleep(0.02)
                    continue
            except Exception as e:
                print(f"❌ {cam_name}: Lỗi imencode: {e}")
                time.sleep(0.02)
                continue

            # Gửi frame
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n\r\n"
            
            # Điều chỉnh FPS
            elapsed = time.time() - start_time
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)
                
        except Exception as e:
            print(f"❌ {cam_name}: Lỗi không xác định trong stream: {e}")
            import traceback
            traceback.print_exc()
            time.sleep(0.1)
            continue
            
#==============================================#

# Thêm hàm này vào khoảng dòng 1270
def mjpeg_stream_no_boxes(cam_name: str, config: dict):
    """MJPEG stream KHÔNG vẽ bounding box"""
    target_w = config['width']
    target_h = config['height']
    target_fps = config['fps']
    
    frame_time = 1.0 / target_fps
    
    while not STOP_EVENT.is_set():
        start_time = time.time()
        
        with camera_locks[cam_name]:
            fr = None if latest_frames[cam_name] is None else latest_frames[cam_name].copy()

        if fr is None:
            time.sleep(0.02)
            continue

        # Resize theo chất lượng yêu cầu
        if fr.shape[1] != target_w or fr.shape[0] != target_h:
            fr = cv2.resize(fr, (target_w, target_h))

        # KHÔNG vẽ gì cả, chỉ copy frame gốc
        draw = fr.copy()

        # Nén JPEG
        quality_param = 75 if target_w > 800 else 65
        ok, jpg = cv2.imencode(".jpg", draw, [int(cv2.IMWRITE_JPEG_QUALITY), quality_param])
        if not ok:
            continue

        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n\r\n"
        
        # Điều chỉnh FPS
        elapsed = time.time() - start_time
        if elapsed < frame_time:
            time.sleep(frame_time - elapsed)
# ==============================
# TRANSCODE WORKER
# ==============================
transcode_q: "Queue[Tuple[str, str, float]]" = Queue(maxsize=200)

def transcode_to_h264(tmp_avi: str, out_mp4: str, fps_out: float):
    # Lấy fps thực tế từ hàng đợi truyền sang, mặc định là FPS_SAVE nếu lỗi
    fps_in = float(fps_out) if fps_out else float(FPS_SAVE)
    # Đảm bảo fps_in không quá thấp để tránh lỗi FFMPEG
    fps_in = max(1.0, min(60.0, fps_in))

    fps_view = 25

    cmd = [
        "ffmpeg", "-y",
        "-threads", "2",
        "-r", str(fps_in),      # Ép đọc file đầu vào với FPS thực tế (FPS_SAVE=4)
        "-i", tmp_avi,
        # FIX video tua nhanh: dùng setpts để stretch PTS đúng tỉ lệ fps_in→fps_view
        # Không dùng fps filter đơn thuần vì nó drop frame → tua nhanh
        "-vf", f"setpts={fps_view/fps_in:.4f}*PTS,fps={fps_view}",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "28",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        out_mp4
    ]

    # Chạy FFMPEG và ẩn các log dư thừa để tránh lag luồng
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    try:
        if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 1024:
            if os.path.exists(tmp_avi):
                os.remove(tmp_avi)
                print(f"✅ Transcode OK (Actual FPS: {fps_in:.2f}), đã xóa {os.path.basename(tmp_avi)}")
        else:
            print(f"❌ Transcode THẤT BẠI cho: {tmp_avi}")
    except Exception as e:
        print(f"⚠️ Lỗi lúc dọn dẹp file: {e}")

#==============================================#
def transcode_worker():
    print("🎞️ Transcode worker started")
    while not STOP_EVENT.is_set():
        try:
            tmp_avi, out_mp4, fps_out = transcode_q.get(timeout=1.0)
        except Empty:
            continue

        try:
            transcode_to_h264(tmp_avi, out_mp4, fps_out)
        except Exception as e:
            print("❌ Transcode error:", e)
        finally:
            try:
                transcode_q.task_done()
            except:
                pass

    print("🧹 Transcode worker stopped")


# ==============================
# SESSION WRITER
# ==============================
def make_session_paths(cam_name: str, sid: int, ts: str, pid: int = -1):
    date = ts.split("_")[0]

    session_dir = os.path.join(SEG_DIR, cam_name, date)
    clean_dir = os.path.join(CLEAN_SESSION_DIR, cam_name, date)
    event_dir = os.path.join(EVENT_DIR, cam_name, date)
    raw_dir = os.path.join(RAW_DIR, cam_name, date)

    os.makedirs(session_dir, exist_ok=True)
    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs(event_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)

    if pid is not None and int(pid) >= 0:
        base = f"video_{ts}_{cam_name}_SID{sid:04d}_PID{int(pid)}"
    else:
        base = f"video_{ts}_{cam_name}_SID{sid:04d}"

    out_overlay_mp4 = os.path.join(session_dir, base + ".mp4")
    out_clean_mp4 = os.path.join(clean_dir, base + "_clean.mp4")
    tmp_overlay_avi = out_overlay_mp4.replace(".mp4", ".avi")
    tmp_clean_avi = out_clean_mp4.replace(".mp4", ".avi")

    # Thêm paths cho event clips
    event_overlay = os.path.join(event_dir, base + "_overlay.mp4")
    event_raw = os.path.join(raw_dir, base + "_raw.mp4")

    return tmp_overlay_avi, tmp_clean_avi, out_overlay_mp4, out_clean_mp4, base, event_overlay, event_raw
#==============================================#
def _dbg_path_for_base(cam_name: str, date: str, base: str):
    session_dir = os.path.join(SEG_DIR, cam_name, date)
    os.makedirs(session_dir, exist_ok=True)
    return os.path.join(session_dir, base + "_debug.txt")
#==============================================#
def dbg_write(s: Dict[str, Any], msg: str):
    try:
        p = s.get("debug_path")
        if not p:
            return
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")
    except:
        pass
#==============================================#
def open_ffmpeg_writer(output_path, fps=None):
    target_fps = fps if fps is not None else FPS_SAVE 
    
    cmd = [
        'ffmpeg',
        '-y',
        '-f', 'rawvideo',
        '-vcodec', 'rawvideo',
        '-pix_fmt', 'bgr24',
        '-s', f"{WIDTH}x{HEIGHT}",
        '-r', str(target_fps),  # Định nghĩa tốc độ frame gửi vào pipe
        '-i', '-', 
        '-c:v', 'libx264',
        '-preset', 'ultrafast',
        '-tune', 'zerolatency',
        '-crf', '25',
        '-pix_fmt', 'yuv420p',
        '-r', str(target_fps),  # Ép file MP4 đầu ra giữ đúng tốc độ này
        '-vsync', 'cfr',        # Ép hằng số khung hình (Constant Frame Rate)
        output_path
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
#==============================================#
def open_writers(tmp_overlay_avi: str, tmp_clean_avi: str):
    vw_ol = cv2.VideoWriter(tmp_overlay_avi, cv2.VideoWriter_fourcc(*"XVID"), FPS_SAVE, (WIDTH, HEIGHT))
    vw_cl = cv2.VideoWriter(tmp_clean_avi, cv2.VideoWriter_fourcc(*"XVID"), FPS_SAVE, (WIDTH, HEIGHT))
    return vw_ol, vw_cl
#==============================================#
def write_summary_and_csv(cam_name: str, session_data: Dict[str, Any]):
    """Ghi summary JSON và CSV ngay khi session kết thúc (Bản nâng cấp Luận văn)"""
    try:
        s = session_data
        base_name = os.path.basename(s["out_overlay_mp4"])

        # 1. Lấy thông tin thời gian
        ts = s.get("session_start_ts", datetime.now().strftime("%Y%m%d_%H%M%S"))
        date = ts.split("_")[0]
        hour = ts.split("_")[1][:2] + "h"

        # 2. Thu thập các chỉ số AI
        step_counts = int(s.get("step_counts", 0) or 0)
        raw_active = float(s.get("active_in_sink_sec", 0) or 0)

        # === FIX: Clamp active_sec theo thời gian session thực sự chạy ===
        # Dùng wall_start_ts (lúc session START) làm mốc, không dùng time.time() (lúc close)
        wall_start = s.get("wall_start_ts")
        wall_end   = s.get("end_time") or time.time()
        if wall_start:
            session_wall_sec = max(0.0, float(wall_end) - float(wall_start))
            active_sec = min(raw_active, session_wall_sec)
            if raw_active > session_wall_sec + 1.0:
                print(f"⏱️ active_sec clamp: raw={raw_active:.1f}s → {active_sec:.1f}s "
                      f"(session wall={session_wall_sec:.1f}s)")
        else:
            active_sec = raw_active
        
        # Chỉ số nước và hiệu năng
        water_time = float(s.get("water_time", 0.0))
        actual_fps = s.get("actual_fps", FPS_SAVE)

        # Chỉ số tư thế
        forearm_list = s.get("forearm_list", [])
        avg_far = float(np.mean(forearm_list)) if forearm_list else 0.0
        pose_frames = int(s.get("hand_pose_frames", 0) or 0)
        above_frames = int(s.get("hand_above_elbow_frames", 0) or 0)
        above_ratio = (above_frames / float(pose_frames)) if pose_frames > 0 else 0.0

        # Chỉ số chuyển động
        m_frames = int(s.get("motion_frames", 0) or 0)
        m_sum = float(s.get("motion_vertical_sum", 0.0) or 0.0)
        motion_v = (m_sum / float(m_frames)) if m_frames > 0 else 0.0

        # Chỉ số tiếp xúc tay
        hc_frames = int(s.get("hand_contact_frames", 0) or 0)
        hc_ok = int(s.get("hand_contact_ok_frames", 0) or 0)
        hand_contact_ratio = (hc_ok / float(hc_frames)) if hc_frames > 0 else 0.0

        # === THÊM CÁC BIẾN PHÁT HIỆN VẬT THỂ ===
        jewelry_detected = s.get("jewelry_detected", [])
        foreign_object = s.get("foreign_object", None)
        watch_detected = s.get("watch_detected", False)
        brush_detected = s.get("brush_detected", False)
        goggles_detected = s.get("goggles_detected", False)

        # 3. Chấm điểm tổng hợp theo trọng số luận văn
        wash_type, reason = classify_wash_type(
            active_sec=active_sec, 
            step_counts=step_counts,
            motion_v=motion_v,
            pose_ratio=above_ratio,
            water_sec=water_time
        )

        # 4. Tạo summary data (BỔ SUNG ĐẦY ĐỦ CÁC BIẾN)
        summary_data = {
            "base_name": base_name,
            "cam": cam_name,
            "wash_type": wash_type,
            "active_sec": round(active_sec, 2),
            "water_time": round(water_time, 2),
            "actual_fps": actual_fps,
            "step_counts": step_counts,
            "avg_far": round(avg_far, 4),
            "above_ratio": round(above_ratio, 4),
            "motion_v": round(motion_v, 4),
            "hand_contact_ratio": round(hand_contact_ratio, 4),
            
            # === THÊM 4 DÒNG NÀY ===
            "jewelry_detected": jewelry_detected,
            "foreign_object": foreign_object,
            "watch_detected": watch_detected,
            "brush_detected": brush_detected,
            "goggles_detected": goggles_detected,
            
            "sid": s.get("sid", 0),
            "pid": s.get("original_pid", -1),
            "classification_reason": reason,
            "start_str": datetime.strptime(ts, "%Y%m%d_%H%M%S").strftime("%H:%M:%S %d-%m-%Y"),
        }

        # Lưu JSON
        summary_path = s["out_overlay_mp4"].replace(".mp4", ".summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, ensure_ascii=False, indent=2)
            
        if os.path.exists(os.path.dirname(s["event_overlay"])):
            with open(s["event_overlay"].replace(".mp4", ".summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary_data, f, ensure_ascii=False, indent=2)

        # 5. Ghi vào file CSV báo cáo (giữ nguyên)
        header = ["STT", "Gio_bat_dau", "Gio_ket_thuc", "Video", "Su_dung_DD_VST_NK4_percent", "Su_dung_DD_VST_Thuong_quy", "Ghi_chu", "Thời lượng", "Xem_video"]
        
        start_dt = datetime.strptime(ts, "%Y%m%d_%H%M%S")
        duration_vid = (s.get("frames_written", 0) / float(actual_fps))
        end_dt = start_dt + timedelta(seconds=duration_vid)
        
        watch_link = f"<a href='/watch?file={quote(base_name)}'>▶ Xem</a>"

        for path in csv_paths(cam_name, date, hour).values():
            current_stt = get_next_stt(path)
            row_data = [
                current_stt,
                start_dt.strftime("%H:%M:%S %d-%m-%Y"),
                end_dt.strftime("%H:%M:%S %d-%m-%Y"),
                base_name,
                "x" if wash_type == "Ngoai_khoa" else "",
                "x" if wash_type == "Thuong_quy" else "",
                reason,
                f"{active_sec:.1f}s",
                watch_link
            ]
            try:
                with open(path, "a+", encoding="utf-8", newline="") as f:
                    f.seek(0)
                    if not f.read(1): csv.writer(f).writerow(header)
                    csv.writer(f).writerow(row_data)
            except Exception as e:
                print(f"❌ LỖI GHI CSV: {e}")

    except Exception as e:
        print(f"⚠️ LỖI KHI GHI SUMMARY/CSV: {e}")
        traceback.print_exc()
#==============================================#
def create_event_clips(session_data: Dict[str, Any]):
    """Tạo event clips (raw và overlay) từ session video"""
    try:
        s = session_data
        source_video = s["out_overlay_mp4"]
        event_overlay = s["event_overlay"]
        event_raw = s["event_raw"]

        if not os.path.exists(source_video):
            print(f"⚠️ Không tìm thấy source video để tạo event clips: {source_video}")
            return

        # Copy toàn bộ video (có thể cắt sau nếu cần)
        shutil.copy2(source_video, event_overlay)

        # Tạo raw clip từ clean session
        clean_source = s["out_clean_mp4"]
        if os.path.exists(clean_source):
            shutil.copy2(clean_source, event_raw)

        print(f"🎬 ĐÃ TẠO EVENT CLIPS: {event_overlay}")

    except Exception as e:
        print(f"⚠️ LỖI TẠO EVENT CLIPS: {e}")

# ==============================
# CUTTER LOOP (Tích hợp phân tích)
# ==============================
# ==============================
# PER-PID PRE-BUFFER
# ==============================
class PerPidPreBuffer:
    """
    Prebuffer riêng cho từng PID.
    Mỗi PID tích lũy frame từ lúc tracker thấy lần đầu.
    Khi session bắt đầu, flush từ (sink_entry_ts - pre_sec của PID đó).
    """
    def __init__(self, pre_sec: int, fps: int):
        self.default_pre_sec = pre_sec
        self.fps = fps
        self._buffers = {}
        # mỗi PID có maxlen riêng theo pre_sec của chính nó

    def _make_buffer(self, pre_sec: int, now: float):
        max_frames = int((pre_sec + 300) * self.fps)
        return {
            "pre_sec": pre_sec,
            "frames": deque(maxlen=max_frames),
            "timestamps": deque(maxlen=max_frames),
            "first_seen_ts": now,
            "last_seen_ts": now,
            "sink_entry_ts": None,
        }

    def register(self, pid: int, now: float, pre_sec: int = None):
        if pid not in self._buffers:
            use_pre = int(pre_sec if pre_sec is not None else self.default_pre_sec)
            self._buffers[pid] = self._make_buffer(use_pre, now)

    def set_pre_sec(self, pid: int, pre_sec: int, now: float = None):
        """
        Cập nhật pre_sec riêng cho PID.
        Giữ lại dữ liệu cũ khi nới buffer.
        """
        if now is None:
            now = time.time()

        pre_sec = int(pre_sec)

        if pid not in self._buffers:
            self._buffers[pid] = self._make_buffer(pre_sec, now)
            return

        b = self._buffers[pid]
        old_frames = list(b["frames"])
        old_ts = list(b["timestamps"])
        old_first_seen = b.get("first_seen_ts", now)
        old_last_seen = b.get("last_seen_ts", now)
        old_sink_entry = b.get("sink_entry_ts")

        new_max_frames = int((pre_sec + 300) * self.fps)

        b["pre_sec"] = pre_sec
        b["frames"] = deque(old_frames[-new_max_frames:], maxlen=new_max_frames)
        b["timestamps"] = deque(old_ts[-new_max_frames:], maxlen=new_max_frames)
        b["first_seen_ts"] = old_first_seen
        b["last_seen_ts"] = old_last_seen
        b["sink_entry_ts"] = old_sink_entry

    def push(self, pid: int, frame, now: float):
        if pid not in self._buffers:
            self.register(pid, now)
        b = self._buffers[pid]
        b["frames"].append(frame.copy())
        b["timestamps"].append(now)
        b["last_seen_ts"] = now

    def mark_entered_sink(self, pid: int, now: float):
        if pid in self._buffers and self._buffers[pid]["sink_entry_ts"] is None:
            self._buffers[pid]["sink_entry_ts"] = now
            print(f"📍 PID={pid}: Đánh dấu vào sink lúc {datetime.fromtimestamp(now).strftime('%H:%M:%S')}")

    def flush(self, pid: int):
        if pid not in self._buffers:
            return []

        b = self._buffers[pid]
        frames = list(b["frames"])
        timestamps = list(b["timestamps"])
        sink_entry_ts = b.get("sink_entry_ts")
        pre_sec = int(b.get("pre_sec", self.default_pre_sec))
        first_seen_ts = b.get("first_seen_ts", timestamps[0] if timestamps else None)

        if not timestamps:
            return []

        # FIX: cutoff = min(sink_entry_ts - pre_sec, first_seen_ts)
        # → luôn bao gồm từ lúc PID đầu tiên xuất hiện,
        #   kể cả khi người đứng đợi lâu trước khi vào sink.
        if sink_entry_ts is None:
            cutoff_ts = first_seen_ts if first_seen_ts is not None else timestamps[0]
        else:
            cutoff_by_pre = sink_entry_ts - pre_sec
            cutoff_ts = min(cutoff_by_pre, first_seen_ts) if first_seen_ts is not None else cutoff_by_pre

        start_idx = 0
        for i, ts in enumerate(timestamps):
            if ts >= cutoff_ts:
                start_idx = i
                break

        return frames[start_idx:]

    def get_sink_entry_ts(self, pid: int, fallback: float = None) -> float:
        if pid in self._buffers:
            st = self._buffers[pid].get("sink_entry_ts")
            if st is not None:
                return st
        return fallback if fallback is not None else time.time()

    def get_first_seen_ts(self, pid: int, fallback: float = None) -> float:
        if pid in self._buffers:
            return self._buffers[pid]["first_seen_ts"]
        return fallback if fallback is not None else time.time()

    def get_duration_visible(self, pid: int, now: float) -> float:
        if pid not in self._buffers:
            return 0.0
        return now - self._buffers[pid]["first_seen_ts"]

    def transfer(self, old_pid: int, new_pid: int):
        if old_pid not in self._buffers:
            return

        buf_old = self._buffers.pop(old_pid)

        if new_pid in self._buffers:
            buf_new = self._buffers[new_pid]

            old_sink = buf_old.get("sink_entry_ts")
            new_sink = buf_new.get("sink_entry_ts")
            if old_sink is not None and new_sink is not None:
                buf_new["sink_entry_ts"] = min(old_sink, new_sink)
            elif old_sink is not None:
                buf_new["sink_entry_ts"] = old_sink

            old_fs = buf_old.get("first_seen_ts", float("inf"))
            new_fs = buf_new.get("first_seen_ts", float("inf"))
            buf_new["first_seen_ts"] = min(old_fs, new_fs)

            # giữ pre_sec lớn hơn để không mất buffer khi merge
            buf_new["pre_sec"] = max(
                int(buf_new.get("pre_sec", self.default_pre_sec)),
                int(buf_old.get("pre_sec", self.default_pre_sec)),
            )

            new_max_len = int((buf_new["pre_sec"] + 300) * self.fps)
            combined_f = (list(buf_old["frames"]) + list(buf_new["frames"]))[-new_max_len:]
            combined_ts = (list(buf_old["timestamps"]) + list(buf_new["timestamps"]))[-new_max_len:]

            buf_new["frames"] = deque(combined_f, maxlen=new_max_len)
            buf_new["timestamps"] = deque(combined_ts, maxlen=new_max_len)
            buf_new["last_seen_ts"] = max(buf_old["last_seen_ts"], buf_new["last_seen_ts"])
        else:
            self._buffers[new_pid] = buf_old

    def remove(self, pid: int):
        self._buffers.pop(pid, None)

    def cleanup_lost(self, live_pids: set, now: float, hold_sec: float = 60):
        to_del = [
            pid for pid, b in self._buffers.items()
            if pid not in live_pids and (now - b["last_seen_ts"]) > hold_sec
        ]
        for pid in to_del:
            del self._buffers[pid]
        if to_del:
            print(f"🧹 PerPidPreBuffer: cleaned {len(to_del)} lost PIDs")

    def __len__(self):
        return len(self._buffers)


# ==============================
# GLOBAL CAMERA FRAME BUFFER
# ==============================
# Mỗi camera giữ 1 rolling buffer theo wall-clock — không phụ thuộc PID.
# Khi session mới mở (dù PID bị che khuất trước đó), ta kéo ngược từ
# buffer này thay vì từ per-pid prebuffer (vốn có thể trống).
#
# Lưu frame dạng JPEG bytes để tiết kiệm RAM:
#   Raw:  640×360×3 = ~691 KB/frame × 720 frames = ~475 MB/camera  ❌
#   JPEG: ~15-30 KB/frame × 720 frames = ~14-22 MB/camera           ✅
#
# 7 cameras × 180s × 4fps × 20KB ≈ 340 MB total — chấp nhận được
CAM_FRAME_BUFFER_SEC = 120          # giảm RAM: rolling window 2 phút là đủ cho kéo lùi clip
CAM_FRAME_BUFFER_JPEG_QUALITY = 70  # JPEG quality (0-100)

class CamFrameBuffer:
    """
    Rolling buffer toàn camera — ghi mọi frame bất kể PID nào.
    Lưu dạng JPEG bytes để tiết kiệm RAM (~20x so với raw numpy).
    flush_from(cutoff_ts) → list of (np.ndarray BGR, float ts)
    """
    def __init__(self, max_sec: int, fps: int, jpeg_quality: int = 70):
        self._max = int(max_sec * fps)
        self._frames   = deque(maxlen=self._max)   # JPEG bytes
        self._timestamps = deque(maxlen=self._max) # float wall-clock
        self._lock = threading.Lock()
        self._encode_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]

    def push(self, frame: np.ndarray, ts: float):
        ok, buf = cv2.imencode(".jpg", frame, self._encode_params)
        if not ok:
            return
        with self._lock:
            self._frames.append(buf)        # np.ndarray of uint8 (JPEG)
            self._timestamps.append(ts)

    def flush_from(self, cutoff_ts: float):
        """Trả về list of (frame_bgr, ts) với ts >= cutoff_ts."""
        with self._lock:
            frames_snap = list(self._frames)
            ts_snap     = list(self._timestamps)

        result = []
        for buf, t in zip(frames_snap, ts_snap):
            if t >= cutoff_ts:
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if img is not None:
                    result.append((img, t))
        return result

    def oldest_ts(self) -> float:
        with self._lock:
            return float(self._timestamps[0]) if self._timestamps else time.time()

    def newest_ts(self) -> float:
        with self._lock:
            return float(self._timestamps[-1]) if self._timestamps else time.time()

    def size(self) -> int:
        with self._lock:
            return len(self._frames)

    def ram_mb(self) -> float:
        """Ước tính RAM dùng (MB)."""
        with self._lock:
            total = sum(len(b) for b in self._frames)
        return total / 1024 / 1024


# Khởi tạo 1 buffer per camera — được điền trong cutter_loop
cam_frame_buffers: Dict[str, CamFrameBuffer] = {}


def cutter_loop(cam_name):
    print(f"✂️ Cutter started for {cam_name} (tích hợp phân tích)")

    global latest_tracks, cam_frame_buffers

    # Khởi tạo global camera frame buffer cho camera này
    cam_frame_buffers[cam_name] = CamFrameBuffer(
        max_sec=CAM_FRAME_BUFFER_SEC,
        fps=FPS_SAVE,
        jpeg_quality=CAM_FRAME_BUFFER_JPEG_QUALITY,
    )
    print(f"📦 CamFrameBuffer [{cam_name}]: max {CAM_FRAME_BUFFER_SEC}s = "
          f"{int(CAM_FRAME_BUFFER_SEC * FPS_SAVE)} frames (JPEG q={CAM_FRAME_BUFFER_JPEG_QUALITY})")

    pid_sessions: Dict[int, Dict[str, Any]] = {}
    rois = load_all_rois(cam_name, WIDTH, HEIGHT)
    start_sinks = get_start_sink_boxes(rois)
    washing_boxes = get_washing_zone_boxes(rois)

    print(f"📌 Cutter init cam={cam_name}, rois={list(rois.keys())}, start_sinks={len(start_sinks)}, washing_boxes={len(washing_boxes)}")
    # ===+++++++++++ ===
    if cam_name in ["cam3", "cam4", "cam6"]: 
        DIST_X_START_THR = 30   
        IO_MIN_GHOST_THR = 0.8  
        MERGE_DIST_THR = 80     
    else: 
        DIST_X_START_THR = 150  
        IO_MIN_GHOST_THR = 0.7
        MERGE_DIST_THR = 200
    # ===+++++++++++ ===
    # Per-PID prebuffer: mỗi PID tích lũy frame riêng từ lúc xuất hiện
    pid_prebuf = PerPidPreBuffer(pre_sec=PRE_SEC, fps=FPS_SAVE)

    frame_id = 0
    next_tick = time.time()
    dt = 1.0 / float(FPS_SAVE)
    last_gray_tap = None
    last_tracks = []
    last_hand_boxes = []

    session_counter = 0

    # ================================================================
    # IDENTITY REGISTRY: khoa SID+PID vao 1 nguoi vat ly cu the
    # Giai quyet van de bbox nhay / PID troi sang nguoi khac
    # iid = identity id, tang dan, khong bao gio tai su dung
    # ================================================================
    identity_registry = {}
    # {iid: {
    #     "sid": int or None,       # SID da khoa cho nguoi nay
    #     "color_hist": np.array,   # histogram mau ao luc dau
    #     "first_bbox": tuple,      # bbox luc vao sink lan dau
    #     "last_bbox": tuple,       # bbox moi nhat
    #     "last_seen_ts": float,
    #     "active": bool,           # False khi nguoi da ra han
    # }}
    identity_counter = 0

    def _get_color_hist(frame, bbox):
        """Lay hist mau ao. Tra ve None neu bbox la tay/canh tay."""
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            return None
        aspect = w / max(h, 1)
        area   = w * h
        # bbox tay/canh tay: dien tich nho hoac aspect ratio bat thuong
        if area < 3000:
            return None
        if aspect > 2.5 or aspect < 0.15:
            return None
        # Lay vung than ao (tranh dau va tay)
        ty1 = y1 + int(h * 0.20)
        ty2 = y1 + int(h * 0.60)
        torso = frame[ty1:ty2, x1:x2]
        if torso.size == 0:
            return None
        try:
            hsv  = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [12, 6], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            return hist.flatten()
        except:
            return None

    def _is_body_bbox(bbox):
        """Kiem tra bbox co phai than nguoi khong (khong phai tay/canh tay)."""
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            return False
        return w * h >= 3000 and 0.15 <= (w / max(h, 1)) <= 2.5

    def find_or_create_identity(pid, bbox, frame, now):
        """
        Tim identity da co hoac tao moi cho PID nay.
        Tra ve iid (int). 1 iid = 1 nguoi vat ly = 1 SID.
        3 lop nhan dien:
          Lop 1: position (bbox gan sink zone)
          Lop 2: color_hist (mau ao, chi dung khi bbox la than nguoi)
          Lop 3: timing_bonus (moi mat tich < 10s -> uu tien match)
        """
        nonlocal identity_counter

        # PID nay da co iid -> dung luon
        s_cur = pid_sessions.get(pid, {})
        if s_cur.get("iid") is not None:
            iid = s_cur["iid"]
            if iid in identity_registry:
                identity_registry[iid]["last_bbox"]    = bbox
                identity_registry[iid]["last_seen_ts"] = now
                identity_registry[iid]["active"]       = True
                old_first = identity_registry[iid].get("first_seen_ts")
                identity_registry[iid]["first_seen_ts"] = now if old_first is None else min(old_first, now)
            return iid

        hist_new = _get_color_hist(frame, bbox)
        is_body  = _is_body_bbox(bbox)

        best_iid   = None
        best_score = 0.0

        for iid, identity in identity_registry.items():
            time_since = now - identity["last_seen_ts"]
            if time_since > POST_SEC + 10:
                continue

            # -- Lop 1: Position --
            lx1, ly1, lx2, ly2 = identity["last_bbox"]
            bx1, by1, bx2, by2 = bbox
            lcx = (lx1 + lx2) / 2
            lcy = (ly1 + ly2) / 2
            bcx = (bx1 + bx2) / 2
            bcy = (by1 + by2) / 2
            dist_last = ((lcx-bcx)**2 + (lcy-bcy)**2)**0.5
            fx1, fy1, fx2, fy2 = identity["first_bbox"]
            fcx = (fx1 + fx2) / 2
            fcy = (fy1 + fy2) / 2
            dist_first = ((fcx-bcx)**2 + (fcy-bcy)**2)**0.5
            pos_score = max(0.0, 1.0 - min(dist_last, dist_first) / 250.0)

            # -- Lop 2: Color --
            color_score = 0.5  # neutral
            if hist_new is not None and identity.get("color_hist") is not None:
                try:
                    raw = cv2.compareHist(
                        hist_new.reshape(-1, 1).astype(np.float32),
                        identity["color_hist"].reshape(-1, 1).astype(np.float32),
                        cv2.HISTCMP_CORREL
                    )
                    color_score = max(0.0, float(raw))
                except:
                    color_score = 0.5
            # Neu bbox hien tai la tay (bi che) -> khong phat color

            # -- Lop 3: Timing bonus --
            if time_since < 10:
                timing_bonus = 1.0
            elif time_since < 30:
                timing_bonus = 0.5
            else:
                timing_bonus = 0.0
            # Sau khi tính color_score
            # Nếu màu áo KHÁC HẲN (color_score < 0.3) -> nguoi khac, khong match du timing
            if color_score < 0.3 and hist_new is not None and identity.get("color_hist") is not None:
                # Manh quyet dinh: mau ao khac -> nguoi khac
                score = 0.0  # force no match
                continue
            score = 0.35 * pos_score + 0.45 * color_score + 0.20 * timing_bonus

            if score > 0.50 and score > best_score:
                best_score = score
                best_iid   = iid

        if best_iid is not None:
            reg = identity_registry[best_iid]
            if is_body and hist_new is not None:
                reg["color_hist"] = hist_new  # update hist khi thay than nguoi
            reg["last_bbox"]    = bbox
            reg["last_seen_ts"] = now
            reg["active"]       = True
            old_first = reg.get("first_seen_ts")
            reg["first_seen_ts"] = now if old_first is None else min(old_first, now)
            print(f"🔒 PID={pid} match iid={best_iid} "
                  f"SID={reg['sid']} score={best_score:.2f}")
            return best_iid

        # Nguoi moi hoan toan
        identity_counter += 1
        iid_new = identity_counter
        identity_registry[iid_new] = {
            "sid":           None,
            "color_hist":    hist_new,
            "first_bbox":    bbox,
            "last_bbox":     bbox,
            "first_seen_ts": now,
            "last_seen_ts":  now,
            "active":        True,
        }
        print(f"🆕 PID={pid} tao identity moi iid={iid_new} "
              f"(is_body={is_body})")
        return iid_new

    tracker_cfg = DEFAULT_TRACKER
    # === THÊM HÀM NÀY VÀO ĐÂY ===
    def find_existing_session_by_location(person_box, current_time, time_threshold=10, exclude_pid=None, features=None, is_water_on=False):
        px_center = (person_box[0] + person_box[2]) / 2
        py_center = (person_box[1] + person_box[3]) / 2
        INACTIVE_LIMIT = 5.0

        def estimate_gender(feat):
            if not feat or 'shoulder_hip_ratio' not in feat: return 'unknown'
            ratio = feat['shoulder_hip_ratio']
            if ratio > 1.25: return 'male'
            if ratio < 1.15: return 'female'
            return 'unknown'
        
        best_match = None
        max_combined_score = 0 

        for pid, s in pid_sessions.items():
            if exclude_pid is not None and pid == exclude_pid: continue

            if "inactive_since" in s and (current_time - s["inactive_since"]) > INACTIVE_LIMIT: continue

            # === FIX QUAN TRỌNG: Không gộp vào session ĐANG ACTIVE còn thấy người ===
            if s.get("in_session", False):
                last_seen = float(s.get("last_seen_ts", 0) or 0)
                time_since_seen = current_time - last_seen
                # Nếu session đang active và người cũ vẫn còn thấy (< 5s) → đây là người KHÁC
                if time_since_seen < 5.0:
                    continue  # KHÔNG gộp — người này là người mới khác hẳn

            if not s.get("in_session", False):
                if not s.get("end_time") or (current_time - s["end_time"]) > 15: continue

            last_box = s.get("last_box")
            if not last_box: continue
            
            lx_center = (last_box[0] + last_box[2]) / 2
            ly_center = (last_box[1] + last_box[3]) / 2
            dist = math.dist((px_center, py_center), (lx_center, ly_center))
            
            dist_threshold = 200 if cam_name == "cam7" else 150
            
            if dist < dist_threshold:
                feat_old = get_reliable_features(s)
                similarity = compute_similarity(features, feat_old) if features and feat_old else 0.5
                
                if "hand_trajectory" in s and len(s["hand_trajectory"]) > 5:
                    start_pt = s["hand_trajectory"][0]
                    end_pt = s["hand_trajectory"][-1]
                    y_move = end_pt[1] - start_pt[1] 
                    if y_move > 30 and py_center < ly_center:
                        similarity -= 0.4

                g_new = estimate_gender(features)
                g_old = estimate_gender(feat_old)
                if g_new != 'unknown' and g_old != 'unknown' and g_new != g_old:
                    similarity -= 0.5

                merge_threshold = 0.5 if is_water_on else 0.7

                dist_score = 1 - min(1, dist / dist_threshold)
                combined_score = 0.3 * dist_score + 0.7 * similarity
                
                if combined_score > merge_threshold and combined_score > max_combined_score:
                    max_combined_score = combined_score
                    best_match = pid

        if best_match:
            print(f"🔄 MERGE SUCCESS: PID {exclude_pid} -> {best_match} | Score: {max_combined_score:.2f}")
        return best_match
    # === KẾT THÚC THÊM HÀM ===

    def find_recent_session_pid_for_identity(iid, current_time, person_box, exclude_pid=None):
        """
        Tìm session đang chạy hoặc vừa mới chạy của cùng identity để tránh mở clip trùng.
        Chỉ dùng để CHẶN duplicate/overlap clip, không dùng để gộp người khác nhau.
        """
        if iid is None or iid not in identity_registry:
            return None

        target_sid = identity_registry[iid].get("sid")
        if target_sid is None:
            return None

        px, py = center_xy(person_box)
        best_pid = None
        best_score = -1.0

        for other_pid, other_s in pid_sessions.items():
            if exclude_pid is not None and other_pid == exclude_pid:
                continue
            if not isinstance(other_s, dict):
                continue
            if other_s.get("sid") != target_sid:
                continue

            in_session = bool(other_s.get("in_session", False))
            end_time = float(other_s.get("end_time", 0) or 0)
            recent_closed = (not in_session) and end_time > 0 and (current_time - end_time) <= DUPLICATE_SESSION_WINDOW_SEC
            if not in_session and not recent_closed:
                continue

            last_box = other_s.get("last_box")
            if not last_box:
                continue
            ox, oy = center_xy(last_box)
            dist = math.dist((px, py), (ox, oy))
            if dist > DUPLICATE_SESSION_DIST_PX and not in_session:
                continue

            last_seen = float(other_s.get("last_seen_ts", 0) or 0)
            age = max(0.0, current_time - last_seen)
            score = (1000.0 if in_session else 100.0) - age - dist * 0.01
            if score > best_score:
                best_score = score
                best_pid = other_pid

        return best_pid

    def close_session(pid: int, reason: str):
            s = pid_sessions.get(pid)
            if not s:
                return
            
            # 1. Tính toán FPS thực tế TRƯỚC (Để lấy dữ liệu thật)
            total_frames = s.get("frames_written", 0)
            elapsed_wall = time.time() - s.get("wall_start_ts", time.time())
            # Nếu máy quá lag, elapsed_wall sẽ lớn, actual_fps sẽ nhỏ lại
            actual_fps = total_frames / elapsed_wall if elapsed_wall > 0.5 else FPS_SAVE
            s["actual_fps"] = round(actual_fps, 2)
            # ---------------------------------------------------

            
            fixed_pid = get_fixed_pid_from_session(s, pid)
            tracker_pid_current = int(s.get("tracker_pid_current", pid) or pid)

            dbg_write(s, f"CLOSE reason={reason}")

            # 1. Đóng các luồng FFmpeg Pipe (Cực kỳ quan trọng để lưu được file MP4)
            try:
                if s.get("writer_ol"):
                    s["writer_ol"].stdin.close()  # Đóng đầu vào dữ liệu
                    try:
                        s["writer_ol"].wait(timeout=5)  # Đợi FFmpeg hoàn tất file
                    except subprocess.TimeoutExpired:
                        s["writer_ol"].kill()     # Nếu treo quá 5s thì cưỡng ép tắt
                
                if s.get("writer_clean"):
                    s["writer_clean"].stdin.close()
                    try:
                        s["writer_clean"].wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        s["writer_clean"].kill()
            except Exception as e:
                print(f"⚠️ Lỗi khi đóng FFmpeg Pipe cho PID {fixed_pid}: {e}")

            out_ol = s.get("out_overlay_mp4")
            session_base = s.get("session_base")

            print(f"🛑 END session_pid={fixed_pid}: {session_base} ({reason}) - "
                  f"StepCount={s.get('step_counts', 0)}")

            # 2. Lưu Metadata (Giữ nguyên logic của bạn nhưng bỏ các biến avi không dùng)
            try:
                if out_ol:
                    meta_info = {
                        "session_base": session_base,
                        "sid": s.get("sid"),
                        "original_pid": fixed_pid,
                        "tracker_pid_current": tracker_pid_current,
                        "pid_history": s.get("pid_history", [tracker_pid_current]),
                        "cam_name": cam_name,
                        "start_time": s.get("session_start_ts"),
                        "end_time": datetime.now().strftime("%Y%m%d_%H%M%S"),
                        "reason": reason,
                        "step_counts": s.get("step_counts", 0),
                        "active_sec": s.get("active_in_sink_sec", 0),
                        "frames_written": s.get("frames_written", 0)
                    }
                    meta_path = out_ol.replace(".mp4", ".meta.json")
                    with open(meta_path, "w", encoding="utf-8") as f:
                        json.dump(meta_info, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"⚠️ LỖI LƯU META: {e}")

            # 3. Tích hợp phân tích và tạo Clip (File MP4 đã sẵn sàng ở bước 1)
            try:
                # Set end_time TRƯỚC để write_summary dùng được để clamp active_sec
                s["end_time"] = time.time()
                s["closed"] = True
                # Ghi summary và CSV
                write_summary_and_csv(cam_name, s)

                # Tạo event clips (Copy từ file gốc ra thư mục event)
                create_event_clips(s)
            except Exception as e:
                print(f"⚠️ Lỗi hậu kỳ session: {e}")
            # 4. Dọn dẹp session khỏi bộ nhớ
            pid_prebuf.remove(pid)
            pid_sessions.pop(pid, None)
            if tracker_pid_current != pid:
                pid_prebuf.remove(tracker_pid_current)
                pid_sessions.pop(tracker_pid_current, None)
    

    while not STOP_EVENT.is_set():
        fr = None
        try:
            fr = frame_queues[cam_name].get(timeout=0.5)
        except Empty:
            continue

        if STOP_EVENT.is_set():
            break

        orig = fr.copy()
        # Push vào global camera buffer NGAY — trước mọi xử lý
        # → đảm bảo mọi frame đều có mặt, kể cả lúc PID bị che khuất
        # → lưu JPEG để tiết kiệm RAM (~20x so với raw numpy)
        _cfb = cam_frame_buffers.get(cam_name)
        if _cfb is not None:
            _cfb.push(orig, time.time())

        # CHÈN ĐOẠN NÀY VÀO NGAY SAU:
        is_water_on, current_gray_tap = check_water_stream(orig, rois, last_gray_tap)
        last_gray_tap = current_gray_tap
        
        if is_water_on:
            # Ghi nhận cho tất cả session đang chạy trên cam này là có nước
            for p_id, p_sess in pid_sessions.items():
                if p_sess.get("in_session"):
                    p_sess["water_running"] = True
                    # CẬP NHẬT DÒNG NÀY: Cộng dồn thời gian thực (dt)
                    p_sess["water_time"] = p_sess.get("water_time", 0.0) + dt
        frame_id += 1
        # KHÔNG dùng prebuf chung nữa - push vào per-pid buffer SAU khi có tracks
        # (xem đoạn push bên dưới, sau khi xử lý tracks)
        # KI?M TRA MEMORY �?NH K?
        if frame_id % 300 == 0:  # Mỗi 300 frame
            import psutil
            process = psutil.Process(os.getpid())
            mem_usage = process.memory_info().rss / 1024 / 1024  # MB
            cfb_mb = cam_frame_buffers[cam_name].ram_mb() if cam_name in cam_frame_buffers else 0
            cfb_sz = cam_frame_buffers[cam_name].size() if cam_name in cam_frame_buffers else 0
            print(f"?? MEMORY: {mem_usage:.1f}MB | Active sessions: {len([s for s in pid_sessions.values() if s.get('in_session')])} | CamBuf[{cam_name}]: {cfb_sz} frames / {cfb_mb:.1f}MB")
            
            # C?nh b�o n?u memory cao
            if mem_usage > 2000:  # > 2GB
                print(" CANH BAO: Memory > 2GB, dang dOn dEp...")

            # Danh dau identity khong con active (qua POST_SEC)
            for _iid_k, _identity in identity_registry.items():
                if _identity.get("active", False):
                    if (now - _identity.get("last_seen_ts", now)) > POST_SEC:
                        _identity["active"] = False
                        print(f"💤 identity iid={_iid_k} SID={_identity['sid']} inactive ({POST_SEC}s)")
                
        DO_DET = True

        tracks = []
        hand_boxes = []

        if DO_DET:
            try:
                with torch.no_grad():
                    hres = hand_model.predict(orig, imgsz=640, conf=CONF_HAND, verbose=False, device=device)[0]
                if hres.boxes is not None:
                    for b in hres.boxes:
                        hand_boxes.append(tuple(map(int, b.xyxy[0])))
            except:
                pass

            try:
                pres = person_model.track(
                    orig,
                    imgsz=640,
                    conf=CONF_PERSON_TRACK,
                    classes=[0],
                    persist=TRACK_PERSIST,
                    tracker=tracker_cfg,
                    verbose=False,
                    device=device  # <-- Thêm dòng này
                )[0]

                if pres.boxes is not None and pres.boxes.id is not None:
                    ids = pres.boxes.id.cpu().numpy().astype(int)
                    xyxys = pres.boxes.xyxy.cpu().numpy().astype(int)
                    for tid, bb in zip(ids, xyxys):
                        x1, y1, x2, y2 = map(int, bb)
                        tracks.append({"id": int(tid), "box": (x1, y1, x2, y2)})
            except:
                pass

            last_tracks = tracks[:]
            last_hand_boxes = hand_boxes[:]

            with tracks_lock:
                latest_tracks_by_cam[cam_name] = tracks[:]
                
                # === CẬP NHẬT BUFFER CHO TẤT CẢ PID ĐANG THEO DÕI (ĐÃ SỬA) ===
                # Lấy danh sách ID hiện có AI đang nhìn thấy để xử lý nhanh
                current_live_ids = {tr["id"] for tr in tracks}
                
                for p_id, ps in pid_sessions.items():
                    # Chỉ cập nhật cho những PID thuộc camera này
                    # (Giả sử bạn có lưu cam_name trong ps khi khởi tạo)
                    if ps.get("cam_name") == cam_name or True: # True nếu pid_sessions chỉ chứa PID của cam này
                        
                        # Tạo bản copy để ghi vào buffer
                        frame_to_store = orig
                        
                        # Nếu PID này đang bị khuất (không có trong tracks), 
                        # ta vẫn ghi frame nhưng có thể chèn text cảnh báo nhỏ để debug (tùy chọn)
                        if p_id not in current_live_ids:
                            # Ghi chú: Ta vẫn ghi frame để video không bị mất đoạn (mượt FFmpeg)
                            pass 

                        ps["frame_buffer"].append(frame_to_store)
                        ps["buffer_timestamps"].append(now)
        else:
            tracks = last_tracks
            hand_boxes = last_hand_boxes

        now = time.time()
        live_pids = set(t["id"] for t in tracks)

        # === PER-PID PREBUFFER: Push co dieu kien ===
        # Nguoi dang cho (chua vao sink) se khong nhan frame cua nguoi dang rua
        active_session_pids = set(
            pid for pid, s in pid_sessions.items()
            if s.get("in_session", False)
        )

        # === CODE MỚI THAY THẾ ===
        
        for tr in tracks:
            pid = tr["id"]
            # 1. Luôn đẩy frame vào bộ đệm của mỗi PID ngay khi xuất hiện (Không điều kiện)
            # Việc này đảm bảo tích lũy đủ 15s pre-buffer cho dù có người khác đang rửa hay không.
            pid_prebuf.push(pid, orig, now)
            
            # 2. Kiểm tra xem PID này có đang chạm vào Sink không
            if person_in_sink(tr["box"], start_sinks, pid_sessions.get(pid), now):
                # Đánh dấu mốc thời gian bắt đầu tiếp cận bồn rửa
                pid_prebuf.mark_entered_sink(pid, now)

        # Dọn dẹp các PID đã mất dấu để giải phóng RAM
        if frame_id % 300 == 0:
            pid_prebuf.cleanup_lost(live_pids, now, hold_sec=60)

        # UPDATE HAND TIMESTAMP
        for pid_check, s_check in pid_sessions.items():
            if s_check.get("last_box"):
                in_sink_for_hand = person_in_sink(s_check["last_box"], start_sinks, s_check, now)
                in_sink_for_hand_washing = person_in_washing_zone(s_check["last_box"], washing_boxes, s_check, now)

                if in_sink_for_hand or in_sink_for_hand_washing:
                    px1, py1, px2, py2 = s_check["last_box"]
                    for (hx1, hy1, hx2, hy2) in hand_boxes:
                        cx = (hx1 + hx2) * 0.5
                        cy = (hy1 + hy2) * 0.5
                        if (px1 <= cx <= px2) and (py1 <= cy <= py2):
                            s_check["last_hand_ts"] = now
                            break

        
        # ============================
        # PID MERGE & GHOST KILLER (DIỆT BÓNG MA LỒT THỎM)
        # ============================
        active_sessions = [(p, s) for p, s in pid_sessions.items() if s.get("in_session")]
        filtered_tracks = [] 

        # 👇 THÊM: Phát hiện loại camera dựa vào tên hoặc đặc điểm
        camera_type = "camera_tuong"  # Mặc định
        if cam_name in ["cam1", "cam2", "cam3", "cam4", "cam5", "cam6", "cam7"]:
            # Kiểm tra xem camera này có phải góc nghiêng không
            # Có thể dựa vào config hoặc phát hiện tự động
            if cam_name in ["cam4", "cam5", "cam6"]:  # Ví dụ: cam4,5,6 là góc nghiêng
                camera_type = "camera_nghieng"
      
        # 👇 THÊM: Ngưỡng động theo TỈ LỆ (0.0 -> 1.0)
        thresholds = {
            "camera_tuong": {
                "dist_x_ratio": 0.25,
                "iou_threshold": 0.1,
                "io_min_ghost": 0.3,
                "merge_dist_factor": 0.3, # Đổi tên ở đây cho khớp với dòng 2399
            },
            "camera_nghieng": {
                "dist_x_ratio": 0.08,
                "iou_threshold": 0.03,
                "io_min_ghost": 0.6,
                "merge_dist_factor": 0.15, # Đổi tên ở đây cho khớp với dòng 2399
            }
        }

        # 👇 THÊM: Tự động phát hiện nếu cần
        if len(tracks) >= 2:  # Nếu có ít nhất 2 người
            # Tính tỷ lệ trung bình của các box
            ratios = []
            for tr in tracks[:5]:  # Chỉ xét 5 người đầu
                x1, y1, x2, y2 = tr["box"]
                w = x2 - x1
                h = y2 - y1
                if h > 0:
                    ratios.append(w / h)
            
            if ratios:
                avg_ratio = sum(ratios) / len(ratios)
                # Box dẹt hơn (w/h lớn) khi góc nghiêng
                if avg_ratio > 1.2:  # Box ngang hơn là dọc
                    camera_type = "camera_nghieng"
                    print(f"📐 [CAM:{cam_name}] Phát hiện góc nghiêng: tỷ lệ box={avg_ratio:.2f}")

        # 👇 Lấy ngưỡng phù hợp
        th = thresholds[camera_type]

        # ─────────────────────────────────────────────────────────────
        # PRE_SEC_CUSTOM: tính TRƯỚC vòng lặp tracks — dùng chung
        # cho cả merge lẫn tạo PID mới.
        # FIX: đếm tất cả pid_sessions (không chỉ in_session=True)
        #      tăng minimum lên PRE_SEC (60s)
        # ─────────────────────────────────────────────────────────────
        _combined_count = len(pid_sessions)
        if _combined_count == 0:
            pre_sec_custom = PRE_SEC
        elif _combined_count == 1:
            pre_sec_custom = max(PRE_SEC, 60)
        elif _combined_count == 2:
            pre_sec_custom = max(PRE_SEC, 80)
        elif _combined_count == 3:
            pre_sec_custom = max(PRE_SEC, 100)
        else:
            pre_sec_custom = max(PRE_SEC, 120)

        for tr in tracks:
            pid_new = tr["id"]
            box_new = tr["box"]
            ax1, ay1, ax2, ay2 = box_new
            
            # 👇 TÍNH TOÁN KÍCH THƯỚC ĐỂ AUTO-SCALE
            box_h = max(1, ay2 - ay1) # Chiều cao người này trong ảnh
            
            # Quy đổi ngưỡng từ Factor sang Pixel dựa trên chiều cao thực tế của người
            AUTO_MERGE_DIST = th["merge_dist_factor"] * box_h
            
            if pid_new in pid_sessions and pid_sessions[pid_new].get("in_session"):
                filtered_tracks.append(tr)
                continue
            
            best_old = None
            best_score = 0.0
            skip_as_ghost = False 
            
            for pid_old, s_old in active_sessions:
                tracker_pid_current = s_old.get("tracker_pid_current", pid_old)
                is_old_alive = (tracker_pid_current in live_pids)
                box_old = s_old.get("last_box")
                if not box_old: continue
                
                # Logic tính IoMin (giữ nguyên để diệt bóng ma)
                bx1, by1, bx2, by2 = box_old
                area_new = max(1, (ax2 - ax1) * (ay2 - ay1))
                area_old = max(1, (bx2 - bx1) * (by2 - by1))
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                io_min = inter / float(min(area_new, area_old))
                
                # 🚨 DIỆT BÓNG MA (GHOST KILLER)
                # Chỉ kill khi lồng nhau CỰC SÂU (>85%) VÀ người cũ còn sống
                # Người đứng cạnh nhau: io_min thường 0.0-0.3 → KHÔNG kill
                # Bóng ma tay/đầu: io_min thường 0.8-1.0 → kill
                # Dynamic GHOST_KILL_THR: bbox to (goc nghieng, tay duoi rong)
                # can nguong cao hon de tranh giet nham nguoi that
                _bbox_area_ratio = (ax2-ax1)*(ay2-ay1) / max(1, WIDTH*HEIGHT)
                GHOST_KILL_THR = 0.97 if _bbox_area_ratio > 0.60 else 0.85
                if is_old_alive and tracker_pid_current != pid_new:
                    if io_min > GHOST_KILL_THR:
                        skip_as_ghost = True
                        print(f"👻 Ghost kill PID={pid_new} (io_min={io_min:.2f} > {GHOST_KILL_THR})")
                        break
                    continue
                        
                # 🚨 GỘP ID TỰ ĐỘNG (BẢN FIX TRÙNG PID - CÓ XỬ LÝ BUFFER)
                iouv = iou_xyxy(box_new, box_old)
                cx1, cy1 = (ax1+ax2)/2, (ay1+ay2)/2
                cx2, cy2 = (bx1+bx2)/2, (by1+by2)/2
                dist = ((cx1-cx2)**2 + (cy1-cy2)**2)**0.5

                # Tính khoảng thời gian bồn rửa bị trống (người cũ biến mất bao lâu rồi)
                time_gap = now - s_old.get("last_seen_ts", now)

                # === KIỂM TRA TRẠNG THÁI BUFFER VÀ VỊ TRÍ ===
                in_buffer = now < s_old.get("washing_buffer_end", 0)  # Còn trong buffer không?
                was_in_sink = person_in_washing_zone(box_old, washing_boxes, s_old, now) if box_old else False  # Lần cuối ở sink?

                # === LOGIC QUYẾT ĐỊNH GỘP PID ===
                 # === LOGIC QUYẾT ĐỊNH GỘP PID MỚI (CẢI TIẾN VỚI SIMILARITY) ===
                should_merge = False
                merge_reason = ""

                # Chỉ xét nếu mất tích dưới 30s
                if time_gap < 45.0:
                    # === TÍNH SIMILARITY TỪ FEATURES ===
                                    
                    similarity = 0.5  # giá trị mặc định trung tính
                    
                    # Lấy feature của PID mới (cần tính pose cho PID mới)
                    # Chú ý: pose_kpts_new cần được tính từ trước hoặc tính ở đây
                    pose_kpts_new = extract_pose_keypoints(orig, box_new) if 'extract_pose_keypoints' in dir() else None
                    feat_new = extract_person_features(orig, box_new, pose_kpts_new, None)
                    
                    # ===== SỬ DỤNG HÀM get_reliable_features Ở ĐÂY =====
                    # Lấy feature đáng tin cậy nhất từ session cũ
                    feat_old = get_reliable_features(s_old)
                    
                    # Tính similarity nếu có đủ feature
                    if feat_new is not None and feat_old is not None:
                        similarity = compute_similarity(feat_new, feat_old)
                        
                        # Log similarity để debug (giảm tần suất)
                        if frame_id % 150 == 0:
                            gender_info = ""
                            if 'shoulder_hip_ratio' in feat_old:
                                ratio = feat_old['shoulder_hip_ratio']
                                if ratio > 1.3:
                                    gender_info = " (MALE)"
                                elif ratio < 1.1:
                                    gender_info = " (FEMALE)"
                            print(f"🔍 SIMILARITY PID{pid_new} vs PID{pid_old}: {similarity:.3f}{gender_info}")
                    
                    # === TÍNH ĐIỂM TỔNG HỢP (COMBINED SCORE) ===
                    # Tính điểm khoảng cách (0-1)
                    max_dist = AUTO_MERGE_DIST
                    dist_score = max(0, 1 - dist / max_dist) if max_dist > 0 else 0
                    
                    # Trọng số: iou (30%), khoảng cách (20%), similarity (50%)
                    combined_score = 0.1 * iouv + 0.7 * dist_score + 0.2 * similarity
                    
                    # === NGƯỠNG ĐỘNG DỰA TRÊN THỜI GIAN ===
                    if time_gap < 5.0:
                        # Mất tích rất ngắn, dễ dàng gộp hơn
                        merge_threshold = 0.4
                    elif time_gap < 15.0:
                        merge_threshold = 0.55
                    else:
                        # Mất tích lâu, cần độ chính xác cao
                        merge_threshold = 0.7
                    
                    # === CÁC TRƯỜNG HỢP GỘP ===
                    
                    # Trường hợp 1: Điểm tổng hợp cao
                    if combined_score > merge_threshold:
                        should_merge = True
                        merge_reason = f"combined_score={combined_score:.2f} > {merge_threshold}"
                    
                    # Trường hợp 2: Còn buffer và điểm similarity cao
                    elif in_buffer and was_in_sink and similarity > 0.65:
                        should_merge = True
                        merge_reason = f"buffer_active + sim={similarity:.2f}"
                    
                    # Trường hợp 3: Mất tích rất ngắn, gần, overlap cao (giữ logic cũ)
                    elif time_gap < 8.0 and iouv > 0.45 and dist < AUTO_MERGE_DIST:
                        should_merge = True
                        merge_reason = f"short_gap (iou={iouv:.2f})"
                    
                    # Trường hợp 4: IoU rất cao (gần như trùng khớp)
                    elif iouv > 0.6:
                        should_merge = True
                        merge_reason = f"high_iou={iouv:.2f}"
                    
                    # Log quyết định
                    if should_merge and frame_id % 30 == 0:
                        print(f"🔄 MERGE: PID{pid_new} -> PID{pid_old} | {merge_reason} | iou={iouv:.2f}, dist={dist:.1f}, sim={similarity:.2f}")
                    
                    # Trường hợp không gộp: log để debug
                    elif not should_merge and frame_id % 300 == 0 and time_gap < 10.0:
                        print(f"⏭️ KHÔNG GỘP: PID{pid_new} vs PID{pid_old} | score={combined_score:.2f} < {merge_threshold}, sim={similarity:.2f}")

                if should_merge:
                    # Điểm để chọn best_old (có thể dùng combined_score hoặc giữ logic cũ)
                    score = combined_score  # dùng combined_score thay vì iouv + dist
                    if score > best_score:
                        best_score = score
                        best_old = pid_old
                        if frame_id % 300 == 0:
                            print(f"🔄 SẼ GỘP: PID {pid_new} vào {pid_old} (lý do: {merge_reason})")
            
            # 👻 Nếu là bóng ma tay/đầu -> Vứt luôn, cấm vào danh sách theo dõi
            if skip_as_ghost:
                print(f"👻 [CAM:{cam_name}] Xóa bóng ma PID {pid_new} (ngưỡng: {th['io_min_ghost']})")
                continue 
            
            # Thực hiện Merge
            if best_old is not None:
                s_old = pid_sessions[best_old]
                s_old["last_box"] = box_new
                s_old["last_seen_ts"] = now
                s_old["tracker_pid_current"] = pid_new
                if "pid_history" not in s_old: s_old["pid_history"] = []
                if pid_new not in s_old["pid_history"]: s_old["pid_history"].append(pid_new)
                
                pid_sessions[pid_new] = s_old
                del pid_sessions[best_old]
                active_sessions = [(p, s) for p, s in active_sessions if p != best_old]
                active_sessions.append((pid_new, s_old))
                # Cập nhật lại độ dài tối đa của Buffer nếu số lượng session thay đổi
                if s_old["pre_sec"] < pre_sec_custom:
                    s_old["pre_sec"] = pre_sec_custom
                    # Python tự động hiểu deque maxlen, nhưng ta gán lại để chắc chắn
                    # s_old["frame_buffer"] vẫn giữ dữ liệu cũ bên trong
                # Chuyển prebuffer từ PID cũ sang PID mới
                pid_prebuf.transfer(best_old, pid_new)
                if "pre_sec" in s_old:
                    pid_prebuf.set_pre_sec(pid_new, s_old["pre_sec"], now)
                # Truyen iid tu PID cu sang PID moi khi merge
                # iid KHONG thay doi khi PID nhay -> SID van giu nguyen
                if s_old.get("iid") is None and best_old in identity_registry:
                    pass  # iid da nam trong s_old, giu nguyen
                if s_old.get("iid") is not None:
                    iid_merged = s_old["iid"]
                    if iid_merged in identity_registry:
                        identity_registry[iid_merged]["last_bbox"]    = box_new
                        identity_registry[iid_merged]["last_seen_ts"] = now
                        identity_registry[iid_merged]["active"]       = True
            
            filtered_tracks.append(tr)

        # Trả lại danh sách sạch sẽ cho hệ thống
        tracks = filtered_tracks

        seen_pids = set()
        DO_STEP = True

        # Trong cutter_loop, tìm đoạn gọi infer_step_for_pid
        if DO_STEP:
            for pid2, s2 in pid_sessions.items():
                if not s2.get("in_session"):
                    continue
                pb2 = s2.get("last_box")
                if pb2 is None:
                    continue

                in_washing_for_step = person_in_washing_zone(pb2, washing_boxes, s2, now)
                in_sink_for_step = person_in_sink(pb2, start_sinks, s2, now)

                if in_sink_for_step or in_washing_for_step:
                    # Debug
                    if s2.get("tracker_pid_current"):
                        print(f"👣 PID={s2.get('tracker_pid_current')}: Calling step detection - in_sink={in_sink_for_step}, in_washing={in_washing_for_step}")
                    
                    # Gọi step detection
                    infer_step_for_pid(orig, pb2, hand_boxes, s2, do_step=True, cam_name=cam_name)
                    
                    # Debug sau khi gọi
                    if s2.get("tracker_pid_current"):
                        print(f"📊 AFTER STEP - PID={s2.get('tracker_pid_current')}: step_counts={s2.get('step_counts', 0)}")
                else:
                    if s2.get("in_session") and s2.get("tracker_pid_current"):
                        if frame_id % 30 == 0:
                            print(f"❌ PID={s2.get('tracker_pid_current')}: STEP not allowed - not in sink/washing zone")

        # Update per PID
        for tr in tracks:
            pid = tr["id"]
            box = tr["box"]
            seen_pids.add(pid)

            in_sink_now = person_in_sink(box, start_sinks, pid_sessions.get(pid), now)
            # === THÊM ĐOẠN TÌM SESSION CŨ ===
            if pid not in pid_sessions:
                # Tìm session gần đây (kể cả đang hoạt động)
                pose_kpts_new = extract_pose_keypoints(orig, box) if 'extract_pose_keypoints' in dir() else None
                features_new = extract_person_features(orig, box, pose_kpts_new, None)
                existing_pid = find_existing_session_by_location(box, now, time_threshold=120, exclude_pid=pid, features=features_new, is_water_on=is_water_on)
                
                if existing_pid is not None:
                    # Gộp vào session cũ
                    print(f"🔄 Gộp PID {pid} vào session cũ PID {existing_pid}")
                    s_old = pid_sessions[existing_pid]
                    
                    # Cập nhật thông tin
                    s_old["last_seen_ts"] = now
                    s_old["last_box"] = box
                    s_old["tracker_pid_current"] = pid
                    s_old["pid_history"] = s_old.get("pid_history", []) + [pid]
                    
                    # Nếu session cũ đã đóng thì mở lại
                    if not s_old.get("in_session", False):
                        s_old["closed"] = False
                    
                    # Chuyển session cũ sang PID mới
                    pid_sessions[pid] = s_old
                    del pid_sessions[existing_pid]
                    
                    s = s_old
                else:
                    # Tạo PID mới như bình thường
                    # pre_sec_custom đã được tính ở trên trước vòng lặp tracks
                    pid_sessions[pid] = {
                        "in_session": False,
                        "pending_start_ts": None,
                        "pending_active": False,
                        "writer_ol": None,
                        "writer_clean": None,
                        "tmp_overlay_avi": None,
                        "tmp_clean_avi": None,
                        "out_overlay_mp4": None,
                        "out_clean_mp4": None,
                        "session_base": None,
                        "session_start_ts": None,
                        "forearm_list": [],
                        "pid_locked_until": now + 120,
                        "last_step_label": "",
                        "last_hand_box": None,
                        "step_streak": 0,
                        "last_step_ts": 0,
                        "last_hand_ts": 0,
                        "last_forearm_ts": 0,
                        "out_sink_start": None,
                        "step_counts": 0,
                        "temp_label": "",
                        "official_last_step": "",
                        "last_step_change_ts": 0.0,
                        "out_of_sink_since": None,
                        "last_in_sink_ts": 0,       # =0 để ROI_HOLD_SEC không kích hoạt sai
                        "last_seen_ts": now,
                        "last_box": box,
                        "washing_buffer_start": None,
                        "temp_out_of_sink_start": None,
                        "washing_buffer_end": 0,
                        "last_washing_activity": 0,
                        #===== THÊM 3 DÒNG MỚI NÀY =====
                        "pre_sec": pre_sec_custom,
                        "frame_buffer": deque(maxlen=max(32, min(pre_sec_custom * FPS_SAVE, 180))),
                        "buffer_timestamps": deque(maxlen=max(32, min(pre_sec_custom * FPS_SAVE, 180))),                    
                        # === THÊM 2 DÒNG NÀY ĐỂ ĐÁNH DẤU SESSION ===
                        "closed": False,
                        "end_time": 0,
                        "iid": None,         # identity id - khoa vao nguoi vat ly
                    }
                    pid_prebuf.register(pid, now, pre_sec_custom)
                    pid_prebuf.set_pre_sec(pid, pre_sec_custom, now)
            s = pid_sessions[pid]
            s["last_seen_ts"] = now
            # FIX: EMA smoothing để giảm bbox nhảy (alpha=0.35 = 35% box mới)
            old_box = s.get("last_box")
            if old_box is not None:
                alpha = 0.35
                smooth = tuple(int(alpha*b + (1-alpha)*o) for b, o in zip(box, old_box))
                s["last_box"] = smooth
            else:
                s["last_box"] = box
            s["tracker_pid_current"] = pid

            # Gán identity NGAY từ lúc người vừa xuất hiện, không đợi vào sink.
            # Nhờ vậy khi session bắt đầu, clip có thể kéo ngược về first_seen của
            # cùng người vật lý dù PID bị nhảy 701 -> 761 -> 1352.
            if s.get("iid") is None:
                try:
                    s["iid"] = find_or_create_identity(pid, box, orig, now)
                except Exception as e:
                    print(f"⚠️ IID_CREATE_FAIL PID={pid}: {e}")

            iid = s.get("iid")
            if iid is not None and iid in identity_registry:
                reg = identity_registry[iid]
                reg["last_bbox"] = box
                reg["last_seen_ts"] = now
                reg["active"] = True
                old_first = reg.get("first_seen_ts")
                reg["first_seen_ts"] = now if old_first is None else min(old_first, now)
                if _is_body_bbox(box):
                    hist = _get_color_hist(orig, box)
                    if hist is not None:
                        reg["color_hist"] = hist

            if s.get("in_session"):
                if "pid_history" not in s:
                    s["pid_history"] = []
                if pid not in s["pid_history"]:
                    s["pid_history"].append(pid)
                    fixed_pid = get_fixed_pid_from_session(s, pid)
                    print(f"📝 PID HISTORY: Session {s.get('sid', 0)} - thêm tracker PID {pid} (session_pid={fixed_pid})")
                    dbg_write(s, f"PID_HISTORY_ADD tracker_pid={pid} session_pid={fixed_pid}")

            ratios_debug = [overlap_ratio(box, rb) for rb in start_sinks]
            max_ratio_debug = max(ratios_debug, default=0.0)

            in_sink_raw = person_in_sink(box, start_sinks, pid_sessions.get(pid), now)

            if max_ratio_debug > 0.0 or (frame_id % (FPS_SAVE * 5) == 0):
                print(f"[{cam_name}] PID={pid} max_ratio={max_ratio_debug:.3f} in_sink_raw={in_sink_raw}")

            in_sink_now = in_sink_raw
            if not in_sink_now:
                # Chỉ extend qua ROI_HOLD_SEC nếu PID đã từng vào sink thực sự
                # last_in_sink_ts=0 nghĩa là chưa vào sink lần nào → không extend
                last_in_sink = s.get("last_in_sink_ts", 0)
                if last_in_sink > 0 and (now - last_in_sink) <= ROI_HOLD_SEC:
                    in_sink_now = True

            if in_sink_now:
                s["last_in_sink_ts"] = now
                s["out_of_sink_since"] = None
                s["washing_buffer_start"] = None
                s["temp_out_of_sink_start"] = None
                s["pid_locked_until"] = max(s.get("pid_locked_until", 0), now + WASHING_BUFFER_SEC)
                # Đánh dấu lần đầu PID này vào sink — prebuf sẽ flush từ mốc này
                pid_prebuf.mark_entered_sink(pid, now)
                # === IDENTITY REGISTRY: gan iid khi PID vao sink ===
                if s.get("iid") is None:
                    iid = find_or_create_identity(pid, box, orig, now)
                    s["iid"] = iid
                iid = s.get("iid")
                if iid and iid in identity_registry:
                    reg = identity_registry[iid]
                    # Bo sung color_hist neu truoc do chi thay tay
                    if _is_body_bbox(box):
                        if reg.get("color_hist") is None:
                            hist = _get_color_hist(orig, box)
                            if hist is not None:
                                reg["color_hist"] = hist
                    reg["last_bbox"]    = box
                    reg["last_seen_ts"] = now
                    reg["active"]       = True
                # ===============================================
            else:
                if s["out_of_sink_since"] is None:
                    s["out_of_sink_since"] = now

            # START
            # Chỉ chặn nếu là BÓNG MA (box trùng lấp cực sâu với session đang chạy)
            # KHÔNG chặn người thứ 2, 3, 4 đứng cạnh nhau tại bồn
            skip_start = False
            for pid_old, s_old in pid_sessions.items():
                if pid_old == pid or not s_old.get("in_session"):
                    continue

                # Người cũ đã mất tích > 2s → không dùng để chặn
                if (now - s_old.get("last_seen_ts", now)) > 2.0:
                    continue

                box_old = s_old.get("last_box")
                if not box_old:
                    continue

                ax1, ay1, ax2, ay2 = box
                bx1, by1, bx2, by2 = box_old

                # Tính IoMin: tỷ lệ vùng giao / diện tích box NHỎ HƠN
                inter_area = max(0, min(ax2, bx2) - max(ax1, bx1)) * \
                             max(0, min(ay2, by2) - max(ay1, by1))
                area_new = max(1, (ax2-ax1) * (ay2-ay1))
                area_old = max(1, (bx2-bx1) * (by2-by1))
                io_min = inter_area / float(min(area_new, area_old))

                # CHỈ chặn khi lồng nhau CỰC SÂU (> 70%) = bóng ma
                # Người đứng cạnh nhau: io_min thường < 0.3
                # Bóng ma tay/đầu: io_min > 0.7
                GHOST_THR = 0.70  # Dùng chung cho tất cả cam

                if io_min > GHOST_THR:
                    skip_start = True
                    print(f"👻 skip_start PID={pid} vs PID={pid_old}: "
                          f"io_min={io_min:.2f} > {GHOST_THR} → là bóng ma")
                    break
            #
            if not s["in_session"]:
                # Không start session nếu PID đang bị lost (không trong live_pids)
                # → tránh tạo session rồi ngay lập tức rơi vào PID_LOST loop
                if pid not in live_pids:
                    # Reset pending để bắt đầu đếm lại khi PID được tìm thấy lại
                    s["pending_active"] = False
                    s["pending_start_ts"] = None
                elif in_sink_now and (not skip_start):
                    if not s.get("pending_active"):
                        s["pending_active"] = True
                        s["pending_start_ts"] = now

                    pending_ts = float(s.get("pending_start_ts", now))

                    hand_recent    = (now - float(s.get("last_hand_ts", 0) or 0)) < 2.0
                    step_recent    = (now - float(s.get("last_step_ts", 0) or 0)) < 6.0
                    forearm_recent = (now - float(s.get("last_forearm_ts", 0) or 0)) < 3.0

                    # water_running / other_washing chỉ được relax is_hygiene
                    # khi PID đang THỰC SỰ chạm vào sink (in_sink_raw=True)
                    # Tránh start session khi người mới chỉ đứng gần bồn
                    actually_in_sink = in_sink_raw  # overlap thực với ROI sink

                    water_running = is_water_on

                    # Có PID khác active và PID này đang trong sink
                    other_washing = actually_in_sink and any(
                        ps.get("in_session") and ps.get("active_in_sink_sec", 0) > 3
                        for p2, ps in pid_sessions.items()
                        if p2 != pid
                    )

                    # Pending đủ lâu VÀ đang trong sink → tự start
                    long_pending = (
                        actually_in_sink and
                        (now - float(s.get("pending_start_ts", now))) >= MIN_IN_SINK_SEC_TO_START
                    )

                    has_strong_signal = (water_running or hand_recent or step_recent)
                    is_hygiene = (hand_recent or step_recent or forearm_recent or water_running)
                    should_start = bool(is_hygiene or long_pending)

                    if not should_start:
                        pass
                    else:
                        required_wait = START_WAIT_STRONG_SEC if has_strong_signal else START_WAIT_WEAK_SEC
                        if (now - pending_ts) >= required_wait:
                            pid_first_seen_ts = pid_prebuf.get_first_seen_ts(pid, fallback=None)
                            _ts_wall = pid_first_seen_ts or now
                            ts = datetime.fromtimestamp(_ts_wall).strftime("%Y%m%d_%H%M%S")

                            # === IDENTITY LOCK: khoa SID vao nguoi vat ly ===
                            iid = s.get("iid")
                            if iid is None:
                                iid = find_or_create_identity(pid, box, orig, now)
                                s["iid"] = iid

                            # Nếu cùng identity đã có session đang chạy/gần đây -> KHÔNG mở clip mới
                            existing_pid = find_recent_session_pid_for_identity(iid, now, box, exclude_pid=pid)
                            if existing_pid is not None:
                                s_exist = pid_sessions.get(existing_pid)
                                if isinstance(s_exist, dict):
                                    if iid and iid in identity_registry and s_exist.get("sid") is not None:
                                        identity_registry[iid]["sid"] = s_exist.get("sid")
                                    pid_sessions[pid] = s_exist
                                    s_exist["tracker_pid_current"] = pid
                                    s_exist["last_seen_ts"] = now
                                    s_exist["last_box"] = box
                                    s_exist["active"] = True
                                    s_exist["pending_active"] = False
                                    s_exist["pending_start_ts"] = None
                                    s_exist["washing_buffer_end"] = max(float(s_exist.get("washing_buffer_end", 0) or 0), now + WASHING_BUFFER_SEC)
                                    if "pid_history" not in s_exist:
                                        s_exist["pid_history"] = []
                                    if pid not in s_exist["pid_history"]:
                                        s_exist["pid_history"].append(pid)
                                    print(f"♻️ DUPLICATE_START_BLOCKED PID={pid} -> reuse session PID={existing_pid} SID={s_exist.get('sid')}")
                                    dbg_write(s_exist, f"DUPLICATE_START_BLOCKED new_pid={pid} reuse_pid={existing_pid} iid={iid}")
                                    continue

                            session_counter += 1
                            sid = session_counter
                            if iid and iid in identity_registry:
                                if identity_registry[iid]["sid"] is None:
                                    identity_registry[iid]["sid"] = sid
                                    print(f"🔒 LOCK: iid={iid} -> SID={sid} PID={pid}")
                                else:
                                    sid = identity_registry[iid]["sid"]
                                    session_counter -= 1
                                    print(f"♻️  REUSE: iid={iid} -> SID={sid} PID={pid}")
                            # ================================================

                            original_pid = pid

                            tmp_ol, tmp_cl, out_ol, out_cl, base, event_overlay, event_raw = make_session_paths(cam_name, sid, ts, original_pid)
                            s["debug_path"] = _dbg_path_for_base(cam_name, ts.split("_")[0], base)
                            try:
                                with open(s["debug_path"], "w", encoding="utf-8") as f:
                                    f.write(f"=== SESSION DEBUG START: {base} ===\n")
                                    f.write(f"Time: {datetime.now()}\n")
                                    f.write(f"Camera: {cam_name}, Original PID: {original_pid}\n")
                                    f.write("-" * 30 + "\n")
                            except Exception as e:
                                print(f"⚠️ Không thể khởi tạo file debug: {e}")
                            # ---------------------------------------
                            s["sid"] = sid
                            s["original_pid"] = original_pid
                            s["pid_history"] = [original_pid]
                            s["session_pid"] = original_pid
                            s["tracker_pid_current"] = pid
                            s["water_time"] = 0.0      
                            s["actual_fps"] = FPS_SAVE 
                            s["step_counts"] = 0
                            s["last_step_label"] = ""
                            s["last_hand_box"] = None
                            s["step_streak"] = 0
                            s["temp_label"] = ""
                            s["official_last_step"] = ""
                            s["last_step_change_ts"] = 0.0
                            #==========================#
                            s["jewelry_detected"] = []
                            s["foreign_object"] = None
                            s["watch_detected"] = False
                            s["brush_detected"] = False
                            s["goggles_detected"] = False
                            s["hand_trajectory"] = []
                            #vw_ol, vw_cl = open_writers(tmp_ol, tmp_cl)
                            s["step_timestamps"] = []
                            s["writer_ol"] = open_ffmpeg_writer(out_ol, FPS_SAVE)
                            s["writer_clean"] = open_ffmpeg_writer(out_cl, FPS_SAVE)
                            s["start_wall_time"] = time.time()
                            s["tmp_overlay_avi"] = tmp_ol
                            s["tmp_clean_avi"] = tmp_cl
                            s["out_overlay_mp4"] = out_ol
                            s["out_clean_mp4"] = out_cl
                            s["event_overlay"] = event_overlay
                            s["event_raw"] = event_raw
                            s["session_base"] = base
                            s["session_start_ts"] = ts
                            s["in_session"] = True
                            s["frames_written"] = 0
                            s["wall_start_ts"] = time.time()
                            s["out_of_sink_since"] = None
                            s["forearm_list"] = []

                            s["active_in_sink_sec"] = 0.0
                            s["last_active_tick_ts"] = now  # Reset mốc tick để frame đầu tiên dt=0
                            s["hand_contact_frames"] = 0
                            s["hand_contact_ok_frames"] = 0
                            s["hand_pose_frames"] = 0
                            s["hand_above_elbow_frames"] = 0
                            s["motion_frames"] = 0
                            s["motion_vertical_sum"] = 0.0
                            s["prev_hand_gray"] = None
                            s["washing_buffer_end"] = now + WASHING_BUFFER_SEC
                            s["last_washing_activity"] = now

                            s["pending_active"] = False
                            s["pending_start_ts"] = None
                            
                            
                            # ─────────────────────────────────────────────
                            # FLUSH PREBUFFER — dùng CamFrameBuffer (global)
                            # làm nguồn chính, per-pid làm fallback.
                            #
                            # Lý do: PID có thể bị che khuất khi mới vào →
                            # per-pid prebuf trống hoặc thiếu → dùng cam buf
                            # để kéo ngược toàn bộ wall-clock window.
                            # ─────────────────────────────────────────────
                            cfb = cam_frame_buffers.get(cam_name)

                            # Xác định mốc thời gian cutoff để flush
                            # Ưu tiên: first_seen của PID (nếu có)
                            # Fallback: sink_entry_ts - pre_sec
                            # Fallback cuối: now - pre_sec_custom
                            pid_first_seen = pid_prebuf.get_first_seen_ts(pid, fallback=None)
                            pid_sink_entry = pid_prebuf.get_sink_entry_ts(pid, fallback=None)
                            identity_first_seen = None
                            iid = s.get("iid")
                            if iid is not None and iid in identity_registry:
                                identity_first_seen = identity_registry[iid].get("first_seen_ts")

                            if identity_first_seen is not None:
                                # Ưu tiên kéo về lúc NGƯỜI VẬT LÝ xuất hiện đầu tiên,
                                # kể cả tracker đã đổi PID nhiều lần.
                                cutoff_ts = identity_first_seen
                            elif pid_first_seen is not None:
                                # Fallback nếu chưa có identity-first-seen.
                                cutoff_ts = pid_first_seen
                            elif pid_sink_entry is not None:
                                cutoff_ts = pid_sink_entry - pre_sec_custom
                            else:
                                cutoff_ts = now - pre_sec_custom

                            # Giới hạn: không lấy quá CAM_FRAME_BUFFER_SEC
                            if cfb is not None:
                                oldest = cfb.oldest_ts()
                                cutoff_ts = max(cutoff_ts, oldest)

                            s["pid_first_seen_ts"] = cutoff_ts
                            s["pid_visible_before_session"] = now - cutoff_ts

                            written_pre = 0

                            if cfb is not None and s["pid_visible_before_session"] > 0:
                                # ── Nguồn chính: CamFrameBuffer ──
                                cam_pre_items = cfb.flush_from(cutoff_ts)
                                for pf, _pts in cam_pre_items:
                                    try:
                                        s["writer_clean"].stdin.write(pf.tobytes())
                                        pf_ol = pf.copy()
                                        cv2.putText(
                                            pf_ol,
                                            f"PRE PID:{original_pid}",
                                            (5, HEIGHT - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                            (200, 200, 0), 1
                                        )
                                        s["writer_ol"].stdin.write(pf_ol.tobytes())
                                        written_pre += 1
                                    except Exception as e:
                                        print(f"❌ Lỗi ghi cam prebuf PID={pid}: {e}")
                                        break
                                print(f"📦 PID={pid}: CamBuf flush {written_pre} frames "
                                      f"({s['pid_visible_before_session']:.1f}s trước session, "
                                      f"cutoff={datetime.fromtimestamp(cutoff_ts).strftime('%H:%M:%S')})")
                            else:
                                # ── Fallback: per-pid PerPidPreBuffer ──
                                pre_frames = pid_prebuf.flush(pid)
                                for pf in pre_frames:
                                    try:
                                        s["writer_clean"].stdin.write(pf.tobytes())
                                        pf_ol = pf.copy()
                                        cv2.putText(
                                            pf_ol,
                                            f"PRE PID:{original_pid}",
                                            (5, HEIGHT - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                            (200, 200, 0), 1
                                        )
                                        s["writer_ol"].stdin.write(pf_ol.tobytes())
                                        written_pre += 1
                                    except Exception as e:
                                        print(f"❌ Lỗi ghi pid prebuf PID={pid}: {e}")
                                        break
                                print(f"📼 PID={pid}: PidBuf flush {written_pre} frames "
                                      f"(fallback, visible={s['pid_visible_before_session']:.1f}s)")

                            s["frames_written"] = written_pre
            else:
                s["pending_active"] = False
                s["pending_start_ts"] = None

            # RECORD
            if s["in_session"]:
                overlay = orig.copy()
                #overlay = draw_rois(overlay, rois)

                current_person_box = None
                for tr2 in tracks:
                    if tr2["id"] == pid:
                        current_person_box = tr2["box"]
                        break

                for tr2 in tracks:
                    x1, y1, x2, y2 = tr2["box"]
                    pid2 = tr2["id"]

                    if pid2 == pid:
                        col = (0, 255, 0)
                    else:
                        col = (0, 0, 255)

                    cv2.rectangle(overlay, (x1, y1), (x2, y2), col, 2)

                    sid_val = int(s.get("sid", 0) or 0)
                    fixed_pid = get_fixed_pid_from_session(s, pid)
                    tracker_pid_cur = int(s.get("tracker_pid_current", pid) or pid)

                    if pid2 == tracker_pid_cur:
                        txt = f"SID:{sid_val:04d} SPID:{fixed_pid} TID:{pid2}"
                    elif pid2 == pid:
                        txt = f"TID:{pid2} (session)"
                    else:
                        txt = f"TID:{pid2}"

                    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

                    text_x = x1
                    text_y = max(20, y1 - 10)

                    cv2.rectangle(overlay,
                                  (text_x - 2, text_y - th - 4),
                                  (text_x + tw + 2, text_y + 4),
                                  (0, 0, 0), -1)

                    cv2.putText(
                        overlay,
                        txt,
                        (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        col,
                        2
                    )

                if current_person_box is None:
                    cv2.putText(
                        overlay,
                        f"⚠️ MẤT PID {pid}",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                pb = None
                DO_POSE = (frame_id % 10 == 0)

                for tr2 in tracks:
                    if tr2["id"] == pid:
                        pb = tr2["box"]
                        break

                if pb is None and s.get("last_box") is not None:
                    lx1, ly1, lx2, ly2 = s["last_box"]
                    lcx = 0.5 * (lx1 + lx2)
                    lcy = 0.5 * (ly1 + ly2)

                    for (hx1, hy1, hx2, hy2) in hand_boxes:
                        hcx = 0.5 * (hx1 + hx2)
                        hcy = 0.5 * (hy1 + hy2)

                        search_dist = 280 if cam_name == "cam3" else 200
                        if ((hcx - lcx) ** 2 + (hcy - lcy) ** 2) ** 0.5 < search_dist:
                            # Thay v� d�ng box cu c? d?nh, h�y d?ch chuy?n box cu theo t�m tay m?i
                            old_w = lx2 - lx1
                            old_h = ly2 - ly1
                            # T?o box m?i l?y tay l�m trung t�m ph�a tr�n
                            pb = (int(hcx - old_w/2), int(hcy - old_h/4), 
                                  int(hcx + old_w/2), int(hcy + old_h*0.75))
                            s["last_seen_ts"] = now
                            if frame_id % (FPS_SAVE * 5) == 0:
                                print(f"👻 PID={pid}: Kích hoạt Ghost Box (Góc khuất nhưng vẫn thấy tay)")
                            break

                in_sink_now2 = False
                raw_in_sink = False
                in_sink_strict = False
                in_washing_zone = False
                keep_zone_now = False

                if pb is not None:
                    # ===== Cập nhật tracking cơ bản =====
                    s["last_seen_ts"] = now
                    s["last_box"] = pb

                    last_tick = float(s.get("last_active_tick_ts", now))
                    dt_sec = max(0.0, min(1.0 / FPS_SAVE * 2, now - last_tick))
                    s["last_active_tick_ts"] = now

                    # ===== Tính ROI / sink state =====
                    in_sink_strict = person_in_sink(pb, start_sinks, pid_state=s, current_time=now)
                    in_washing_zone = person_in_washing_zone(pb, washing_boxes, pid_state=s, current_time=now)

                    keep_zone_now = in_washing_zone
                    if not keep_zone_now:
                        last_in_sink = s.get("last_in_sink_ts", 0)
                        if last_in_sink > 0 and (now - last_in_sink) <= ROI_HOLD_SEC:
                            keep_zone_now = True

                    in_sink_now2 = keep_zone_now

                    # Kiểm tra nếu đang có bất kỳ hành động rửa nào (ngay cả khi nước tắt)
                    is_doing_something = (in_washing_zone or hand_recent or step_recent or is_water_on)
                    if is_doing_something:
                        s["active_in_sink_sec"] = float(s.get("active_in_sink_sec", 0.0)) + dt_sec
                        s["last_washing_activity"] = now
                        s["washing_buffer_end"] = now + WASHING_BUFFER_SEC # Gia hạn thêm thời gian chờ

                    # ===== Pose / motion / feature =====
                    if DO_POSE and (frame_id % 10 == 0):
                        far = forearm_ratio(orig, pb, s)
                        if far > 0:
                            s["forearm_list"].append(far)

                        ratio_above, valid = hand_above_elbow_ratio_arm(orig, pb)
                        if valid:
                            s["hand_pose_frames"] = int(s.get("hand_pose_frames", 0)) + 1
                            if ratio_above >= 0.5:
                                s["hand_above_elbow_frames"] = int(s.get("hand_above_elbow_frames", 0)) + 1

                        mv = motion_vertical_ratio_from_hand(orig, pb, hand_boxes, s)
                        if mv is not None:
                            s["last_mv"] = mv
                            s["motion_frames"] = int(s.get("motion_frames", 0)) + 1
                            s["motion_vertical_sum"] = float(s.get("motion_vertical_sum", 0.0)) + float(mv)

                        contact, dist_norm = hand_contact_from_pose(orig, pb)
                        if dist_norm is not None:
                            s["hand_contact_frames"] = int(s.get("hand_contact_frames", 0)) + 1
                            if contact:
                                s["hand_contact_ok_frames"] = int(s.get("hand_contact_ok_frames", 0)) + 1

                        # Goggles
                        if frame_id % 20 == 0 and not s.get("goggles_detected"):
                            if detect_goggles_on_person(orig, pb):
                                s["goggles_detected"] = True
                                print(f"🥽 [CAM:{cam_name}] [PID:{pid}] Phát hiện kính bảo hộ")

                        # Pose keypoints
                        pose_kpts = extract_pose_keypoints(orig, pb)

                        # Features mỗi 5 frame
                        if frame_id % 5 == 0:
                            arm_kpts = None
                            features = extract_person_features(orig, pb, pose_kpts, arm_kpts)
                            if features:
                                s["latest_features"] = features

                                if "features_history" not in s:
                                    s["features_history"] = []
                                s["features_history"].append(features)

                                if len(s["features_history"]) > 30:
                                    s["features_history"].pop(0)

                                if frame_id % 30 == 0:
                                    debug_msg = (
                                        f"FEATURES: height={features.get('height_norm', 0):.3f}, "
                                        f"aspect={features.get('aspect_ratio', 0):.2f}, "
                                    )
                                    if "shoulder_hip_ratio" in features:
                                        debug_msg += f"shoulder/hip={features['shoulder_hip_ratio']:.2f}, "
                                        if features["shoulder_hip_ratio"] > 1.3:
                                            debug_msg += "gender=MALE(estimated)"
                                        elif features["shoulder_hip_ratio"] < 1.1:
                                            debug_msg += "gender=FEMALE(estimated)"
                                    debug_log(debug_msg, "FEATURE", pid, cam_name)

                        if pose_kpts:
                            jewelry = detect_jewelry_from_pose(pose_kpts, pb)
                            if jewelry:
                                s["jewelry_detected"] = jewelry
                                print(f"💍 [CAM:{cam_name}] [PID:{pid}] Phát hiện đồ trang sức: {jewelry}")
                                debug_log(f"Jewelry detected: {jewelry}", "JEWELRY", pid, cam_name)

                            for hand_box in hand_boxes:
                                if not is_hand_near_person(hand_box, pb):
                                    continue

                                try:
                                    hx1, hy1, hx2, hy2 = hand_box
                                    hx1 = max(0, hx1)
                                    hy1 = max(0, hy1)
                                    hx2 = min(WIDTH - 1, hx2)
                                    hy2 = min(HEIGHT - 1, hy2)

                                    if hx2 <= hx1 or hy2 <= hy1:
                                        continue

                                    hand_crop = orig[hy1:hy2, hx1:hx2]

                                    is_brush = detect_brush_by_shape(hand_crop)

                                    if detect_brush_in_frame(orig, rois) and not s.get("brush_detected"):
                                        s["brush_detected"] = True
                                        print(f"🪥 [CAM:{cam_name}] [PID:{pid}] Phát hiện bàn chải trong khung hình")
                                        debug_log("Brush detected in frame", "BRUSH", pid, cam_name)

                                    foreign_obj = detect_foreign_object_by_color(hand_crop, is_brush)
                                    if foreign_obj and not s.get("foreign_object"):
                                        s["foreign_object"] = foreign_obj
                                        print(f"📱 [CAM:{cam_name}] [PID:{pid}] Phát hiện vật lạ trong tay")
                                        debug_log(f"Foreign object: {foreign_obj}", "OBJECT", pid, cam_name)

                                    if detect_watch_by_reflection(hand_crop) and not s.get("watch_detected"):
                                        s["watch_detected"] = True
                                        print(f"⌚ [CAM:{cam_name}] [PID:{pid}] Phát hiện đồng hồ")
                                        debug_log("Watch detected by reflection", "WATCH", pid, cam_name)

                                    if is_brush and not s.get("brush_detected"):
                                        s["brush_detected"] = True
                                        print(f"🪥 [CAM:{cam_name}] [PID:{pid}] Phát hiện bàn chải (hợp lệ)")
                                        debug_log("Brush detected (valid)", "BRUSH", pid, cam_name)

                                except Exception as e:
                                    debug_log(f"Lỗi xử lý hand crop: {e}", "ERROR", pid, cam_name)

                else:
                    # pb is None: reset tick de tranh active_sec jump khi PID quay lai
                    s["last_active_tick_ts"] = now

                # --- PHẦN GHI HÌNH ĐÃ SỬA ---
                try:
                    if (s.get("writer_ol") is None) or (s.get("writer_clean") is None):
                        dbg_write(s, "WRITER_MISSING -> force close")
                        close_session(pid, reason="writer_missing")
                        continue

                    # Kiểm tra xem tiến trình FFmpeg còn sống không
                    # poll() trả về None nghĩa là FFmpeg vẫn đang chạy tốt
                    if s["writer_ol"].poll() is not None or s["writer_clean"].poll() is not None:
                        dbg_write(s, "FFMPEG_PROCESS_DIED -> close session")
                        close_session(pid, reason="ffmpeg_dead")
                        continue

                    try:
                        # Ghi dữ liệu thô vào stdin của FFmpeg
                        s["writer_ol"].stdin.write(overlay.tobytes())
                        s["writer_clean"].stdin.write(orig.tobytes())
                        
                        s["frames_written"] = int(s.get("frames_written", 0)) + 1
                        
                        if (s["frames_written"] % 25) == 0:
                            dbg_write(s, f"WRITE_OK frames_written={s['frames_written']}")
                            
                    except (IOError, BrokenPipeError) as e:
                        # Nếu FFmpeg bị tắt đột ngột, pipe sẽ báo lỗi BrokenPipe
                        print(f"❌ Lỗi pipe (FFmpeg có thể đã tắt): {e}")
                        close_session(pid, reason="broken_pipe")
                        continue

                except Exception as e:
                    dbg_write(s, f"WRITER_ERROR {str(e)}")
                    print(f"⚠️ Lỗi ghi session: {e}")
                    close_session(pid, reason="writer_error")
                    continue
                # -----------------------------
                # ========================================================
                # B? SUNG LOGIC GIA H?N CHO CAM 3 KHI KHU?T NGU?I NHUNG C� NU?C
                # ========================================================
                if cam_name == "cam3" and pb is None and is_water_on:
                    # Neu kh�ng thay nguoi (pb is None) nhung Cam 3 van thay nuoc chay
                    # Gia han th�m 5s v�o buffer de tr�nh bi d�ng session oan
                    s["washing_buffer_end"] = max(s["washing_buffer_end"], now + 5)
                    
                    # Log d? ki?m tra trong file debug
                    if frame_id % 20 == 0:
                         print(f"?? Cam3 Extension: PID {pid} khu?t nhung nu?c dang ch?y -> +5s Buffer")
                         dbg_write(s, f"WATER_EXTENSION: pb=None but water_on -> buffer_end={s['washing_buffer_end']:.2f}")
                # ========================================================
                # END LOGIC
                if now < s.get("washing_buffer_end", 0):
                    s["out_of_sink_frames"] = 0
                    s["out_of_sink_since"] = None
                    s["out_sink_start"] = None
                    still_in_buffer = True

                    last_buf_log = float(s.get("_last_buf_log_ts", 0) or 0)
                    if (now - last_buf_log) >= 5.0:
                        s["_last_buf_log_ts"] = now
                        print(f"🟢 PID={pid}: buffer remain {s['washing_buffer_end']-now:.1f}s")
                        dbg_write(s, f"BUFFER_ACTIVE remain={s.get('washing_buffer_end',0)-now:.2f}s -> forbid END")
                else:
                    still_in_buffer = False

                hand_recent = (now - float(s.get("last_hand_ts", 0) or 0)) < 8.0
                step_recent = (now - float(s.get("last_step_ts", 0) or 0)) < 15.0
                forearm_recent = (now - float(s.get("last_forearm_ts", 0) or 0)) < 10.0

                if 'in_washing_zone' not in locals():
                    if pb is not None:
                        in_washing_zone = person_in_washing_zone(pb, washing_boxes, s, now)
                    else:
                        in_washing_zone = False

                # TÁCH BẠCH: is_near_sink = ở gần sink, is_washing = đang rửa thực sự
                is_near_sink = in_washing_zone  # Đứng gần sink
                is_washing = hand_recent or step_recent or forearm_recent  # Đang có động tác rửa

                # ===== SỬA LOGIC INACTIVE =====
                has_real_washing = (
                    s.get("step_counts", 0) > 0 or 
                    s.get("water_time", 0) > 5 or
                    s.get("hand_contact_frames", 0) > 50
                )

                # CHỈ KHI ĐÃ RỬA XONG (has_real_washing) VÀ HIỆN TẠI KHÔNG RỬA (not is_washing)
                if has_real_washing and not is_washing:
                    # Bắt đầu đếm thời gian không hoạt động
                    if "inactive_since" not in s:
                        s["inactive_since"] = now
                        print(f"⏸️ PID={pid}: Bắt đầu thời gian không hoạt động")
                        dbg_write(s, f"INACTIVE_START time={now:.2f}")
                    
                    inactive_duration = now - s["inactive_since"]
                    
                    # Nếu không hoạt động quá 20 giây thì kết thúc session
                    if inactive_duration > 10:
                        print(f"🛑 PID={pid}: Kết thúc do không hoạt động {inactive_duration:.1f}s")
                        dbg_write(s, f"END_BY_INACTIVITY duration={inactive_duration:.2f}")
                        close_session(pid, reason="inactivity_timeout")
                        continue
                else:
                    # Nếu có hoạt động trở lại, reset counter
                    if "inactive_since" in s:
                        del s["inactive_since"]
                        print(f"▶️ PID={pid}: Hoạt động trở lại, reset counter")
                        dbg_write(s, "INACTIVE_RESET")

                # ===== KẾT THÚC PHẦN THÊM CODE =====
                if int(now) % 30 == 0:
                    print(f"📊 PID={pid}: hand_recent={hand_recent}, step_recent={step_recent}, "
                          f"forearm_recent={forearm_recent}, in_washing_zone={in_washing_zone}")

                if is_washing:
                    old_buffer = s.get("washing_buffer_end", 0)
                    s["last_washing_activity"] = now
                    s["washing_buffer_end"] = max(old_buffer, now + WASHING_BUFFER_SEC)
                    if old_buffer < now + WASHING_BUFFER_SEC:
                        print(f"🔄 PID={pid}: EXTEND buffer đến {datetime.fromtimestamp(now + WASHING_BUFFER_SEC).strftime('%H:%M:%S')}")

                # Chỉ tính là thực sự rời bồn nếu không có nước VÀ không có hành động chà tay
                # --- PHẦN SỬA LỖI NAMEERROR VÀ TỐI ƯU KẾT THÚC ---
                
                # 1. Xác định trạng thái "Đang ở bồn" (Bao gồm cả khi nước đang chảy)
                is_in_sink_effective = in_washing_zone or hand_recent or step_recent or forearm_recent or is_water_on
                
                # 2. Định nghĩa is_out_sink để hết lỗi NameError
                is_out_sink = not is_in_sink_effective

                if is_out_sink:
                    if s.get("out_sink_start") is None:
                        s["out_sink_start"] = now
                        print(f"⏱️ PID={pid}: Bắt đầu tính thời gian rời bồn...")
                        dbg_write(s, f"OUT_SINK_START now={now:.2f}")

                    out_duration = now - s["out_sink_start"]

                    # Chỉ đóng session khi đã hết 15s buffer chà tay VÀ đã rời bồn đủ 30s (POST_SEC)
                    if now >= s.get("washing_buffer_end", 0):
                        if out_duration >= POST_SEC:
                            print(f"🛑 PID={pid}: Kết thúc do rời bồn quá lâu ({out_duration:.1f}s)")
                            dbg_write(s, f"END_BY_LEFT_SINK duration={out_duration:.2f}")
                            close_session(pid, reason="left_sink_time")
                            continue # Chuyển sang PID tiếp theo
                        else:
                            if frame_id % 20 == 0:
                                print(f"⏱️ PID={pid}: Đang rời bồn ({out_duration:.1f}s/{POST_SEC}s)")
                else:
                    # Nếu có nước hoặc hành động, reset ngay bộ đếm rời bồn
                    if s.get("out_sink_start") is not None:
                        print(f"🔄 PID={pid}: Quay lại hoạt động, reset bộ đếm rời bồn")
                    s["out_sink_start"] = None
                    s["washing_buffer_end"] = now + WASHING_BUFFER_SEC # Gia hạn thêm buffer
                # --- HẾT PHẦN SỬA ---
                if is_out_sink:
                    if s.get("out_sink_start") is None:
                        s["out_sink_start"] = now
                        print(f"⏱️ PID={pid}: BẮT ĐẦU out sink lúc {datetime.fromtimestamp(now).strftime('%H:%M:%S')}")
                        dbg_write(s, f"OUT_SINK_START in_sink_now2={in_sink_now2} is_washing={is_washing} now={now:.2f}")

                    out_duration = now - s["out_sink_start"]

                    if now >= s.get("washing_buffer_end", 0):
                        if out_duration >= POST_SEC:
                            print(f"🛑 PID={pid}: Out sink {out_duration:.1f}s >= {POST_SEC}s - end session")
                            dbg_write(s, f"END_BY_LEFT_SINK out_duration={out_duration:.2f} POST_SEC={POST_SEC}")
                            close_session(pid, reason="left_sink_time")
                        else:
                            if int(out_duration) % 30 == 0:
                                print(f"⏱️ PID={pid}: Out sink {out_duration:.1f}s/{POST_SEC}s (đã hết buffer)")
                    else:
                        if int(out_duration) % 30 == 0:
                            print(f"🟢 PID={pid}: Out sink {out_duration:.1f}s, còn buffer {s['washing_buffer_end']-now:.1f}s")
                else:
                    if s.get("out_sink_start") is not None:
                        print(f"🔄 PID={pid}: Quay lại sink/washing sau {now - s['out_sink_start']:.1f}s")
                    s["out_sink_start"] = None
                    # FIX: debounce log OUT_SINK_RESET (tối đa 1 lần/5s)
                    last_reset_log = float(s.get("_last_out_sink_reset_log", 0))
                    if now - last_reset_log >= 5.0:
                        s["_last_out_sink_reset_log"] = now
                        dbg_write(s, f"OUT_SINK_RESET back_to_sink_or_washing")

        # PID LOST HOLD

        for pid_lost, s_lost in list(pid_sessions.items()):
            if not s_lost.get("in_session", False): continue
            if pid_lost in live_pids: continue

            # Kiểm tra xem vị trí cuối cùng có còn ở gần bồn rửa không
            is_near_sink = person_in_washing_zone(s_lost["last_box"], washing_boxes, s_lost, now)
            
            # Mặc định đợi 30s, nhưng nếu đã đi xa bồn thì chỉ đợi 5s là đóng Session
            current_dynamic_hold = PID_LOST_HOLD_SEC 
            if not is_near_sink:
                current_dynamic_hold = POST_SEC
                if frame_id % 30 == 0:
                    print(f"🚶 PID={pid_lost} đã rời xa bồn, rút ngắn thời gian chờ còn 5s")

            # Nếu còn trong Buffer rửa tay và vẫn đứng gần bồn thì tiếp tục ghi frame chờ
            if now < float(s_lost.get("washing_buffer_end", 0) or 0) and is_near_sink:
                try:
                    if s_lost.get("writer_ol") is not None and s_lost.get("writer_clean") is not None:
                        overlay_lost = orig.copy()
                        cv2.putText(overlay_lost, f"PID_LOST PID={pid_lost} (BUFFER)", (10, HEIGHT - 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        if s_lost["writer_ol"].poll() is None: s_lost["writer_ol"].stdin.write(overlay_lost.tobytes())
                        if s_lost["writer_clean"].poll() is None: s_lost["writer_clean"].stdin.write(orig.tobytes())
                        s_lost["frames_written"] = int(s_lost.get("frames_written", 0)) + 1
                except: pass
                continue
            
            # Lưu lại ngưỡng dynamic để dùng ở bước sau
            s_lost["current_dynamic_hold"] = current_dynamic_hold

            # ====== ghi frame "PID LOST" để giữ độ dài ======
            try:
                if (s_lost.get("writer_ol") is None) or (s_lost.get("writer_clean") is None):
                    dbg_write(s_lost, "PID_LOST writer missing -> close")
                    close_session(pid_lost, reason="pid_lost_writer_missing")
                    continue

                #overlay_lost = draw_rois(orig.copy(), rois)
                overlay_lost = orig.copy() 
                cv2.putText(
                    overlay_lost,
                    f"PID_LOST PID={pid_lost}",
                    (10, HEIGHT - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )
                try:
                    if s_lost["writer_ol"].poll() is None: # Nếu FFmpeg vẫn đang chạy
                        s_lost["writer_ol"].stdin.write(overlay_lost.tobytes())
                    if s_lost["writer_clean"].poll() is None:
                        s_lost["writer_clean"].stdin.write(orig.tobytes())
                    s_lost["frames_written"] = int(s_lost.get("frames_written", 0)) + 1
                except:
                    pass
               

                if (s_lost["frames_written"] % 50) == 0:
                    dbg_write(s_lost, f"PID_LOST_WRITE_OK frames_written={s_lost['frames_written']}")
            except Exception as e:
                dbg_write(s_lost, f"PID_LOST_WRITE_ERROR {str(e)}")
                close_session(pid_lost, reason="pid_lost_write_error")
                continue

            # ====== check hold timeout ======
            last_seen_ts = float(s_lost.get("last_seen_ts", 0) or 0)
            if last_seen_ts <= 0:
                # nếu thiếu last_seen_ts thì set để khỏi close bậy
                s_lost["last_seen_ts"] = now
                continue

            # Dùng ngưỡng linh động (5s hoặc 30s) tùy vào vị trí người đó
            dynamic_threshold = s_lost.get("current_dynamic_hold", PID_LOST_HOLD_SEC)
            if (now - last_seen_ts) > float(dynamic_threshold):
                dbg_write(s_lost, f"END_BY_TIMEOUT gap={now-last_seen_ts:.2f} > {dynamic_threshold}")
                close_session(pid_lost, reason="pid_lost_timeout")

        # pace
        # THAY THẾ ĐOẠN PACE CŨ BẰNG ĐOẠN NÀY:
        # Giữ đúng FPS dựa trên thời gian thực tế xử lý
        """
        processing_time = time.time() - now 
        sleep_t = dt - processing_time
        if sleep_t > 0:
            time.sleep(sleep_t)
        """
        # THAY THẾ TOÀN BỘ BẰNG ĐOẠN ĐỒNG BỘ NÀY:
        elapsed = time.time() - now
        # dt là 1.0 / FPS_SAVE (ví dụ 1/5 = 0.2s)
        if elapsed < dt:
            time.sleep(dt - elapsed)
        else:
            # Nếu elapsed > dt, nghĩa là máy đang lag, AI chạy không kịp 5 FPS
            # Ta không sleep nhưng FFmpeg đầu ra sẽ tự bù frame nếu dùng -vsync cfr
            pass

    print("🧹 Cutter stopping -> closing sessions...")
    for pid in list(pid_sessions.keys()):
        try:
            close_session(pid, reason="stop_event")
        except:
            pass

# ==============================
# HOURLY RECORDER
# ==============================
def rtsp_hourly_recorder():
    print("🕒 Hourly recorder started for RTSP cameras only")

    def stop_ffmpeg_clean(p: subprocess.Popen):
        try:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except:
                    p.kill()
        except:
            pass

    def convert_ts_to_mp4(ts_path: str, mp4_path: str):
        if not os.path.exists(ts_path):
            return False
        
        try:
            print(f"🔄 Converting {os.path.basename(ts_path)} to MP4...")
            cmd = [
                "ffmpeg", "-y",
                "-i", ts_path,
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-an",
                mp4_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0 and os.path.exists(mp4_path) and os.path.getsize(mp4_path) > 1024:
                print(f"✅ Converted: {mp4_path}")
                try:
                    os.remove(ts_path)
                except:
                    pass
                return True
            return False
        except:
            return False

    # Dictionary chỉ cho camera RTSP
    camera_states = {}
    
    for cam_name in CAMERAS.keys():
        rtsp_url = get_rtsp_url(cam_name)
        # Chỉ thêm camera RTSP (bắt đầu bằng rtsp://)
        if rtsp_url.startswith("rtsp://"):
            camera_states[cam_name] = {
                'last_hour': None,
                'last_out_dir': None,
                'proc': None,
                'rtsp_url': rtsp_url,
                'retry_count': 0,
                'last_error_time': 0
            }
            print(f"✅ {cam_name} sẽ được ghi hình theo giờ (RTSP)")
        else:
            print(f"⏭️ {cam_name} là file, bỏ qua ghi hình theo giờ")

    if not camera_states:
        print("⚠️ Không có camera RTSP nào, hourly recorder sẽ không hoạt động")
        while not STOP_EVENT.is_set():
            time.sleep(60)  # Ngủ 60 giây rồi kiểm tra lại
        return

    while not STOP_EVENT.is_set():
        now = datetime.now()
        date = now.strftime("%Y%m%d")
        hour = now.strftime("%Hh")

        for cam_name, state in camera_states.items():
            try:
                # Bỏ qua nếu lỗi liên tục
                if state['retry_count'] > 5 and time.time() - state['last_error_time'] < 300:
                    continue

                out_dir = os.path.join(HOURLY_DIR, cam_name, date)
                os.makedirs(out_dir, exist_ok=True)

                # Kiểm tra nếu giờ thay đổi
                if hour != state['last_hour']:
                    # Dừng process cũ nếu có
                    if state['proc']:
                        print(f"🛑 Stop hourly ffmpeg for {cam_name} - {state['last_hour']}")
                        stop_ffmpeg_clean(state['proc'])
                        state['proc'] = None

                        # Convert file .ts thành .mp4
                        if state['last_out_dir'] and state['last_hour']:
                            old_ts = os.path.join(state['last_out_dir'], f"{state['last_hour']}.ts")
                            if os.path.exists(old_ts):
                                old_mp4 = os.path.join(state['last_out_dir'], f"{state['last_hour']}.mp4")
                                convert_ts_to_mp4(old_ts, old_mp4)

                    # Bắt đầu ghi cho giờ mới
                    ts_file = os.path.join(out_dir, f"{hour}.ts")
                    print(f"📼 Recording {cam_name} hourly TS: {ts_file}")

                    cmd = [
                        "ffmpeg",
                        "-rtsp_transport", "tcp",
                        "-timeout", "3000000",  # 3 giây timeout
                        "-fflags", "nobuffer",
                        "-flags", "low_delay",
                        "-use_wallclock_as_timestamps", "1",
                        "-i", state['rtsp_url'],
                        "-c:v", "libx264",
                        "-preset", "veryfast",
                        "-tune", "zerolatency",
                        "-pix_fmt", "yuv420p",
                        "-r", str(FPS_SAVE),
                        "-g", str(FPS_SAVE * 2),
                        "-keyint_min", str(FPS_SAVE * 2),
                        "-sc_threshold", "0",
                        "-b:v", "1M",
                        "-maxrate", "1M",
                        "-bufsize", "2M",
                        "-an",
                        "-f", "mpegts",
                        "-y",
                        ts_file
                    ]

                    state['proc'] = subprocess.Popen(
                        cmd, 
                        stdout=subprocess.DEVNULL, 
                        stderr=subprocess.DEVNULL
                    )
                    state['last_hour'] = hour
                    state['last_out_dir'] = out_dir
                    state['retry_count'] = 0

                # Kiểm tra process còn sống không
                if state['proc'] and state['proc'].poll() is not None:
                    return_code = state['proc'].poll()
                    print(f"⚠️ FFmpeg process for {cam_name} died with code {return_code}")
                    
                    state['retry_count'] += 1
                    state['last_error_time'] = time.time()
                    
                    # Convert file hiện tại nếu có
                    if state['last_out_dir'] and state['last_hour']:
                        current_ts = os.path.join(state['last_out_dir'], f"{state['last_hour']}.ts")
                        if os.path.exists(current_ts) and os.path.getsize(current_ts) > 1024:
                            current_mp4 = os.path.join(state['last_out_dir'], f"{state['last_hour']}.mp4")
                            convert_ts_to_mp4(current_ts, current_mp4)
                    
                    # Reset để restart
                    state['proc'] = None
                    state['last_hour'] = None

            except Exception as e:
                print(f"❌ Error for camera {cam_name}: {e}")
                state['retry_count'] += 1
                state['last_error_time'] = time.time()

        time.sleep(5)

# ==============================
# FLASK ROUTES
# ==============================
@app.route("/")
def index():
    cam_list = sorted(CAMERAS.keys())

    cam_data = []
    for cname in cam_list:
        is_online = False
        with camera_locks[cname]:
            if latest_frames.get(cname) is not None:
                is_online = True

        rtsp_url = CAMERAS[cname]
        cam_ip = cam_ip_from_rtsp(rtsp_url)

        cam_data.append({
            "name": cname,
            "ip": cam_ip,
            "status": "Online" if is_online else "Offline",
            "color": "#2ecc71" if is_online else "#e74c3c"
        })

    return render_template_string(r"""
    <html>
    <head>
        <meta charset="utf-8">

        <title>Dashboard Giám Sát</title>
        <style>
            body { background:#121212; color:white; font-family:'Segoe UI', Arial; margin: 0; padding: 20px; }
            h2 { text-align: center; color: #00eaff; text-transform: uppercase; letter-spacing: 2px; }
            
            .dashboard { 
                display: grid; 
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); 
                gap: 20px; padding: 20px; 
            }
            
            .cam-card { 
                background: #1e1e1e; border-radius: 12px; padding: 20px; 
                border: 1px solid #333; transition: 0.3s; cursor: pointer;
                box-shadow: 0 4px 15px rgba(0,0,0,0.5);
                position: relative; overflow: hidden;
            }
            
            .cam-card:hover { transform: translateY(-5px); border-color: #00eaff; background: #252525; }
            
            .status-dot {
                height: 12px; width: 12px; border-radius: 50%; display: inline-block; margin-right: 8px;
            }
            
            .cam-info { margin-bottom: 15px; }
            .cam-name { font-size: 22px; font-weight: bold; display: block; margin-bottom: 5px; }
            .cam-ip { color: #888; font-size: 14px; }

            
            .btn-live { 
                background: #00eaff; color: #000; border: none; padding: 8px 15px; 
                border-radius: 5px; font-weight: bold; cursor: pointer; width: 100%;
            }

            .footer-links { margin-top: 30px; text-align: center; border-top: 1px solid #333; padding-top: 20px; }
            .link-btn { color: yellow; text-decoration: none; font-size: 18px; margin: 0 15px; font-weight: bold; }
            .link-btn:hover { text-decoration: underline; }
        </style>
    </head>
    <body>
        <h2>🧼 Hệ Thống Giám Sát Rửa Tay Trung Tâm</h2>
        
        <div class="dashboard">
            {% for cam in cam_data %}
            <div class="cam-card" onclick="openLive('{{ cam.name }}')">

                <div class="cam-info">
                    <span class="cam-name">{{ cam.name }}</span>
                    <span class="cam-ip">IP: {{ cam.ip }}</span>
                </div>
                <div style="margin-bottom: 15px;">
                    <span class="status-dot" style="background-color: {{ cam.color }}"></span>
                    <span style="color: {{ cam.color }}; font-weight: bold;">{{ cam.status }}</span>
                </div>
                <button class="btn-live">XEM LIVE POPUP</button>

            </div>
            {% endfor %}
        </div>

        <div class="footer-links">
            <a href="/summary" class="link-btn">📊 Xem Tất Cả Kết Quả Phân Tích</a>
            <a href="/test_hourly" class="link-btn" style="color: #00eaff;">📼 Test Video Theo Giờ</a>
            <a href="/score" class="link-btn" style="color: #00ff9d;">🧼 Chấm Điểm Video</a>
        </div>

        <script>
        function openLive(camName) {
            const w = 800;
            const h = 550;
            const left = (screen.width/2)-(w/2);
            const top = (screen.height/2)-(h/2);
            
            window.open(
                "/live_popup?cam=" + camName, 
                "Live_" + camName, 
                "width=" + w + ",height=" + h + ",top=" + top + ",left=" + left + ",resizable=yes,scrollbars=no,status=no,toolbar=no,menubar=no,location=no"
            );
        }
        
        setTimeout(function(){
            window.location.reload();
        }, 10000);
        </script>

    </body>
    </html>
    """, cam_data=cam_data)
# ==============================# ==============================# ==============================
@app.route("/test_hourly")
def test_hourly():
    cam_name = request.args.get("cam") or get_active_cam()
    date_input = request.args.get("date") or datetime.now().strftime("%Y%m%d")
    
    # Chuẩn hóa date_input (YYYY-MM-DD -> YYYYMMDD)
    date_str = date_input.replace("-", "")
    
    # Tạo date_display cho input type="date" (format YYYY-MM-DD)
    if "-" in date_input:
        # Nếu đã có dấu gạch ngang, giữ nguyên
        date_display = date_input
    else:
        # Nếu là YYYYMMDD, chuyển thành YYYY-MM-DD
        if len(date_input) == 8:
            date_display = f"{date_input[:4]}-{date_input[4:6]}-{date_input[6:8]}"
        else:
            date_display = datetime.now().strftime("%Y-%m-%d")
    
    hour_dir = os.path.join(HOURLY_DIR, cam_name, date_str)
    video_files = []
    
    if os.path.exists(hour_dir):
        # Chỉ lấy file .mp4 (vì .ts khó xem trực tiếp trên web)
        video_files = sorted([f for f in os.listdir(hour_dir) if f.endswith(".mp4")], reverse=True)

    cam_options_html = "".join([
        f'<option value="{c}" {"selected" if c == cam_name else ""}>{c}</option>' 
        for c in sorted(CAMERAS.keys())
    ])

    return render_template_string(r"""
    <html>
    <head>
        <title>Test Hourly Videos - {{ cam }}</title>
        <meta charset="utf-8">

        <style>
            body { background: #1a1a1a; color: #eee; font-family: sans-serif; padding: 20px; }
            .container { max-width: 1000px; margin: 0 auto; }
            .header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #444; padding-bottom: 10px; }
            .filter-box { background: #252525; padding: 15px; border-radius: 8px; margin: 20px 0; display: flex; gap: 15px; align-items: center; }
            .video-list { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 15px; }
            .video-card { background: #333; padding: 15px; border-radius: 8px; text-align: center; cursor: pointer; transition: 0.2s; border: 1px solid #444; }
            .video-card:hover { background: #444; border-color: #00eaff; }
            .video-card b { color: #00eaff; display: block; margin-bottom: 10px; }
            .player-box { background: #000; padding: 20px; border-radius: 12px; margin-bottom: 20px; display: none; border: 2px solid #00eaff; }
            video { width: 100%; max-height: 500px; }
            .btn { background: #1e5ad7; color: white; border: none; padding: 8px 15px; border-radius: 5px; cursor: pointer; text-decoration: none; font-size: 14px; }
            .btn-home { background: #444; }
        </style>
    </head>
    <body>

        <div class="container">
            <div class="header">
                <h2>📼 TEST HOURLY RECORDINGS</h2>
                <a href="/" class="btn btn-home">🏠 Trang chủ</a>
            </div>

            <form class="filter-box" method="get">
                <b>Camera:</b>
                <select name="cam" style="padding:5px;">{{ cam_options|safe }}</select>
                <b>Ngày:</b>
                <input type="date" name="date" value="{{ date_display }}" style="padding:5px;">
                <button type="submit" class="btn">🔍 Xem danh sách</button>
            </form>

            <div id="playerBox" class="player-box">
                <h3 id="playingTitle" style="margin-top:0; color:#00eaff;"></h3>
                <video id="mainVideo" controls autoplay>
                    <source src="" type="video/mp4">
                    Trình duyệt không hỗ trợ xem video.
                </video>
            </div>

            <h3>Danh sách video đã convert (.mp4)</h3>
            {% if files %}
                <div class="video-list">
                    {% for f in files %}
                    <div class="video-card" onclick="playVideo('{{ f }}')">
                        <b>🕒 Giờ: {{ f }}</b>
                        <span style="font-size:12px; color:#aaa;">Click để xem</span>
                    </div>
                    {% endfor %}
                </div>
            {% else %}
                <p style="color: #ff4444;">❌ Không tìm thấy video .mp4 nào cho ngày này. (Có thể FFmpeg đang ghi file .ts hoặc chưa convert xong)</p>
            {% endif %}

        </div>

        <script>
            function playVideo(fileName) {
                const playerBox = document.getElementById('playerBox');
                const video = document.getElementById('mainVideo');
                const title = document.getElementById('playingTitle');
                
                // Tạo đường dẫn proxy
                const path = `{{ hourly_root }}/{{ cam }}/{{ date_str }}/${fileName}`;
                const encodedPath = encodeURIComponent(path);
                
                title.innerText = "🎬 Đang phát: " + fileName;
                video.src = "/static_proxy?path=" + encodedPath;
                playerBox.style.display = 'block';
                window.scrollTo({ top: 0, behavior: 'smooth' });
                video.play();
            }
        </script>
    </body>
    </html>
    """, 
    cam=cam_name, 
    cam_options=cam_options_html, 
    date_display=date_display,  # Đã sửa: dùng biến đã tạo
    date_str=date_str,
    files=video_files,
    hourly_root=HOURLY_DIR.replace("\\", "/")
    )
    
# ==============================# ==============================   
    
@app.route("/live_popup")
def live_popup():
    cam_name = request.args.get("cam", DEFAULT_CAM)
    tracker = request.args.get("tracker", DEFAULT_TRACKER)
    
    # Lấy tham số chất lượng từ URL (mặc định: medium)
    quality = request.args.get("quality", "medium")
    
    # Lấy tham số hiển thị box (mặc định: 1 - có box)
    show_boxes = request.args.get("show_boxes", "0")
    
    # Cấu hình độ phân giải theo chất lượng
    quality_config = {
        "low": {"width": 426, "height": 240, "fps": 10, "quality": 50},
        "medium": {"width": 640, "height": 360, "fps": 15, "quality": 65},
        "high": {"width": 854, "height": 480, "fps": 20, "quality": 75},
        "hd": {"width": 1280, "height": 720, "fps": 25, "quality": 85}
    }
    
    config = quality_config.get(quality, quality_config["medium"])
    
    return render_template_string(r"""
    <html>
    <head>

        <title>Live: {{ cam }} ({{ quality }})</title>
        <style>
            body { 
                background: #000; 
                margin: 0; 
                display: flex; 
                flex-direction: column; 
                align-items: center; 
                justify-content: center; 

                min-height: 100vh; 
                color: white; 
                font-family: Arial, sans-serif; 
            }
            
            .header { 
                padding: 15px; 
                font-weight: bold; 
                color: #00eaff; 
                font-size: 18px;
                text-transform: uppercase;
                letter-spacing: 1px;
                text-shadow: 0 0 10px rgba(0,234,255,0.5);
            }
            
            .video-container {
                width: 95%;
                max-width: {{ config.width }}px;

                margin: 0 auto;
                position: relative;
                border-radius: 12px;
                overflow: hidden;
                box-shadow: 0 0 20px rgba(0,234,255,0.3);
                border: 2px solid #00eaff;
            }
            

            img { 
                width: 100%; 
                height: auto; 
                display: block;
                background: #111;
            }
            
            .controls {
                margin-top: 20px;

                display: flex;
                gap: 10px;
                flex-wrap: wrap;
                justify-content: center;
                padding: 10px;
            }
            
            .quality-btn {
                background: #222;
                color: #00eaff;
                border: 1px solid #00eaff;
                padding: 8px 16px;
                border-radius: 20px;
                cursor: pointer;
                font-size: 14px;
                font-weight: bold;
                transition: all 0.3s;
                text-decoration: none;

            }
            
            .quality-btn:hover {
                background: #00eaff;
                color: #000;
                transform: scale(1.05);
                box-shadow: 0 0 15px #00eaff;
            }
            
            .quality-btn.active {
                background: #00eaff;
                color: #000;
            }
            
            /* Checkbox bật/tắt box */
            .box-control {
                background: #222;

                color: #00eaff;
                border: 1px solid #00eaff;
                padding: 8px 16px;
                border-radius: 20px;
                display: flex;
                align-items: center;
                gap: 8px;
            }
            
            .box-control input[type="checkbox"] {
                width: 18px;
                height: 18px;
                cursor: pointer;
                accent-color: #00eaff;
            }
            
            .stats {
                margin-top: 15px;
                color: #888;
                font-size: 12px;
                display: flex;
                gap: 20px;
            }
            
            .stats span {
                color: #00eaff;
                font-weight: bold;
            }
            
            .fps-counter {
                position: absolute;
                top: 10px;
                right: 10px;
                background: rgba(0,0,0,0.7);
                color: #0f0;
                padding: 4px 8px;
                border-radius: 4px;
                font-size: 12px;
                font-family: monospace;

                border: 1px solid #0f0;
            }

            
            .loading {

                position: absolute;

                top: 50%;

                left: 50%;
                transform: translate(-50%, -50%);
                color: white;
                font-size: 14px;
                background: rgba(0,0,0,0.7);
                padding: 8px 16px;
                border-radius: 20px;
                display: none;
            }
            
            .error-message {
                position: absolute;
                top: 50%;
                left: 50%;
                transform: translate(-50%, -50%);
                color: #ff4444;
                font-size: 14px;
                background: rgba(0,0,0,0.8);
                padding: 15px 25px;
                border-radius: 8px;
                border: 1px solid #ff4444;
                display: none;
            }
        </style>
    </head>
    <body>
        <div class="header">
            🔴 LIVE: {{ cam.upper() }} 
            <span style="font-size: 14px; color: #888; margin-left: 10px;">{{ quality|upper }}</span>
        </div>
        
        <div class="video-container">
            <img id="stream" 
                 src="/video?cam={{ cam }}&tracker={{ tracker }}&quality={{ quality }}&show_boxes={{ show_boxes }}" 
                 alt="Live Stream"
                 onload="hideLoading()">
            <div class="fps-counter" id="fps">0 fps</div>
            <div class="loading" id="loading">Đang tải...</div>
            <div class="error-message" id="error">Mất kết nối, đang thử lại...</div>

        </div>
        
        <div class="controls">
            <a href="/live_popup?cam={{ cam }}&tracker={{ tracker }}&quality=low&show_boxes={{ show_boxes }}" 
               class="quality-btn {% if quality == 'low' %}active{% endif %}">
                📱 Thấp (426p)
            </a>
            <a href="/live_popup?cam={{ cam }}&tracker={{ tracker }}&quality=medium&show_boxes={{ show_boxes }}" 
               class="quality-btn {% if quality == 'medium' %}active{% endif %}">
                📱 Trung bình (640p)
            </a>
            <a href="/live_popup?cam={{ cam }}&tracker={{ tracker }}&quality=high&show_boxes={{ show_boxes }}" 
               class="quality-btn {% if quality == 'high' %}active{% endif %}">
                🖥️ Cao (854p)
            </a>
            <a href="/live_popup?cam={{ cam }}&tracker={{ tracker }}&quality=hd&show_boxes={{ show_boxes }}" 
               class="quality-btn {% if quality == 'hd' %}active{% endif %}">
                🖥️ HD (720p)
            </a>
            
            <!-- Checkbox bật/tắt bounding box -->
            <div class="box-control">
                <input type="checkbox" id="showBoxes" 
                       {% if show_boxes == '1' %}checked{% endif %}
                       onchange="toggleBoxes()">
                <label for="showBoxes">🔲 Hiện bounding box</label>
            </div>
        </div>
        
        <div class="stats">
            <div>Độ phân giải: <span>{{ config.width }}x{{ config.height }}</span></div>
            <div>FPS: <span>{{ config.fps }}</span></div>
            <div>Chất lượng: <span>{{ config.quality }}%</span></div>
        </div>
        
        <script>
            const img = document.getElementById("stream");
            const fpsElement = document.getElementById("fps");
            const loadingElement = document.getElementById("loading");
            const errorElement = document.getElementById("error");
            
            let lastFrameTime = performance.now();
            let frameCount = 0;
            let fps = 0;
            
            function showLoading() {
                loadingElement.style.display = "block";
            }
            
            function hideLoading() {
                loadingElement.style.display = "none";
                errorElement.style.display = "none";
            }
            
            function showError() {
                errorElement.style.display = "block";
            }
            
            // Tính FPS
            function updateFPS() {
                const now = performance.now();
                frameCount++;
                
                if (now - lastFrameTime >= 1000) {
                    fps = frameCount;
                    fpsElement.textContent = fps + " fps";
                    frameCount = 0;
                    lastFrameTime = now;
                }
                
                requestAnimationFrame(updateFPS);
            }
            
            // Xử lý lỗi stream
            img.onerror = function() {
                showError();
                setTimeout(() => {
                    const timestamp = Date.now();
                    const showBoxes = document.getElementById('showBoxes').checked ? '1' : '0';
                    img.src = "/video?cam={{ cam }}&tracker={{ tracker }}&ts=" + timestamp + "&quality={{ quality }}&show_boxes=" + showBoxes;
                }, 2000);
            };
            
            img.onload = function() {

                hideLoading();
            };
            
            // Hàm toggle bounding box
            function toggleBoxes() {
                const showBoxes = document.getElementById('showBoxes').checked ? '1' : '0';
                const timestamp = Date.now();
                img.src = "/video?cam={{ cam }}&tracker={{ tracker }}&ts=" + timestamp + "&quality={{ quality }}&show_boxes=" + showBoxes;
            }
            
            // Bắt đầu tính FPS
            updateFPS();
            
            // Thêm timestamp để tránh cache mỗi 30 giây
            setInterval(() => {
                const timestamp = Date.now();
                const showBoxes = document.getElementById('showBoxes').checked ? '1' : '0';
                img.src = "/video?cam={{ cam }}&tracker={{ tracker }}&ts=" + timestamp + "&quality={{ quality }}&show_boxes=" + showBoxes;
            }, 30000);
            
            // Double-click để fullscreen
            img.addEventListener('dblclick', function() {
                if (this.requestFullscreen) {
                    this.requestFullscreen();
                }
            });
        </script>
    </body>
    </html>
    """, 
    cam=cam_name, 
    tracker=tracker, 
    quality=quality,
    show_boxes=show_boxes,
    config=config
    )
 #========================================================#   
@app.route("/video")
def video():
    try:
        print("="*50)
        print("🎥 /video được gọi")
        print(f"Request args: {dict(request.args)}")
        
        cam_name = (request.args.get("cam") or DEFAULT_CAM).strip()
        print(f"Camera: {cam_name}")
        
        if cam_name not in CAMERAS:
            print(f"❌ Camera {cam_name} không tồn tại!")
            cam_name = DEFAULT_CAM
            
        set_active_cam(cam_name)

        tracker = (request.args.get("tracker") or DEFAULT_TRACKER).strip()
        quality = request.args.get("quality", "medium")
        show_boxes = request.args.get("show_boxes", "0") == "1"
        
        print(f"Quality: {quality}, Show boxes: {show_boxes}")
        
        quality_config = {
            "low": {"width": 426, "height": 240, "fps": 10, "quality": 50},
            "medium": {"width": 640, "height": 360, "fps": 15, "quality": 65},
            "high": {"width": 854, "height": 480, "fps": 20, "quality": 75},
            "hd": {"width": 1280, "height": 720, "fps": 25, "quality": 85}
        }
        
        config = quality_config.get(quality, quality_config["medium"])
        print(f"Config: {config}")
        
        # Kiểm tra camera có frame không
        with camera_locks[cam_name]:
            has_frame = latest_frames.get(cam_name) is not None
            print(f"Camera {cam_name} has frame: {has_frame}")
        
        # Kiểm tra hàm stream
        print("📦 Gọi mjpeg_stream_custom...")
        
        return Response(
            mjpeg_stream_custom(cam_name, tracker, config, show_boxes),
            mimetype="multipart/x-mixed-replace; boundary=frame"
        )
        
    except Exception as e:
        print(f"❌ LỖI TRONG /video: {str(e)}")
        import traceback
        traceback.print_exc()
        return f"Internal Server Error: {str(e)}", 500
    
 #========================================================#   
@app.route("/static_proxy")
def static_proxy():
    path = request.args.get("path")
    if not path:
        return "❌ Thiếu path", 400

    path = unquote(path).replace("\\", "/")
    if not os.path.exists(path):
        return f"❌ File không tồn tại:<br>{path}", 404

    file_size = os.path.getsize(path)

    mime, _ = mimetypes.guess_type(path)
    if not mime:
        mime = "video/mp4"

    range_header = request.headers.get("Range", None)
    if not range_header:
        def generate():
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    yield chunk
        rv = Response(generate(), mimetype=mime)
        rv.headers["Content-Length"] = str(file_size)
        rv.headers["Accept-Ranges"] = "bytes"
        rv.headers["Cache-Control"] = "no-cache"
        return rv

    try:
        units, rng = range_header.split("=")
        if units.strip() != "bytes":
            return "❌ Range units không hỗ trợ", 416
        start_s, end_s = rng.split("-")
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else file_size - 1
    except Exception:
        return "❌ Range header không hợp lệ", 416

    start = max(0, start)
    end = min(end, file_size - 1)
    if start > end:
        return "❌ Range không hợp lệ", 416

    length = end - start + 1

    def generate_range():
        with open(path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk_size = min(1024 * 1024, remaining)
                data = f.read(chunk_size)
                if not data:
                    break
                remaining -= len(data)
                yield data

    rv = Response(generate_range(), status=206, mimetype=mime)
    rv.headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"
    rv.headers["Accept-Ranges"] = "bytes"
    rv.headers["Content-Length"] = str(length)
    rv.headers["Cache-Control"] = "no-cache"
    return rv

 #========================================================#   
@app.route("/hourly/status")
def hourly_status():
    """Xem trạng thái ghi hình theo giờ"""
    status = {}
    
    for cam_name in CAMERAS.keys():
        date = datetime.now().strftime("%Y%m%d")
        hour_dir = os.path.join(HOURLY_DIR, cam_name, date)
        
        files = []
        if os.path.exists(hour_dir):
            files = sorted(os.listdir(hour_dir))
        
        status[cam_name] = {
            "today": date,
            "files": files,
            "count": len(files)
        }
    
    return jsonify(status)
    
# ==============================
# WATCH (SMART AUDIT UI) - Giữ nguyên như cũ
# ==============================
WATCH_AUDIT_HTML = r"""
<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{ title }}</title>

  <style>
    body{ margin:0; font-family:Arial; background:#f4f6f8; }

    /* HEADER */
    .header{
      background:#1e5ad7;
      color:white;
      padding:8px 12px;
      display:flex;
      align-items:center;
      justify-content:space-between;

      height:44px;
      box-sizing:border-box;
    }
    .header-left{ font-weight:bold; font-size:15px; }
    .header-right{ display:flex; gap:6px; align-items:center; }
    .hdr-btn{
      padding:5px 8px;
      font-size:13px;
      border:none;
      border-radius:6px;
      cursor:pointer;

      background:#e3ecff;
      color:#1e5ad7;
      font-weight:700;
    }
    .hdr-btn.primary{ background:#2e7dff; color:#fff; }
    .hdr-btn.danger{ background:#c62828; color:#fff; }
    .hdr-btn:hover{ opacity:0.92; }

    /* GRID */
    .main{
      display:grid;
      grid-template-columns: 1fr 340px 420px; /* VIDEO | STEP | AUDIT */
      height:calc(100vh - 44px);
    }

    /* VIDEO */
    .video-panel{
      background:#111;
      padding:10px;
      color:#fff;
      overflow:auto;
    }
    .wrap{ position:relative; width:100%; }
    video{
      width:100%;
      border-radius:10px;
      display:block;
      background:#000;
      border:3px solid cyan;
    }
    .seekgroup{
      position:absolute;
      bottom:40px;
      left:160px;
      display:flex;
      gap:6px;
      z-index:999;
      opacity:0;
      transition:opacity .15s ease;

    }
    .wrap:hover .seekgroup{ opacity:1; }
    .seekbtn{
      width:46px; height:22px;
      border-radius:10px;
      border:1px solid rgba(255,255,255,0.95);
      background:rgba(255,255,255,0.92);
      color:#000;
      font-size:11px;
      font-weight:800;
      cursor:pointer;
      user-select:none;
      display:flex;
      align-items:center;
      justify-content:center;
      box-shadow:0 2px 8px rgba(0,0,0,0.35);
    }
    .seekbtn:hover{ background:#fff; }

    .video-controls{
      margin-top:8px;
      display:flex;
      gap:8px;
      align-items:center;
      flex-wrap:wrap;
    }
    .pill{
      background:rgba(255,255,255,0.12);
      border:1px solid rgba(255,255,255,0.18);
      padding:4px 8px;
      border-radius:999px;
      font-size:12px;
    }

    /* STEP */
    .step-panel{
      background:#fff;
      border-left:1px solid #ddd;
      padding:10px;
      overflow-y:auto;
    }
    .step-group h4{
      margin:10px 0 8px;
      color:#1e5ad7;
      font-size:14px;
    }
    .step-btn{
      width:100%;
      text-align:left;
      padding:8px 10px;
      margin-bottom:4px;
      border:1px solid #ddd;
      background:#f8f8f8;
      border-radius:8px;
      cursor:pointer;
      position:relative;
      font-size:14px;
    }
    .step-btn.active{
      background:#2e7d32;
      color:#fff;
      border-color:#2e7d32;
    }
    .step-btn .rec{
      display:none;
      font-size:12px;
      margin-top:4px;
      color:#e8ffe8;
      font-weight:700;
    }
    .step-btn.active .rec{ display:block; }

    /* AUDIT */
    .audit-panel{
      background:#fff;
      border-left:1px solid #ddd;
      padding:10px;
      overflow-y:auto;
    }

    /* DEBUG */
    .audit-log{
      margin-top:10px;
      padding:10px;
      font-size:12px;
      line-height:1.4;
      background:#ffffff;
      color:#263238;
      border:1px solid #d0d7de;
      border-radius:8px;
      max-height:220px;
      overflow:auto;
      white-space:pre-wrap;
    }
    .audit-log::before{
      content:"AUDIT DEBUG";
      display:block;
      font-weight:bold;
      font-size:12px;
      color:#1e5ad7;
      margin-bottom:6px;
    }

    /* HELP MODAL */
    .help-modal{
      position:fixed;
      inset:0;
      display:none;
      align-items:center;

      justify-content:center;
      padding:16px;
      background:rgba(0,0,0,0.45);
      z-index:9999;
    }
    .help-modal.show{ display:flex; }
    .help-card{
      width:min(820px, 96vw);
      max-height:85vh;
      overflow:auto;
      background:#fff;
      border-radius:12px;
      box-shadow:0 10px 30px rgba(0,0,0,0.25);
      border:1px solid rgba(0,0,0,0.08);
    }
    .help-head{
      position:sticky;
      top:0;
      display:flex;
      align-items:center;
      justify-content:space-between;
      gap:10px;
      padding:12px 14px;
      background:#f7f9ff;
      border-bottom:1px solid #e5e7eb;
    }
    .help-head b{ color:#1e5ad7; }
    .help-close{
      border:none;
      background:#e3ecff;

      color:#1e5ad7;
      border-radius:8px;
      padding:6px 10px;
      cursor:pointer;
      font-weight:bold;
    }
    .help-body{ padding:14px; font-size:14px; color:#263238; }
    .help-body h5{ margin:12px 0 6px; color:#1e5ad7; }
    .help-body ul{ margin:6px 0 0 18px; }
    .help-kbd{
      display:inline-block;
      padding:2px 6px;
      border:1px solid #d0d7de;
      border-bottom-width:2px;
      border-radius:6px;
      font-family:ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      font-size:12px;
      background:#f8fafc;
    }
    /* TIMELINE VISUAL */
.timeline-visual {
  margin-top: 15px;
  padding: 10px;
  background: #1e1e2f;
  border-radius: 8px;
  border: 1px solid #334155;
}

.timeline-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 10px;
  color: #94a3b8;
  font-size: 12px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}


.timeline-header span:first-child {

  color: #38bdf8;
}

.timeline-container {
  position: relative;
  height: 60px;
  background: #0f172a;
  border-radius: 4px;
  margin-bottom: 5px;
  overflow: hidden;
}

.timeline-track {
  position: absolute;

  top: 0;
  left: 0;
  height: 100%;
  width: 100%;
  display: flex;
}

.timeline-segment {
  height: 100%;

  position: relative;
  transition: all 0.2s;
}

.timeline-segment:hover {
  opacity: 0.9;

  transform: scaleY(1.05);
}

.segment-label {
  position: absolute;
  bottom: -18px;
  left: 50%;
  transform: translateX(-50%);
  font-size: 9px;
  color: #cbd5e1;
  white-space: nowrap;
  background: #1e293b;
  padding: 2px 4px;
  border-radius: 3px;
  opacity: 0;
  transition: opacity 0.2s;
  pointer-events: none;

  z-index: 10;
}

.timeline-segment:hover .segment-label {
  opacity: 1;
}

.timeline-markers {
  position: relative;

  height: 20px;
  margin-top: 20px;
}

.timeline-marker {
  position: absolute;
  transform: translateX(-50%);
  font-size: 10px;
  color: #64748b;
}

.timeline-marker-line {
  position: absolute;
  top: -8px;
  left: 50%;
  transform: translateX(-50%);
  width: 1px;
  height: 6px;
  background: #475569;
}

/* Legend */
.timeline-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 25px;
  padding-top: 10px;
  border-top: 1px solid #334155;
}

.legend-item {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  color: #cbd5e1;
}


.legend-color {
  width: 12px;
  height: 12px;
  border-radius: 3px;
}

/* Time markers */
.time-marker-container {
  display: flex;
  justify-content: space-between;
  margin-top: 5px;
  padding: 0 5px;
  font-size: 10px;
  color: #64748b;
}
  </style>
</head>

<body>

<div class="header">
  <div class="header-left">
    SMART AUDIT – {{ short_title }}
  </div>

  <div class="header-right">
    <a class="hdr-btn" href="/summary?date={{ back_date }}&cam={{ cam }}">⬅ Quay lại</a>
    <button onclick="openHelp()" class="hdr-btn">❔ Hướng dẫn</button>
    <button onclick="saveAudit()" class="hdr-btn primary">💾 Save</button>
    <button onclick="deleteAudit()" class="hdr-btn danger">❌ Xóa label</button>
  </div>
</div>

<!-- HELP -->
<div id="helpModal" class="help-modal" aria-hidden="true">
  <div class="help-card" role="dialog" aria-modal="true">
    <div class="help-head">
      <b>Hướng dẫn gán nhãn</b>
      <button class="help-close" onclick="closeHelp()">✕</button>
    </div>
    <div class="help-body">
      <h5>1) Gán nhãn step</h5>
      <ul>
        <li>Bấm step để <b>bắt đầu</b> → bấm lại step đó để <b>kết thúc</b>.</li>
        <li>Không được chuyển step khi step trước chưa kết thúc.</li>
      </ul>

      <h5>2) Phím tắt</h5>
      <ul>
        <li><span class="help-kbd">Space</span>: Play/Pause</li>
        <li><span class="help-kbd">←</span>/<span class="help-kbd">→</span>: tua -5s / +5s</li>
        <li><span class="help-kbd">Enter</span>: kết thúc step đang active</li>
        <li><span class="help-kbd">S</span>: Save</li>
        <li><span class="help-kbd">Esc</span>: đóng help</li>
      </ul>
    </div>
  </div>
</div>

<div class="main">

  <!-- VIDEO -->
  <div class="video-panel">
    <div class="wrap">
      <video id="v" controls preload="metadata" autoplay playsinline>
        <source src="/static_proxy?path={{ encoded }}" type="video/mp4">
      </video>

      <div class="seekgroup">
        <button class="seekbtn" onclick="skip(-5)" title="-5s">-5s</button>
        <button class="seekbtn" onclick="skip(5)"  title="+5s">+5s</button>
      </div>
    </div>

    <div class="video-controls">
      <span class="pill">⏱ <span id="t">0.00</span>s</span>
      <span class="pill">FILE: {{ file }}</span>
      <span class="pill">MODE: {{ mode }}</span>
    </div>
    <!-- ===================== -->
    <!-- ⚠️ LỖI QUY TRÌNH (MANUAL FLAG) -->
    <!-- ===================== -->
    <div style="
      margin-top:10px;
      border:1px solid #ffd2a8;
      background:#fff8f0;
      padding:10px;
      border-radius:8px;
      display:flex;
      align-items:center;
      justify-content:space-between;
      gap:10px;
      flex-wrap:wrap;
    ">
      <div style="font-weight:bold;color:#e65100;">
        ⚠️ BÁO LỖI QUY TRÌNH
      </div>

      <div style="display:flex; gap:8px; flex-wrap:wrap;">
        <button onclick="addManualFlag('cham_voi')"
                style="padding:8px 12px;border:none;border-radius:8px;cursor:pointer;background:#ffcc80;font-weight:700;">
          🚫 Chạm vòi nước
        </button>

        <button onclick="addManualFlag('ha_tay')"
                style="padding:8px 12px;border:none;border-radius:8px;cursor:pointer;background:#ffcc80;font-weight:700;">
          🚫 Hạ tay dưới khuỷu
        </button>

        <button onclick="clearManualFlags()"
                style="padding:8px 12px;border:none;border-radius:8px;cursor:pointer;background:#ef9a9a;font-weight:800;">
          🧹 Clear
        </button>
      </div>
    </div>
    
<!-- TEST TIMELINE -->
{{ timeline_html|safe }}

<!-- ===================== -->
<!-- 🕒 TIMELINE VISUAL (NHẬN DIỆN HÀNH ĐỘNG) -->

<!-- ===================== -->
<div class="timeline-visual">
  <div class="timeline-header">
    <span>TIMELINE NHẬN DIỆN HÀNH ĐỘNG (AI AUDIT)</span>
    <span><span id="currentTime">0:00</span> / <span id="totalDuration">0:00</span></span>
  </div>
  
  <div class="timeline-container">
    <div class="timeline-track" id="timelineTrack">
      <!-- Các segment sẽ được JavaScript tạo động -->
    </div>
  </div>
  
  <!-- Time markers -->
  <div class="time-marker-container" id="timeMarkers">
    <!-- Markers sẽ được tạo động -->
  </div>
  
  <!-- Legend -->
  <div class="timeline-legend">
    <div class="legend-item">
      <div class="legend-color" style="background:#60a5fa;"></div>
      <span>Nước/Rửa trôi</span>
    </div>
    <div class="legend-item">
      <div class="legend-color" style="background:#fbbf24;"></div>
      <span>Lấy xà phòng</span>
    </div>
    <div class="legend-item">
      <div class="legend-color" style="background:#34d399;"></div>
      <span>Chà móng</span>
    </div>

    <div class="legend-item">
      <div class="legend-color" style="background:#a78bfa;"></div>
      <span>Các bước chà tay</span>
    </div>
    <div class="legend-item">
      <div class="legend-color" style="background:#f87171;"></div>
      <span>Cảnh báo lỗi</span>
    </div>
  </div>
</div>

<pre id="log" class="audit-log"></pre>
<!-- ===================== -->
<!-- 📝 GHI CHÚ ĐẶC ĐIỂM SAI (THÊM VÀO ĐÂY) -->
<!-- ===================== -->
<div style="
    margin-top:10px;
    border:1px solid #c5cae9;
    background:#e8eaf6;
    padding:10px;
    border-radius:8px;
">
    <div style="font-weight:bold;color:#283593;margin-bottom:8px;">
        📝 GHI CHÚ ĐẶC ĐIỂM SAI (TẢI VỀ ĐỂ ĐÁNH GIÁ)
    </div>
    
    <textarea id="errorNote" 
              rows="3" 
              style="width:100%; padding:8px; border-radius:6px; border:1px solid #aaa; font-family:inherit; resize:vertical;"
              placeholder="Nhập mô tả chi tiết về lỗi, đặc điểm sai của quy trình..."></textarea>
    
    <div style="display:flex; gap:10px; margin-top:10px; justify-content:flex-end;">
        <button onclick="saveErrorNote()" 
                style="padding:6px 15px; background:#283593; color:white; border:none; border-radius:6px; cursor:pointer;">
            💾 Lưu ghi chú
        </button>
        <button onclick="downloadVideo()" 
                style="padding:6px 15px; background:#2e7d32; color:white; border:none; border-radius:6px; cursor:pointer;">
            ⬇️ Tải video
        </button>
    </div>
</div>
</div>  <!-- ĐÓNG video-panel -->

  <!-- STEP -->
  <div class="step-panel">
    <div class="step-group">
      <h4>NGUYÊN TẮC TRƯỚC KHI VST</h4>
      <button class="step-btn" onclick="markStep('1',this)">1. Móng / Trang sức<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('2',this)">2. Trang phục / Mũ / KT<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('3',this)">3. Vén tay áo (≈ 8cm)<div class="rec">⏱ Recording...</div></button>
    </div>

    <div class="step-group">
      <h4>QUY TRÌNH ĐÁNH KẼ MÓNG</h4>
      <button class="step-btn" onclick="markStep('4.1',this)">1. Làm ướt tay<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('4.2',this)">2. Lấy xà phòng BC<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('4.3',this)">3. Chà móng (30s)<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('4.4',this)">4. Rửa trôi xà phòng<div class="rec">⏱ Recording...</div></button>
    </div>

    <div class="step-group">
      <h4>RỬA TAY KHỬ KHUẨN LẦN 1</h4>
      <button class="step-btn" onclick="markStep('5',this)">5. Lấy xà phòng<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('6.1',this)">6.1 Chà lòng tay<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('6.2',this)">6.2 Chà mu tay<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('6.3',this)">6.3 Chà kẽ ngón<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('6.4',this)">6.4 Chà ngón cái<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('6.5',this)">6.5 Chà đầu ngón<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('7',this)">7. Chà tới khuỷu tay<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('8',this)">8. Tráng sạch tay<div class="rec">⏱ Recording...</div></button>
    </div>

    <div class="step-group">
      <h4>RỬA TAY KHỬ KHUẨN LẦN 2</h4>
      <button class="step-btn" onclick="markStep('10',this)">10. Lấy xà phòng<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('11.1',this)">11.1 Chà lòng tay<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('11.2',this)">11.2 Chà mu tay<div class="rec">⏱ Recording...</div></button>

      <button class="step-btn" onclick="markStep('11.3',this)">11.3 Chà kẽ ngón<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('11.4',this)">11.4 Chà ngón cái<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('11.5',this)">11.5 Chà đầu ngón<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('12',this)">12. Chà tới khuỷu tay<div class="rec">⏱ Recording...</div></button>
      <button class="step-btn" onclick="markStep('13',this)">13. Tráng sạch tay<div class="rec">⏱ Recording...</div></button>
    </div>

  </div>

  <!-- AUDIT -->
  <div class="audit-panel">
    {{ audit_table|safe }}
  </div>

</div>

<script>
const CAM = "{{ cam }}";
const FILE = "{{ file }}";
const MODE = "{{ mode }}";
const BACK_DATE = "{{ back_date }}";

const v = document.getElementById("v");
const log = document.getElementById("log");

let segments = [];
let activeStep = null;
let activeStart = 0;

let auditState = {
  checklist: {},
  result: {},
  manual_flags: []
};

// ============================
// LOAD EXISTING JSON (if any)
// ============================
const EXISTING = {{ existing_json|safe }};
const SUMMARY_INFO = {{ summary_json|safe }};

if(EXISTING && typeof EXISTING === "object"){
  if(Array.isArray(EXISTING.segments)) segments = EXISTING.segments;
  if(EXISTING.audit && typeof EXISTING.audit === "object") auditState = EXISTING.audit;
}

// ============================
// MAP STEP TO TYPE FUNCTION
// ============================
function getActionTypeFromStep(step) {
  const stepMap = {
    '1': 'nguyentac',
    '2': 'nguyentac',
    '3': 'nguyentac',
    '4.1': 'nuoc',
    '4.2': 'xaphong',
    '4.3': 'mong',
    '4.4': 'nuoc',
    '5': 'xaphong',
    '6.1': 'longtay',
    '6.2': 'mutay',
    '6.3': 'kengon',
    '6.4': 'ngoncai',
    '6.5': 'daungon',
    '7': 'khuuyu',
    '8': 'nuoc',
    '10': 'xaphong',
    '11.1': 'longtay',
    '11.2': 'mutay',
    '11.3': 'kengon',
    '11.4': 'ngoncai',
    '11.5': 'daungon',
    '12': 'khuuyu',
    '13': 'nuoc',
    'error_cham_voi': 'error',
    'error_ha_tay': 'error'
  };
  return stepMap[step] || 'default';
}

function getActionLabelFromStep(step) {
  const labelMap = {
    '1': 'Móng/Trang sức',
    '2': 'Trang phục/Mũ/KT',
    '3': 'Vén tay áo',
    '4.1': 'Làm ướt tay',
    '4.2': 'Lấy xà phòng BC',
    '4.3': 'Chà móng',
    '4.4': 'Rửa trôi xà phòng',
    '5': 'Lấy xà phòng',
    '6.1': 'Chà lòng tay',
    '6.2': 'Chà mu tay',
    '6.3': 'Chà kẽ ngón',
    '6.4': 'Chà ngón cái',
    '6.5': 'Chà đầu ngón',
    '7': 'Chà tới khuỷu tay',
    '8': 'Tráng sạch tay',
    '10': 'Lấy xà phòng',
    '11.1': 'Chà lòng tay',
    '11.2': 'Chà mu tay',
    '11.3': 'Chà kẽ ngón',
    '11.4': 'Chà ngón cái',
    '11.5': 'Chà đầu ngón',
    '12': 'Chà tới khuỷu tay',
    '13': 'Tráng sạch tay',
    'error_cham_voi': 'Chạm vòi nước',
    'error_ha_tay': 'Hạ tay dưới khuỷu'
  };
  return labelMap[step] || `Bước ${step}`;
}

function openHelp(){
  const m = document.getElementById("helpModal");
  if(!m) return;
  m.classList.add("show");
}
function closeHelp(){
  const m = document.getElementById("helpModal");
  if(!m) return;
  m.classList.remove("show");
}

document.addEventListener("keydown", (e) => {
  const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
  if (tag === "input" || tag === "select" || tag === "textarea") return;

  if(e.key === "Escape") closeHelp();

  if(e.key === "ArrowLeft") skip(-5);
  if(e.key === "ArrowRight") skip(5);

  if(e.key === "Enter"){
    if(activeStep !== null){
      segments.push({ step: activeStep, start: activeStart, end: v.currentTime });
      activeStep = null;
      activeStart = 0;
      document.querySelectorAll(".step-btn").forEach(b => b.classList.remove("active"));
      updateTimelineFromSegments(segments);
      render();
    }
  }

  if(e.key === "s" || e.key === "S") saveAudit();
});

function getDur() {
  if (Number.isFinite(v.duration) && !Number.isNaN(v.duration) && v.duration > 0) return v.duration;
  if (v.seekable && v.seekable.length > 0) return v.seekable.end(v.seekable.length - 1);
  return 0;
}
function clampTime(x) {
  const dur = getDur();
  if (dur <= 0) return 0;
  if (x < 0) return 0;
  if (x > dur) return dur - 0.05;
  return x;
}
function isSeekReady() { return v.readyState >= 1 && (getDur() > 0); }

function safeSeek(target) {
  const go = () => {
    if (!isSeekReady()) return;
    const tt = clampTime(target);
    try { if (typeof v.fastSeek === "function") v.fastSeek(tt); else v.currentTime = tt; } catch(e) {}
  };
  if (isSeekReady()) go();
  else {
    const once = () => { go(); };
    v.addEventListener("loadedmetadata", once, { once:true });
    v.addEventListener("canplay", once, { once:true });
    v.addEventListener("progress", once, { once:true });
  }
}
function skip(sec){ safeSeek((v.currentTime || 0) + sec); }

v.ontimeupdate = () => {
  const t = document.getElementById("t");
  if(t) t.innerText = (v.currentTime || 0).toFixed(2);
};

function markStep(step, btn){
  const t = v.currentTime || 0;

  // START
  if(activeStep === null){
    activeStep = step;
    activeStart = t;
    document.querySelectorAll(".step-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    render();
    return;
  }

  // khác step
  if(activeStep !== step){
    alert("⚠️ Vui lòng kết thúc bước hiện tại trước!");
    return;
  }

  // END
  if (t > activeStart) {
    segments.push({ step: activeStep, start: activeStart, end: t });
    console.log(`✅ Thêm segment: ${activeStep} từ ${activeStart.toFixed(2)}s đến ${t.toFixed(2)}s`);
  } else {
    alert("⚠️ Thời gian kết thúc phải lớn hơn thời gian bắt đầu!");
    return;
  }
  
  activeStep = null;
  activeStart = 0;
  document.querySelectorAll(".step-btn").forEach(b => b.classList.remove("active"));
  
  // 🚨 Cập nhật timeline
  updateTimelineFromSegments(segments);
  render();
}

function addManualFlag(code){
  if(!auditState.manual_flags) auditState.manual_flags = [];

  // chống trùng
  if(!auditState.manual_flags.includes(code)){
    auditState.manual_flags.push(code);
    
    // Thêm segment lỗi vào timeline
    const currentTime = v.currentTime || 0;
    const errorStep = code === 'cham_voi' ? 'error_cham_voi' : 'error_ha_tay';
    
    segments.push({
      step: errorStep,
      start: Math.max(0, currentTime - 2),
      end: currentTime
    });
    
    // Cập nhật timeline
    updateTimelineFromSegments(segments);
  }

  render();
}

function clearManualFlags(){
  auditState.manual_flags = [];
  
  // Xóa các segment lỗi khỏi segments
  segments = segments.filter(s => !s.step || !s.step.startsWith('error'));
  
  // Cập nhật timeline
  updateTimelineFromSegments(segments);
  render();
}

function updateAuditState(){
    const checklist = {};
    const result = {};

    // Lấy tất cả radio buttons trong audit panel
    document.querySelectorAll(".audit-panel input[type=radio]").forEach(r => {
        if (r.checked) {
            if(r.name.startsWith("result_")) {
                result[r.name] = r.value;
                console.log(`📌 Lưu result: ${r.name} = ${r.value}`);
            } else {
                checklist[r.name] = r.value;
                console.log(`📌 Lưu checklist: ${r.name} = ${r.value}`);
            }
        }
    });

    // Lấy tất cả ghi chú text
    document.querySelectorAll(".audit-panel input[type=text][id^='note_']").forEach(t => {
        if(t.value.trim()) {
            checklist[t.id.replace("note_", "") + "_note"] = t.value.trim();
            console.log(`📝 Lưu ghi chú: ${t.id} = ${t.value.trim()}`);
        }
    });

    // Lấy tất cả input time
    document.querySelectorAll(".audit-panel input[type=time][name]").forEach(t => {
        if(t.value) {
            checklist[t.name] = t.value;
            console.log(`⏰ Lưu thời gian: ${t.name} = ${t.value}`);
        }
    });

    auditState.checklist = checklist;
    auditState.result = result;

    // Tự động suy ra kết quả final
    if(result.result_principle && result.result_process){
        const final = (result.result_principle === "dat" && result.result_process === "dat") ? "dat" : "khong_dat";
        auditState.result.result_final = final;
        const rr = document.querySelector(`.audit-panel input[name="result_final"][value="${final}"]`);
        if(rr && !rr.checked) rr.checked = true;
        console.log(`🎯 Kết quả cuối cùng: ${final}`);
    }
    
    // Cập nhật timeline
    if (segments && segments.length > 0) {
        updateTimelineFromSegments(segments);
    }
    
    render();
}

// ============================
// APPLY AUDIT JSON -> UI (restore)
// ============================
function applyAuditToUI() {
    // Reset về trạng thái mặc định nếu không có dữ liệu cũ
    if (!EXISTING || !EXISTING.audit) {
        auditState = { checklist: {}, result: {}, manual_flags: [], notes: {} };
        return;
    }

    // Cập nhật biến auditState toàn cục từ dữ liệu đã lưu
    auditState = EXISTING.audit;
    if (!auditState.checklist) auditState.checklist = {};
    if (!auditState.result) auditState.result = {};
    if (!auditState.manual_flags) auditState.manual_flags = [];
    if (!auditState.notes) auditState.notes = {};

    const ck = auditState.checklist;
    const rs = auditState.result;

    console.log("📥 Đang khôi phục dữ liệu từ file JSON...");
    console.log("📋 Checklist data:", ck);
    console.log("📊 Result data:", rs);
    console.log("🏷️ Manual flags:", auditState.manual_flags);
    console.log("📝 Notes:", auditState.notes);

    // 1) Khôi phục các nút Radio trong Checklist (C/K/KAD)
    for (const name in ck) {
        if (name.endsWith("_note")) continue; // Bỏ qua ghi chú để xử lý ở bước 3
        const val = ck[name];
        const r = document.querySelector(`.audit-panel input[type=radio][name="${name}"][value="${val}"]`);
        if (r) {
            r.checked = true;
            console.log(`✅ Đã khôi phục radio: ${name} = ${val}`);
        } else {
            console.warn(`⚠️ Không tìm thấy radio: ${name} với value=${val}`);
        }
    }

    // 2) Khôi phục các nút Radio trong phần Kết quả (Đạt/Không đạt)
    for (const name in rs) {
        const val = rs[name];
        const r = document.querySelector(`.audit-panel input[type=radio][name="${name}"][value="${val}"]`);
        if (r) {
            r.checked = true;
            console.log(`✅ Đã khôi phục result: ${name} = ${val}`);
        }
    }

    // 3) Khôi phục các ô nhập Ghi chú nhỏ (Text inputs)
    document.querySelectorAll(".audit-panel input[type=text][id^='note_']").forEach(t => {
        const baseKey = t.id.replace("note_", "");
        const noteKey = baseKey + "_note";
        if (ck[noteKey]) {
            t.value = ck[noteKey];
            console.log(`✅ Đã khôi phục ghi chú: ${noteKey} = ${ck[noteKey]}`);
        }
    });

    // 4) Khôi phục các ô nhập thời gian (Time inputs)
    document.querySelectorAll(".audit-panel input[type=time]").forEach(t => {
        if (t.name && ck[t.name]) {
            t.value = ck[t.name];
            console.log(`✅ Đã khôi phục thời gian: ${t.name} = ${ck[t.name]}`);
        }
    });

    // 5) Khôi phục ô Ghi chú lỗi lớn (Textarea errorNote)
    if (auditState.notes && auditState.notes.error_description) {
        const errorTextArea = document.getElementById('errorNote');
        if (errorTextArea) {
            errorTextArea.value = auditState.notes.error_description;
            console.log("📝 Đã load ghi chú lỗi:", auditState.notes.error_description);
        }
    }

    // 6) Khôi phục Manual Flags (hiển thị lại các flag đã chọn)
    if (auditState.manual_flags && auditState.manual_flags.length > 0) {
        console.log("🏷️ Manual flags cần khôi phục:", auditState.manual_flags);
        // Các flag đã được lưu trong segments, không cần xử lý thêm
    }

    // 7) Khôi phục các Segment trên Timeline
    if (EXISTING.segments && Array.isArray(EXISTING.segments)) {
        segments = EXISTING.segments;
        console.log(`📊 Đã khôi phục ${segments.length} segments`);
        updateTimelineFromSegments(segments);
    }

    // 8) Force render lại UI
    render();
    
    console.log("✅ Hoàn tất khôi phục dữ liệu!");
}

applyAuditToUI();
render();

const auditPanel = document.querySelector(".audit-panel");
if(auditPanel){
  auditPanel.addEventListener("change", updateAuditState);
  auditPanel.addEventListener("input", updateAuditState);
}

// ============================
// TIMELINE VISUAL
// ============================
let timelineSegments = [];

// Màu sắc cho các loại hành động
const actionColors = {
  'nuoc': '#60a5fa',
  'rua': '#60a5fa',
  'xaphong': '#fbbf24',
  'mong': '#34d399',
  'chamong': '#34d399',
  'longtay': '#a78bfa',
  'mutay': '#a78bfa',
  'kengon': '#a78bfa',
  'ngoncai': '#a78bfa',
  'daungon': '#a78bfa',
  'khuuyu': '#f472b6',
  'nguyentac': '#94a3b8',
  'error': '#f87171',
  'default': '#94a3b8'
};

// Nhãn hiển thị cho các loại hành động
const actionLabels = {
  'nuoc': 'Nước/Rửa trôi',
  'rua': 'Nước/Rửa trôi',
  'xaphong': 'Lấy xà phòng',
  'mong': 'Chà móng',
  'chamong': 'Chà móng',
  'longtay': 'Chà lòng tay',
  'mutay': 'Chà mu tay',
  'kengon': 'Chà kẽ ngón',
  'ngoncai': 'Chà ngón cái',
  'daungon': 'Chà đầu ngón',
  'khuuyu': 'Chà khuỷu tay',
  'nguyentac': 'Nguyên tắc',
  'error': 'Cảnh báo lỗi'
};

// Tạo timeline từ segments (nếu có)
function initTimeline() {
  const track = document.getElementById('timelineTrack');
  const markersContainer = document.getElementById('timeMarkers');
  const durationEl = document.getElementById('totalDuration');
  
  if (!track) {
    console.error("❌ Không tìm thấy timelineTrack");
    return;
  }
  
  const video = document.getElementById('v');
  let duration = 180;
  
  if (video && video.duration && video.duration > 0) {
    duration = video.duration;
  }
  
  const minutes = Math.floor(duration / 60);
  const seconds = Math.floor(duration % 60);
  durationEl.textContent = `${minutes}:${seconds.toString().padStart(2, '0')}`;
  
  // Nếu có segments từ EXISTING, dùng luôn
  if (segments && segments.length > 0) {
    timelineSegments = segments.map(seg => ({
      start: seg.start,
      end: seg.end,
      type: getActionTypeFromStep(seg.step),
      label: getActionLabelFromStep(seg.step),
      step: seg.step
    }));
  } else {
    createSampleSegments(duration);
  }
  
  renderTimeline(track, markersContainer, duration);
  
  if (video) {
    video.addEventListener('timeupdate', function() {
      const current = video.currentTime || 0;
      const minutes = Math.floor(current / 60);
      const seconds = Math.floor(current % 60);
      document.getElementById('currentTime').textContent = 
        `${minutes}:${seconds.toString().padStart(2, '0')}`;
    });
  }
}

// Tạo segments mẫu
function createSampleSegments(duration) {
  const stepCount = SUMMARY_INFO?.step_counts || 8;
  const washType = SUMMARY_INFO?.wash_type || 'Thuong_quy';
  
  timelineSegments = [];
  
  const segmentCount = Math.min(8, Math.max(3, Math.floor(stepCount / 2)));
  const segmentDuration = duration / (segmentCount + 2);
  
  timelineSegments.push({
    start: 0,
    end: segmentDuration,
    type: 'nuoc',
    label: 'Nước/Rửa trôi'
  });
  
  timelineSegments.push({
    start: segmentDuration,
    end: segmentDuration * 2,
    type: 'xaphong',
    label: 'Lấy xà phòng'
  });
  
  const actionTypes = ['longtay', 'mutay', 'kengon', 'ngoncai', 'daungon'];
  for (let i = 0; i < segmentCount; i++) {
    const start = segmentDuration * (2 + i);
    const end = segmentDuration * (3 + i);
    if (end <= duration) {
      timelineSegments.push({
        start: start,
        end: end,
        type: actionTypes[i % actionTypes.length],
        label: actionLabels[actionTypes[i % actionTypes.length]]
      });
    }
  }
  
  const lastStart = duration - segmentDuration;
  if (lastStart > 0) {
    timelineSegments.push({
      start: lastStart,
      end: duration,
      type: 'nuoc',
      label: 'Rửa trôi'
    });
  }
  
  if (washType === 'Khong_rua_tay') {
    timelineSegments.push({
      start: duration * 0.3,
      end: duration * 0.4,
      type: 'error',
      label: 'Thiếu bước'
    });
  }
}

// Vẽ timeline
function renderTimeline(track, markersContainer, duration) {
  if (!track) return;
  
  track.innerHTML = '';
  markersContainer.innerHTML = '';
  
  timelineSegments.sort((a, b) => a.start - b.start);
  
  timelineSegments.forEach(seg => {
    const startPercent = (seg.start / duration) * 100;
    const widthPercent = ((seg.end - seg.start) / duration) * 100;
    
    const segment = document.createElement('div');
    segment.className = 'timeline-segment';
    segment.style.left = startPercent + '%';
    segment.style.width = widthPercent + '%';
    segment.style.background = actionColors[seg.type] || actionColors.default;
    
    const label = document.createElement('span');
    label.className = 'segment-label';
    label.textContent = seg.label || seg.type;
    segment.appendChild(label);
    
    track.appendChild(segment);
  });
  
  const markerTimes = [0, 30, 60, 90, 120, 150, 180];
  markerTimes.forEach(time => {
    if (time <= duration) {
      const percent = (time / duration) * 100;
      const marker = document.createElement('div');
      marker.className = 'timeline-marker';
      marker.style.left = percent + '%';
      
      const minutes = Math.floor(time / 60);
      const seconds = Math.floor(time % 60);
      marker.textContent = `${minutes}:${seconds.toString().padStart(2, '0')}`;
      
      const line = document.createElement('div');
      line.className = 'timeline-marker-line';
      marker.appendChild(line);
      
      markersContainer.appendChild(marker);
    }
  });
}

// Cập nhật timeline khi có segments mới
function updateTimelineFromSegments(newSegments) {
  console.log("🔄 Cập nhật timeline từ segments:", newSegments);
  
  if (newSegments && newSegments.length > 0) {
    timelineSegments = newSegments.map(seg => ({
      start: seg.start,
      end: seg.end,
      type: getActionTypeFromStep(seg.step),
      label: getActionLabelFromStep(seg.step),
      step: seg.step
    }));
    
    console.log("📊 Timeline segments sau khi chuyển:", timelineSegments);
    
    const video = document.getElementById('v');
    const duration = video?.duration || 180;
    const track = document.getElementById('timelineTrack');
    const markers = document.getElementById('timeMarkers');
    
    if (track && markers) {
      renderTimeline(track, markers, duration);
    }
  }
}

// Khởi tạo timeline khi trang load
document.addEventListener('DOMContentLoaded', function() {
  const video = document.getElementById('v');
  if (video) {
    if (video.readyState >= 1) {
      initTimeline();
    } else {
      video.addEventListener('loadedmetadata', initTimeline);
    }
  } else {
    initTimeline();
  }
  // THÊM DÒNG NÀY
  if (typeof loadErrorNote === 'function') {
    loadErrorNote();
  }
});

function saveAudit(){
    // Kết thúc step đang active nếu có
    if(activeStep !== null){
        segments.push({ step: activeStep, start: activeStart, end: v.currentTime || 0 });
        activeStep = null;
        activeStart = 0;
        document.querySelectorAll(".step-btn").forEach(b => b.classList.remove("active"));
    }

    // Lưu ghi chú từ textarea vào auditState
    const noteText = document.getElementById('errorNote').value;
    if (!auditState.notes) auditState.notes = {};
    auditState.notes.error_description = noteText;
    auditState.notes.last_updated = new Date().toISOString();
    
    // Đảm bảo checklist và result được cập nhật mới nhất
    updateAuditState();

    console.log("💾 Đang lưu audit với dữ liệu:", {
        segments: segments.length,
        checklist: Object.keys(auditState.checklist).length,
        result: auditState.result,
        notes: auditState.notes
    });

    fetch("/audit/save",{
        method:"POST",
        headers:{ "Content-Type":"application/json" },
        body: JSON.stringify({
            cam: CAM,
            file: FILE,
            mode: MODE,
            segments: segments,
            audit: auditState
        })
    })
    .then(r => r.json())
    .then(res => {
        if(res.status !== "ok"){
            alert("❌ Lưu thất bại");
            return;
        }
        alert("✅ Đã lưu audit thành công!");
        console.log("✅ Save thành công!");
    })
    .catch(err => {
        console.error("❌ Lỗi save:", err);
        alert("❌ Lỗi kết nối khi lưu!");
    });
}

// Khởi tạo timeline và load dữ liệu khi trang load
document.addEventListener('DOMContentLoaded', function() {
    const video = document.getElementById('v');
    if (video) {
        if (video.readyState >= 1) {
            initTimeline();
            // Load dữ liệu audit sau khi timeline init
            setTimeout(() => {
                applyAuditToUI();
                loadErrorNote();
            }, 100);
        } else {
            video.addEventListener('loadedmetadata', function() {
                initTimeline();
                // Load dữ liệu audit sau khi video ready
                setTimeout(() => {
                    applyAuditToUI();
                    loadErrorNote();
                }, 100);
            });
        }
    } else {
        initTimeline();
        applyAuditToUI();
        loadErrorNote();
    }
});

// Hàm load ghi chú lỗi từ auditState
function loadErrorNote() {
    if (auditState.notes && auditState.notes.error_description) {
        const errorNote = document.getElementById('errorNote');
        if (errorNote) {
            errorNote.value = auditState.notes.error_description;
            console.log("📝 Đã load ghi chú lỗi:", auditState.notes.error_description);
        }
    } else {
        const errorNote = document.getElementById('errorNote');
        if (errorNote) errorNote.value = '';
    }
}

function deleteAudit(){
    if(!confirm("⚠️ XÓA TOÀN BỘ AUDIT & NHÃN?\n\nKhông thể hoàn tác!")) return;

    fetch("/audit/delete",{
        method:"POST",
        headers:{ "Content-Type":"application/json" },
        body: JSON.stringify({ cam: CAM, file: FILE })
    })
    .then(r => r.json())
    .then(res => {
        if(res.status !== "ok"){
            alert("❌ Xóa audit thất bại");
            return;
        }
        segments = [];
        auditState = { checklist: {}, result: {}, manual_flags: [], notes: {} };
        activeStep = null;
        activeStart = 0;
        document.querySelectorAll(".step-btn").forEach(b => b.classList.remove("active"));
        
        // Xóa nội dung textarea
        const errorNote = document.getElementById('errorNote');
        if (errorNote) errorNote.value = '';
        
        // Reset tất cả radio và input trong audit panel
        document.querySelectorAll(".audit-panel input[type=radio]").forEach(r => r.checked = false);
        document.querySelectorAll(".audit-panel input[type=text]").forEach(t => t.value = '');
        document.querySelectorAll(".audit-panel input[type=time]").forEach(t => t.value = '');
        
        // Cập nhật timeline
        updateTimelineFromSegments([]);
        render();
        alert("🗑 Đã xóa audit");
    })
    .catch(err => {
        console.error("❌ Lỗi xóa:", err);
        alert("❌ Lỗi kết nối khi xóa!");
    });
}

// ============================
// SAVE ERROR NOTE (THÊM VÀO ĐÂY)
// ============================
function saveErrorNote() {
    const noteText = document.getElementById('errorNote').value;
    if (!noteText.trim()) {
        alert("⚠️ Vui lòng nhập nội dung ghi chú trước khi lưu!");
        return;
    }
    
    // Lưu vào auditState
    if (!auditState.notes) auditState.notes = {};
    auditState.notes.error_description = noteText;
    auditState.notes.last_updated = new Date().toISOString();
    
    console.log("💾 Lưu ghi chú lỗi:", noteText);
    
    // Tự động lưu audit sau khi thêm ghi chú
    saveAudit();
}

// ============================
// DOWNLOAD VIDEO (THÊM VÀO ĐÂY)
// ============================
function downloadVideo() {
    const videoUrl = document.querySelector('video source').src;
    if (!videoUrl) {
        alert("❌ Không tìm thấy video để tải!");
        return;
    }
    
    // Lấy tên file từ biến FILE
    let fileName = FILE;
    if (!fileName.endsWith('.mp4')) fileName += '.mp4';
    
    // Tạo link tải
    const a = document.createElement('a');
    a.href = videoUrl;
    a.download = fileName;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    
    console.log(`📥 Đang tải video: ${fileName}`);
}

// ============================
// LOAD ERROR NOTE FROM EXISTING (THÊM VÀO ĐÂY)
// ============================
function loadErrorNote() {
    if (auditState.notes && auditState.notes.error_description) {
        document.getElementById('errorNote').value = auditState.notes.error_description;
    } else {
        document.getElementById('errorNote').value = '';
    }
}

function render(){
  if(!log) return;
  log.innerHTML =
    `<b>SEGMENTS</b>\n` + JSON.stringify(segments, null, 2) +
    `\n\n<b>AUDIT</b>\n` + JSON.stringify(auditState, null, 2);
}

render();
</script>


</body>
</html>
"""

AUDIT_TABLE_HTML = r"""
<!-- ===== AUDIT PANEL ===== -->
<div class="audit-panel">
  <table class="audit-table" style="width:100%; border-collapse:collapse; font-size:13px;">
    <tr class="audit-title">
      <td colspan="6" style="font-weight:bold; padding:8px; background:#e3ecff;">
        NGUYÊN TẮC TRƯỚC KHI VST NGOẠI KHOA
      </td>
    </tr>

    <tr>
      <th style="border:1px solid #ddd;padding:6px;">STT</th>
      <th style="border:1px solid #ddd;padding:6px;">Hạng mục</th>
      <th style="border:1px solid #ddd;padding:6px;">C</th>
      <th style="border:1px solid #ddd;padding:6px;">K</th>
      <th style="border:1px solid #ddd;padding:6px;">KAD</th>
      <th style="border:1px solid #ddd;padding:6px;">Ghi chú</th>

    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">1</td>
      <td style="border:1px solid #ddd;padding:6px;">Cắt ngắn móng tay, tháo đồ trang sức</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_p_1" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_p_1" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_p_1" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_p_1" style="width:98%"></td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">2</td>
      <td style="border:1px solid #ddd;padding:6px;">Mặc quần áo khu PT, đội mũ, khẩu trang</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_p_2" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_p_2" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_p_2" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_p_2" style="width:98%"></td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">3</td>
      <td style="border:1px solid #ddd;padding:6px;">Vén tay áo lên quá nếp khuỷu tay ≈ 8cm</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_p_3" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_p_3" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_p_3" value="kad"></td>

      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_p_3" style="width:98%"></td>
    </tr>

    <!-- ===== QUY TRÌNH ===== -->
    <tr>
      <td colspan="7" style="border:1px solid #ddd;padding:8px;background:#f7f9ff;">
        <b>Đánh kẽ móng tay</b>
        (Từ <input type="time" name="nails_from"> đến <input type="time" name="nails_to">)
      </td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">1</td>
      <td style="border:1px solid #ddd;padding:6px;">Làm ướt hai bàn tay</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_nails_1" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_nails_1" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_nails_1" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_nails_1" style="width:98%"></td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">2</td>
      <td style="border:1px solid #ddd;padding:6px;">Lấy xà phòng cho vào bàn chải</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_nails_2" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_nails_2" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_nails_2" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_nails_2" style="width:98%"></td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">3</td>
      <td style="border:1px solid #ddd;padding:6px;">Chà sạch kẽ móng tay (30 giây)</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_nails_3" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_nails_3" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_nails_3" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_nails_3" style="width:98%"></td>
    </tr>


    <tr>
      <td style="border:1px solid #ddd;padding:6px;">4</td>
      <td style="border:1px solid #ddd;padding:6px;">Rửa sạch tay dưới vòi nước</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_nails_4" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_nails_4" value="k"></td>

      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_nails_4" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_nails_4" style="width:98%"></td>
    </tr>

    <!-- ===== LẦN 1 ===== -->
    <tr class="audit-title">
      <td colspan="7" style="font-weight:bold; padding:8px; background:#e3ecff;">
        RỬA TAY KHỬ KHUẨN LẦN 1
        (Từ <input type="time" name="wash1_from"> đến <input type="time" name="wash1_to">)

      </td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">5</td>
      <td style="border:1px solid #ddd;padding:6px;">Lấy 3–5ml xà phòng khử khuẩn cho vào lòng bàn tay</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_5" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_5" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_5" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_w1_5" style="width:98%"></td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">6</td>
      <td style="border:1px solid #ddd;padding:6px;">Chà bàn tay theo quy trình thường quy</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_6" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_6" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_6" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_w1_6" style="width:98%"></td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">7</td>
      <td style="border:1px solid #ddd;padding:6px;">Chà tay tới cổ tay, cẳng tay</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_7" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_7" value="k"></td>

      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_7" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_w1_7" style="width:98%"></td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">8</td>
      <td style="border:1px solid #ddd;padding:6px;">Tráng tay dưới vòi nước</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_8" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_8" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_8" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_w1_8" style="width:98%"></td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">9</td>
      <td style="border:1px solid #ddd;padding:6px;">Thời gian ≥ 1 phút 30 giây</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_9" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_9" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w1_9" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_w1_9" style="width:98%"></td>
    </tr>

    <!-- ===== LẦN 2 ===== -->
    <tr class="audit-title">
      <td colspan="7" style="font-weight:bold; padding:8px; background:#e3ecff;">
        RỬA TAY KHỬ KHUẨN LẦN 2
        (Từ <input type="time" name="wash2_from"> đến <input type="time" name="wash2_to">)
      </td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">10</td>
      <td style="border:1px solid #ddd;padding:6px;">Lấy xà phòng</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_10" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_10" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_10" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_w2_10" style="width:98%"></td>
    </tr>


    <tr>
      <td style="border:1px solid #ddd;padding:6px;">11</td>
      <td style="border:1px solid #ddd;padding:6px;">Chà tay theo quy trình</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_11" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_11" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_11" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_w2_11" style="width:98%"></td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">12</td>
      <td style="border:1px solid #ddd;padding:6px;">Chà tới khuỷu tay</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_12" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_12" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_12" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_w2_12" style="width:98%"></td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">13</td>
      <td style="border:1px solid #ddd;padding:6px;">Tráng sạch tay</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_13" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_13" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_13" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_w2_13" style="width:98%"></td>
    </tr>

    <tr>
      <td style="border:1px solid #ddd;padding:6px;">14</td>
      <td style="border:1px solid #ddd;padding:6px;">Thời gian ≥ 1 phút 30 giây</td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_14" value="c"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_14" value="k"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="radio" name="chk_w2_14" value="kad"></td>
      <td style="border:1px solid #ddd;padding:6px;"><input type="text" id="note_chk_w2_14" style="width:98%"></td>
    </tr>

    <!-- ===== KẾT QUẢ ===== -->
    <tr class="audit-title">
      <td colspan="7" style="font-weight:bold; padding:8px; background:#e3ecff;">
        KẾT QUẢ
      </td>
    </tr>

    <tr>
      <td colspan="2" style="border:1px solid #ddd;padding:8px;"><b>Nguyên tắc</b></td>
      <td colspan="5" style="border:1px solid #ddd;padding:8px;">
        <label><input type="radio" name="result_principle" value="dat"> Đạt</label>
        &nbsp;&nbsp;
        <label><input type="radio" name="result_principle" value="khong_dat"> Không đạt</label>
      </td>
    </tr>

    <tr>
      <td colspan="2" style="border:1px solid #ddd;padding:8px;"><b>Quy trình</b></td>
      <td colspan="5" style="border:1px solid #ddd;padding:8px;">
        <label><input type="radio" name="result_process" value="dat"> Đạt</label>
        &nbsp;&nbsp;
        <label><input type="radio" name="result_process" value="khong_dat"> Không đạt</label>
      </td>

    </tr>

    <tr>
      <td colspan="2" style="border:1px solid #ddd;padding:8px;"><b>ĐÁNH GIÁ</b></td>
      <td colspan="5" style="border:1px solid #ddd;padding:8px;">
        <label><input type="radio" name="result_final" value="dat"> <b>ĐẠT</b></label>
        &nbsp;&nbsp;
        <label><input type="radio" name="result_final" value="khong_dat"> <b>KHÔNG ĐẠT</b></label>
      </td>
    </tr>

    <tr>
      <td colspan="7" style="text-align:center;padding:12px;border:1px solid #ddd;">
        <button type="button" onclick="saveAudit()"

                style="padding:10px 18px;font-size:15px;background:#1e5ad7;color:white;border:none;border-radius:6px;cursor:pointer;">
          💾 LƯU KẾT QUẢ & HOÀN TẤT
        </button>
      </td>
    </tr>
  </table>
</div>
"""
#==============================================#
@app.route("/watch")
def watch():
    file = request.args.get("file")
    if not file:
        return "❌ Thiếu tên file<br><a href='/summary'>⬅ Quay lại</a>"

    if not file.endswith(".mp4"):
        file += ".mp4"

    def find_in_dated(root_dir: str, target: str):
        if not os.path.exists(root_dir):
            return None
        for d in sorted(os.listdir(root_dir), reverse=True):
            dd = os.path.join(root_dir, d)
            if not os.path.isdir(dd):
                continue
            cand = os.path.join(dd, target)
            if os.path.exists(cand):
                return cand
        return None

    date_from_name = parse_date_from_filename(file)
    cam_name = parse_cam_from_filename(file)
    overlay_name = file.replace(".mp4", "_overlay.mp4")

    overlay_path = os.path.join(EVENT_DIR, cam_name, date_from_name, overlay_name)
    session_path = os.path.join(SEG_DIR, cam_name, date_from_name, file)

    if not os.path.exists(overlay_path):
        found = find_in_dated(os.path.join(EVENT_DIR, cam_name), overlay_name)
        if found: overlay_path = found

    if not os.path.exists(session_path):
        found = find_in_dated(os.path.join(SEG_DIR, cam_name), file)
        if found: session_path = found

    mode = "overlay"
    abs_path = overlay_path
    if not os.path.exists(abs_path):
        mode = "raw"
        abs_path = session_path

    if not os.path.exists(abs_path):
        overlay_path = overlay_path.replace("\\", "/")
        session_path = session_path.replace("\\", "/")
        return f"""
        ❌ Không tìm thấy video<br>
        Tìm: <b>{overlay_path}</b><br>hoặc<br><b>{session_path}</b><br>
        <a href='/summary?date={date_from_name}'>⬅ Quay lại</a>
        """

    abs_path = abs_path.replace("\\", "/")
    encoded = quote(abs_path)

    # LOAD SUMMARY INFO
    summary_info = {}
    timeline_html = ""

    try:
        base_name = os.path.splitext(file)[0]
        summary_candidates = [
            os.path.join(SEG_DIR, cam_name, date_from_name, base_name + ".summary.json"),
            abs_path + ".summary.json",
            session_path + ".summary.json",
            os.path.join(EVENT_DIR, cam_name, date_from_name, base_name + ".summary.json")
        ]

        found_summary = None
        for sp in summary_candidates:
            if os.path.exists(sp):
                try:
                    with open(sp, "r", encoding="utf-8") as f:
                        summary_info = json.load(f)
                        found_summary = sp
                        break
                except: continue

        if found_summary:
            wash_type = summary_info.get("wash_type", "Không xác định")
            active_sec = summary_info.get("active_sec", 0)
            step_counts = summary_info.get("step_counts", 0)
            avg_far = summary_info.get("avg_far", 0)
            above_ratio = summary_info.get("above_ratio", 0)
            motion_v = summary_info.get("motion_v", 0)
            hand_contact = summary_info.get("hand_contact_ratio", 0)
            
            # --- LẤY CÁC THÔNG SỐ CŨ ---
            water_time = summary_info.get("water_time", 0)
            actual_fps = summary_info.get("actual_fps", 0)
            brush_detected = summary_info.get("brush_detected", False)
            
            # === THÊM 3 DÒNG NÀY ĐỂ LẤY CÁC BIẾN MỚI ===
            jewelry_detected = summary_info.get("jewelry_detected", [])
            foreign_object = summary_info.get("foreign_object", None)
            watch_detected = summary_info.get("watch_detected", False)

            # --- TÍNH TOÁN ĐIỂM THEO TRỌNG SỐ LUẬN VĂN ---
            s_time = min(100, (active_sec / 120.0) * 100)
            s_step = min(100, (step_counts / 7.0) * 100)
            s_motion = min(100, (motion_v / 0.5) * 100)
            s_pose = above_ratio * 100
            final_score = (s_time * 0.40) + (s_step * 0.25) + (s_motion * 0.20) + (s_pose * 0.15)

            color_map = {"Ngoai_khoa": "#4caf50", "Thuong_quy": "#2196f3"}
            color = color_map.get(wash_type, "#ff9800")
            percent = min(100, (active_sec / 180) * 100)

            # === SỬA PHẦN HIỂN THỊ ĐỂ THÊM CÁC BIẾN MỚI ===
            jewelry_text = ""
            if jewelry_detected:
                jewelry_types = [j.get('type', 'unknown') for j in jewelry_detected]
                jewelry_text = f", Trang sức: {', '.join(jewelry_types)}"
            
            foreign_text = "Có" if foreign_object else "Không"
            watch_text = "Có" if watch_detected else "Không"

            timeline_html = f"""
            <div style="margin-bottom:15px; padding:15px; background:{color}15; border-left:5px solid {color}; border-radius:8px;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                    <div>
                        <span style="font-weight:bold; font-size:18px; color:#ffffff;">🎯 ĐIỂM HỆ THỐNG: <span style="color:{color}; font-size:22px;">{final_score:.1f}/100</span></span>
                        <div style="margin-top:5px;">
                            <span style="padding:3px 10px; background:{color}; color:white; border-radius:15px; font-size:12px; font-weight:bold; text-transform:uppercase;">
                                {wash_type}
                            </span>
                        </div>
                    </div>
                    <div>
                        <button onclick="toggleTimelineDetails()" style="padding:6px 15px; background:#e3ecff; border:none; border-radius:6px; cursor:pointer; color:#000000; font-weight:bold;">
                            🔍 Xem bảng điểm chi tiết
                        </button>
                    </div>
                </div>
                
                <div id="timelineDetails" style="margin-top:15px; display:none; border-top:1px solid #555; padding-top:15px;">
                    <table style="width:100%; border-collapse:collapse; font-size:14px; color:#ffffff; background:#222; border-radius:8px; overflow:hidden;">
                        <tr style="border-bottom:1px solid #444;">
                            <td style="padding:10px; background:#333; width:25%;"><b>⏱ Thời gian (40%):</b></td>
                            <td style="padding:10px; color:#00eaff;">{active_sec:.1f}s ({s_time:.1f}đ)</td>
                            <td style="padding:10px; background:#333; width:25%;"><b>🦶 Số bước (25%):</b></td>
                            <td style="padding:10px; color:#00eaff;">{step_counts} bước ({s_step:.1f}đ)</td>
                        </tr>
                        <tr style="border-bottom:1px solid #444;">
                            <td style="padding:10px; background:#333;"><b>📊 Chuyển động (20%):</b></td>
                            <td style="padding:10px; color:#00eaff;">{motion_v:.2f} ({s_motion:.1f}đ)</td>
                            <td style="padding:10px; background:#333;"><b>🦾 Tư thế tay (15%):</b></td>
                            <td style="padding:10px; color:#00eaff;">{above_ratio:.1%} ({s_pose:.1f}đ)</td>
                        </tr>
                        <tr style="border-bottom:1px solid #444;">
                            <td style="padding:10px; background:#333;"><b>💧 Thời gian nước:</b></td>
                            <td style="padding:10px; color:#2ecc71;">{water_time:.1f} giây</td>
                            <td style="padding:10px; background:#333;"><b>🪥 Bàn chải:</b></td>
                            <td style="padding:10px; color:#2ecc71;">{'✅ Có' if brush_detected else '❌ Không'}</td>
                        </tr>
                        <!-- === THÊM 2 DÒNG MỚI CHO ĐỒNG HỒ VÀ VẬT LẠ === -->
                        <tr style="border-bottom:1px solid #444;">
                            <td style="padding:10px; background:#333;"><b>⌚ Đồng hồ:</b></td>
                            <td style="padding:10px; color:#f39c12;">{'✅ Có' if watch_detected else '❌ Không'}</td>
                            <td style="padding:10px; background:#333;"><b>📦 Vật lạ:</b></td>
                            <td style="padding:10px; color:#f39c12;">{foreign_text}</td>
                        </tr>
                        <!-- === THÊM DÒNG CHO TRANG SỨC NẾU CÓ === -->
                        {f'''
                        <tr style="border-bottom:1px solid #444;">
                            <td style="padding:10px; background:#333;"><b>💍 Trang sức:</b></td>
                            <td colspan="3" style="padding:10px; color:#e74c3c;">{jewelry_text}</td>

                        </tr>
                        ''' if jewelry_detected else ''}
                        <tr>
                            <td style="padding:10px; background:#1a1a1a;"><b>📏 Chỉ số FAR:</b></td>
                            <td style="padding:10px;">{avg_far:.3f}</td>

                            <td style="padding:10px; background:#1a1a1a;"><b>🤝 Tiếp xúc tay:</b></td>
                            <td style="padding:10px;">{hand_contact:.1%}</td>
                        </tr>
                        <tr>
                            <td style="padding:10px; background:#1a1a1a;"><b>📹 FPS Thực tế:</b></td>
                            <td colspan="3" style="padding:10px; color:#888;">{actual_fps:.2f} frames/sec (Auto-Sync)</td>
                        </tr>
                    </table>
                    
                    <div style="margin-top:15px;">
                        <div style="font-weight:bold; margin-bottom:8px; color:#ffffff; font-size:13px;">📈 TIẾN TRÌNH THỰC HIỆN:</div>
                        <div style="position:relative; height:30px; background:#111; border-radius:15px; overflow:hidden; border:1px solid #444;">
                            <div style="position:absolute; left:0; top:0; height:100%; width:{percent}%; background:linear-gradient(90deg, {color}88, {color}); transition: width 1s;"></div>
                            <div style="position:absolute; left:0; top:0; height:100%; width:100%; display:flex; align-items:center; justify-content:center; color:#ffffff; font-weight:bold; font-size:12px; text-shadow: 1px 1px 2px #000;">
                                {active_sec:.0f}s / 180s chuẩn
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <script>
            function toggleTimelineDetails() {{
                var details = document.getElementById('timelineDetails');
                details.style.display = (details.style.display === 'none') ? 'block' : 'none';
            }}
            </script>
            """
        else:
            timeline_html = "<div style='background:yellow; padding:10px; border:2px solid orange;'>⚠️ KHÔNG CÓ DỮ LIỆU SUMMARY</div>"

    except Exception as e:
        print("⚠️ LOAD SUMMARY JSON FAILED:", e)
        timeline_html = f"<div style='background:red; color:white; padding:10px;'>❌ LỖI: {str(e)}</div>"

    # LOAD AUDIT JSON
    cam = parse_cam_from_filename(file)
    # Trong route /watch, sửa phần load audit JSON:
    main_path, prev_path = audit_paths(cam, file)
    existing = {}
    if os.path.exists(main_path):
        try:
            with open(main_path, "r", encoding="utf-8") as f:
                existing = json.load(f) or {}
                print(f"✅ Loaded audit data for {file}: {len(existing.get('segments', []))} segments, {len(existing.get('audit', {}).get('checklist', {}))} checklist items")
        except Exception as e:
            print(f"⚠️ Error loading audit JSON: {e}")
            existing = {}

    short_title = f"{mode.upper()} | {file}"

    return render_template_string(
        WATCH_AUDIT_HTML,
        title=f"SMART AUDIT – {short_title}",
        short_title=short_title,
        encoded=encoded,
        file=file,
        mode=mode,
        back_date=date_from_name,
        cam=cam_name,  # Đảm bảo biến này được truyền vào HTML
        existing_json=json.dumps(existing, ensure_ascii=False),
        summary_json=json.dumps(summary_info, ensure_ascii=False),
        timeline_html=timeline_html,
        audit_table=AUDIT_TABLE_HTML
    )
# ==============================
# AUDIT ROUTES
# ==============================
AUDIT_LABEL_DIR = os.path.join(BASE_DIR, "audit_labels")
os.makedirs(AUDIT_LABEL_DIR, exist_ok=True)
#==============================================#
def audit_dir_for_cam(cam: str):
    cam = cam or "cam1"
    cam = re.sub(r"[^a-zA-Z0-9_\-]", "_", cam)
    p = os.path.join(AUDIT_LABEL_DIR, cam)
    os.makedirs(p, exist_ok=True)
    return p

def audit_paths(cam: str, video: str):
    cam = cam or parse_cam_from_filename(video)
    out_dir = audit_dir_for_cam(cam)
    name = os.path.splitext(video)[0]
    main_path = os.path.join(out_dir, f"{name}.json")
    prev_path = os.path.join(out_dir, f"{name}.prev.json")
    return main_path, prev_path
#==============================================#
@app.route("/audit/save", methods=["POST"])
def audit_save():
    data = request.get_json(force=True) or {}

    cam = data.get("cam") or "cam1"
    video = data.get("video") or data.get("file")
    if not video:
        return {"status": "error", "message": "missing video"}, 400

    segments = data.get("segments", [])
    audit = data.get("audit", {})

    main_path, backup_path = audit_paths(cam, video)

    if os.path.exists(main_path):
        shutil.copy(main_path, backup_path)

    with open(main_path, "w", encoding="utf-8") as f:
        json.dump({
            "cam": cam,
            "video": video,
            "segments": segments,
            "audit": audit,
            "updated_at": datetime.now().isoformat()
        }, f, ensure_ascii=False, indent=2)

    return {"status": "ok"}
#==============================================#
@app.route("/audit/delete", methods=["POST"])
def audit_delete():
    data = request.get_json(force=True) or {}
    cam = data.get("cam") or "cam1"
    video = data.get("video") or data.get("file")
    if not video:
        return {"status": "error", "message": "missing video"}, 400

    main_path, backup_path = audit_paths(cam, video)

    if os.path.exists(main_path):
        os.remove(main_path)
    if os.path.exists(backup_path):
        os.remove(backup_path)

    return {"status": "ok"}
#==============================================#
@app.route("/audit/undo", methods=["POST"])
def audit_undo():
    data = request.get_json(force=True) or {}
    cam = data.get("cam") or "cam1"
    video = data.get("video") or data.get("file")
    if not video:
        return {"status": "error", "message": "missing video"}, 400

    main_path, backup_path = audit_paths(cam, video)

    if not os.path.exists(backup_path):
        return {"status": "error", "message": "Không có bản trước"}, 400

    shutil.copy(backup_path, main_path)
    return {"status": "ok"}

@app.route("/audit/delete_video", methods=["POST"])
def audit_delete_video():
    data = request.get_json(force=True) or {}
    cam = data.get("cam") or "cam1"
    video = data.get("video") or data.get("file")
    if not video:
        return {"status": "error", "message": "missing video"}, 400

    removed = []

    video_path = os.path.join(VIDEO_ROOT, cam, video)
    if os.path.exists(video_path):
        os.remove(video_path)
        removed.append(video)

    main_path, backup_path = audit_paths(cam, video)

    if os.path.exists(main_path):
        os.remove(main_path)
        removed.append(os.path.basename(main_path))

    if os.path.exists(backup_path):
        os.remove(backup_path)
        removed.append(os.path.basename(backup_path))

    return {"status": "ok", "removed": removed}

# ==============================
# SUMMARY ROUTE
# ==============================
# Đưa ra ngoài để tất cả các route đều dùng được
def extract_wash_type(note):
    """Trích xuất loại rửa tay từ chuỗi ghi chú"""
    note = str(note)
    if "ĐẠT CHUẨN NGOẠI KHOA" in note:
        return "Ngoai_khoa"
    elif "ĐẠT CHUẨN THƯỜNG QUY" in note:
        return "Thuong_quy"
    elif "KHÔNG ĐẠT (Thiếu nước/Rửa khô)" in note or "KHÔNG ĐẠT (Sai quy trình/Sơ sài)" in note:
        return "Rua_tay_khong_dung_quy_trinh"
    elif "KHÔNG ĐẠT (Tiếp xúc ngắn)" in note:
        return "Tiep_xuc_bon_khong_rua_tay"
    elif "KHÔNG ĐẠT (Bỏ sót)" in note:
        return "Khong_rua_tay"
    return "Không xác định"
        
        
@app.route("/summary/latest_videos")
def latest_videos():
    """API trả về danh sách video mới nhất từ tất cả camera trong ngày và khung giờ chỉ định"""
    try:
        date_input = request.args.get("date")
        time_from = request.args.get("time_from", "00:00")
        time_to = request.args.get("time_to", "23:59")
        
        # Xử lý ngày tháng
        if date_input:
            if "-" in date_input:
                dt_obj = datetime.strptime(date_input, "%Y-%m-%d")
            else:
                dt_obj = datetime.strptime(date_input, "%Y%m%d")
            target_date = dt_obj.strftime("%Y%m%d")
        else:
            target_date = datetime.now().strftime("%Y%m%d")
        
        # Chuyển đổi time_from và time_to sang số phút để so sánh
        def time_to_minutes(time_str):
            h, m = map(int, time_str.split(':'))
            return h * 60 + m
        
        from_min = time_to_minutes(time_from)
        to_min = time_to_minutes(time_to)
        
        videos = []
        
        # Duyệt qua từng camera
        for cam_name in CAMERAS.keys():
            session_dir = os.path.join(SEG_DIR, cam_name, target_date)
            if not os.path.exists(session_dir):
                continue
            
            # Lấy tất cả file .mp4 trong thư mục của camera
            all_videos = []
            for f in os.listdir(session_dir):
                if f.endswith(".mp4") and not f.endswith("_clean.mp4"):
                    video_path = os.path.join(session_dir, f)
                    mod_time = os.path.getmtime(video_path)
                    
                    # Trích xuất thời gian từ tên file để lọc theo giờ
                    match = re.search(r"_(\d{8})_(\d{6})", f)
                    if match:
                        date_str, time_part = match.groups()
                        hour = int(time_part[:2])
                        minute = int(time_part[2:4])
                        video_minutes = hour * 60 + minute
                        
                        # Kiểm tra video có trong khung giờ không
                        if from_min <= video_minutes <= to_min:
                            all_videos.append({
                                'name': f,
                                'path': video_path,
                                'time': mod_time,
                                'cam': cam_name,
                                'hour': hour,
                                'minute': minute
                            })
                    else:
                        # Nếu không parse được, vẫn thêm vào
                        all_videos.append({
                            'name': f,
                            'path': video_path,
                            'time': mod_time,
                            'cam': cam_name
                        })
            
            # Sắp xếp theo thời gian mới nhất
            all_videos.sort(key=lambda x: x['time'], reverse=True)
            
            # Lấy 10 video mới nhất của mỗi camera (tăng lên 10 để có nhiều video hơn)
            for video in all_videos[:10]:
                # Đọc summary nếu có
                summary_path = video['path'].replace(".mp4", ".summary.json")
                summary_info = {}
                if os.path.exists(summary_path):
                    try:
                        with open(summary_path, "r", encoding="utf-8") as f:
                            summary_info = json.load(f)
                    except:
                        pass
                
                # Trích xuất thời gian từ tên file
                time_str = "Chưa xác định"
                match = re.search(r"_(\d{8})_(\d{6})", video['name'])
                if match:
                    date_str, time_part = match.groups()
                    dt_obj = datetime.strptime(f"{date_str}_{time_part}", "%Y%m%d_%H%M%S")
                    time_str = dt_obj.strftime("%H:%M:%S")
                
                videos.append({
                    'cam': video['cam'],
                    'filename': video['name'],
                    'time': time_str,
                    'timestamp': video['time'],
                    'wash_type': summary_info.get('wash_type', 'Chưa phân loại'),
                    'active_sec': summary_info.get('active_sec', 0),
                    'step_counts': summary_info.get('step_counts', 0)
                })
        
        # Sắp xếp tất cả video theo thời gian mới nhất
        videos.sort(key=lambda x: x['timestamp'], reverse=True)
        
        # Chỉ lấy 50 video mới nhất tổng thể (tăng lên 50)
        videos = videos[:50]
        
        return jsonify({
            'status': 'ok',
            'videos': videos,
            'total': len(videos),
            'date': target_date,
            'time_from': time_from,
            'time_to': time_to
        })
        
    except Exception as e:
        print(f"❌ Lỗi lấy danh sách video mới: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)}), 500
# ==============================  
@app.route("/video_thumb")
def get_video_thumbnail():
    cam = request.args.get("cam")
    filename = request.args.get("file")
    
    if not cam or not filename:
        return "Missing parameters", 400
    
    # Cách 1: Nếu thumbnail đã được tạo sẵn (file .jpg)
    # Giả sử cấu trúc thư mục: SEG_DIR/cam/YYYY-MM-DD/thumbnails/filename.jpg
    # Hoặc: SEG_DIR/cam/YYYY-MM-DD/filename.jpg
    
    # Parse date từ filename (ví dụ: video_20260324_151138_cam6_SID0004_PID2407.mp4)
    import re
    match = re.search(r'(\d{8})', filename)
    if match:
        date_str = match.group(1)
        # Format date: 20260324 -> 2026-03-24
        date_str_formatted = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
    else:
        # Nếu không parse được, thử lấy ngày hiện tại
        date_str_formatted = datetime.now().strftime("%Y-%m-%d")
    
    # Thử tìm file thumbnail
    img_name = filename.replace(".mp4", ".jpg")
    
    # Đường dẫn 1: thumbnail cùng thư mục với video
    img_path1 = os.path.join(SEG_DIR, cam, date_str_formatted, img_name)
    
    # Đường dẫn 2: thumbnail trong thư mục con thumbnails
    img_path2 = os.path.join(SEG_DIR, cam, date_str_formatted, "thumbnails", img_name)
    
    if os.path.exists(img_path1):
        return send_file(img_path1, mimetype='image/jpeg')
    elif os.path.exists(img_path2):
        return send_file(img_path2, mimetype='image/jpeg')
    else:
        # Nếu không có thumbnail, tạo thumbnail động từ video
        try:
            thumbnail_data = generate_thumbnail_from_video(cam, date_str_formatted, filename)
            if thumbnail_data:
                return send_file(
                    io.BytesIO(thumbnail_data),
                    mimetype='image/jpeg',
                    as_attachment=False,
                    download_name=f"{img_name}"
                )
        except Exception as e:
            print(f"Error generating thumbnail: {e}")
        
        # Fallback: trả về ảnh mặc định (placeholder)
        return send_file('static/default_thumb.jpg', mimetype='image/jpeg') if os.path.exists('static/default_thumb.jpg') else ("No thumb", 404)

def generate_thumbnail_from_video(cam, date_str, filename):
    """Tạo thumbnail từ video động"""
    
    
    
    
    video_path = os.path.join(SEG_DIR, cam, date_str, filename)
    
    if not os.path.exists(video_path):
        return None
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    # Đọc frame đầu tiên
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        return None
    
    # Chuyển đổi BGR sang RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)
    
    # Resize thumbnail
    img.thumbnail((320, 180), Image.Resampling.LANCZOS)
    
    # Lưu vào bytes buffer
    img_io = io.BytesIO()
    img.save(img_io, 'JPEG', quality=85)
    img_io.seek(0)
    
    return img_io.getvalue()
# ==============================        
@app.route("/summary")
def summary():
    cam_name = request.args.get("cam") or get_active_cam()
    date_input = request.args.get("date")
    filter_type = request.args.get("type", "menu")
    time_from = request.args.get("time_from", "00:00")
    time_to = request.args.get("time_to", "23:59")
    view_mode = request.args.get("view_mode", "camera")

    # Xử lý ngày tháng
    if date_input:
        try:
            if "-" in date_input:
                dt_obj = datetime.strptime(date_input, "%Y-%m-%d")
            else:
                dt_obj = datetime.strptime(date_input, "%Y%m%d")
            
            search_date = dt_obj.strftime("%d-%m-%Y")
            date_str = dt_obj.strftime("%Y%m%d")
            date_input_display = dt_obj.strftime("%Y-%m-%d")
        except Exception as e:
            print(f"⚠️ Lỗi parse ngày: {e}")
            now = datetime.now()
            search_date = now.strftime("%d-%m-%Y")
            date_str = now.strftime("%Y%m%d")
            date_input_display = now.strftime("%Y-%m-%d")
    else:
        now = datetime.now()
        search_date = now.strftime("%d-%m-%Y")
        date_str = now.strftime("%Y%m%d")
        date_input_display = now.strftime("%Y-%m-%d")

    # Nếu là chế độ xem video mới nhất từ tất cả camera
    if view_mode == "latest":
        return render_latest_videos_view(cam_name, date_input_display, time_from, time_to, date_str)

    # ===== PHẦN CODE CŨ CỦA BẠN BẮT ĐẦU TỪ ĐÂY =====
    # Đọc dữ liệu từ CSV
    csv_path = os.path.join(BASE_DIR, f"final_summary_{cam_name}_{date_str}.csv")
    rows_raw = []
    
    if os.path.exists(csv_path):
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader)
                for row in reader:
                    if row and len(row) >= 8:
                        rows_raw.append(row)
        except Exception as e:
            print(f"⚠️ Lỗi đọc CSV: {e}")

    # Lọc theo thời gian trong ngày
    rows_filtered = []
    for row in rows_raw:
        try:
            time_str = row[1].split()[0]
            hour_min = time_str[:5]
            if time_from <= hour_min <= time_to:
                rows_filtered.append(row)
        except:
            rows_filtered.append(row)

   

    # === XÁC ĐỊNH DỮ LIỆU HIỂN THỊ DỰA TRÊN filter_type ===
    if filter_type == "menu":
        display_rows = rows_filtered
        title_display = "CHỌN BỘ LỌC"
    elif filter_type == "all":
        display_rows = rows_filtered
        title_display = "TẤT CẢ CÁC LƯỢT SỬ DỤNG BỒN"
    elif filter_type == "vesinh":
        display_rows = [r for r in rows_filtered if extract_wash_type(r[6]) in ["Ngoai_khoa", "Thuong_quy", "Rua_tay_khong_dung_quy_trinh"]]
        title_display = "CÁC LƯỢT CÓ RỬA TAY"
    elif filter_type == "ngoai_khoa":
        display_rows = [r for r in rows_filtered if extract_wash_type(r[6]) == "Ngoai_khoa"]
        title_display = "RỬA TAY NGOẠI KHOA"
    elif filter_type == "thuong_quy":
        display_rows = [r for r in rows_filtered if extract_wash_type(r[6]) == "Thuong_quy"]
        title_display = "RỬA TAY THƯỜNG QUY"
    elif filter_type == "sai_quy_trinh":
        display_rows = [r for r in rows_filtered if extract_wash_type(r[6]) == "Rua_tay_khong_dung_quy_trinh"]
        title_display = "RỬA TAY SAI QUY TRÌNH"
    elif filter_type == "tiep_xuc_khong_rua":
        display_rows = [r for r in rows_filtered if extract_wash_type(r[6]) == "Tiep_xuc_bon_khong_rua_tay"]
        title_display = "TIẾP XÚC BỒN KHÔNG RỬA TAY"
    else:
        display_rows = []
        title_display = "KHÔNG CÓ DỮ LIỆU"

    # === TÍNH TOÁN THỐNG KÊ DỰA TRÊN display_rows ===
    # Trích xuất loại cho tất cả các dòng
    wash_types = [extract_wash_type(row[6]) for row in display_rows]
    
    total_bon = len(display_rows)
    n_ngoai_khoa = wash_types.count("Ngoai_khoa")
    n_thuong_quy = wash_types.count("Thuong_quy")
    n_sai_quy = wash_types.count("Rua_tay_khong_dung_quy_trinh")
    n_khong_rua = wash_types.count("Khong_rua_tay")
    n_tiep_xuc_khong_rua = wash_types.count("Tiep_xuc_bon_khong_rua_tay")
    n_tong_vesinh = n_ngoai_khoa + n_thuong_quy + n_sai_quy

    # Tính phần trăm cho biểu đồ
    if total_bon > 0:
        pie_percent = {
            'ngoai_khoa': round(n_ngoai_khoa / total_bon * 100, 1),
            'thuong_quy': round(n_thuong_quy / total_bon * 100, 1),
            'sai_quy_trinh': round(n_sai_quy / total_bon * 100, 1),
            'khong_rua_tay': round((n_khong_rua + n_tiep_xuc_khong_rua) / total_bon * 100, 1)
        }
    else:
        pie_percent = {'ngoai_khoa': 0, 'thuong_quy': 0, 'sai_quy_trinh': 0, 'khong_rua_tay': 0}

    # === TẠO HTML ===
    cam_options_html = "".join([
        f'<option value="{c}" {"selected" if c == cam_name else ""}>{c}</option>' 
        for c in sorted(CAMERAS.keys())
    ])
    
    base_query = f"cam={cam_name}&date={date_input_display}&time_from={time_from}&time_to={time_to}"

    # Bắt đầu tạo HTML - THÊM TAB CHUYỂN ĐỔI CHẾ ĐỘ XEM
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Báo cáo Giám sát Rửa tay - {cam_name}</title>
        <meta charset="utf-8">
        <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
        <style>
            body {{ background: #f0f2f5; font-family: 'Segoe UI', Tahoma, sans-serif; margin: 0; padding: 20px; }}
            .container {{ max-width: 1400px; margin: 0 auto; }}
            .nav-bar {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; flex-wrap: wrap; gap: 10px; }}
            .btn-home {{ background: #28a745; color: white; text-decoration: none; padding: 10px 20px; border-radius: 8px; font-weight: bold; }}
            .btn-home:hover {{ background: #218838; }}
            .btn-latest {{ background: #17a2b8; color: white; text-decoration: none; padding: 10px 20px; border-radius: 8px; font-weight: bold; }}
            .btn-latest:hover {{ background: #138496; }}
            form {{ border: 2px solid #1e5ad7; padding: 20px; border-radius: 12px; background: white; box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-bottom: 20px; }}
            .summary-box {{ padding: 20px; border: 1px solid #ddd; border-radius: 12px; background: #f8fbff; margin-bottom: 20px; }}
            .stat-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 15px; margin-top: 15px; }}
            .stat-card {{ text-align: center; background: white; padding: 15px; border: 2px solid #1e5ad7; border-radius: 8px; text-decoration: none; color: black; transition: 0.2s; display: block; }}
            .stat-card:hover {{ transform: translateY(-2px); box-shadow: 0 4px 8px rgba(0,0,0,0.1); }}
            .stat-card.active-filter {{ border-color: #ff9800; background: #fff3e0; }}
            .stat-number {{ font-size: 28px; font-weight: bold; color: #1e5ad7; }}
            table {{ width: 100%; border-collapse: collapse; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 4px 10px rgba(0,0,0,0.05); }}
            th {{ background: #1e5ad7; color: white; padding: 12px; }}
            td {{ padding: 10px; border: 1px solid #ddd; }}
            tr:nth-child(even) {{ background: #f9f9f9; }}
            tr:hover {{ background: #f0f7ff; }}
            .watch-link {{ color: #1e5ad7; text-decoration: none; font-weight: bold; }}
            .watch-link:hover {{ text-decoration: underline; }}
            .filter-info {{ background: #e3f2fd; padding: 10px; border-radius: 5px; margin: 10px 0; }}
            
            /* View tabs */
            .view-tabs {{
                display: flex;
                gap: 10px;
                margin-bottom: 20px;
                background: white;
                padding: 10px;
                border-radius: 12px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            }}
            .view-tab {{
                padding: 10px 20px;
                border-radius: 8px;
                text-decoration: none;
                font-weight: bold;
                transition: 0.2s;
            }}
            .view-tab.active {{
                background: #1e5ad7;
                color: white;
            }}
            .view-tab:not(.active) {{
                background: #e9ecef;
                color: #495057;
            }}
            .view-tab:not(.active):hover {{
                background: #dee2e6;
            }}
            
            /* Chart styles */
            .chart-container {{
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 20px;
                margin: 20px 0;
            }}
            .chart-box {{
                background: white;
                border-radius: 12px;
                padding: 20px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            }}
            .chart-box h3 {{
                text-align: center;
                color: #1e5ad7;
                margin-top: 0;
                margin-bottom: 20px;
            }}
            canvas {{
                max-height: 300px;
                max-width: 100%;
                margin: 0 auto;
                display: block;
            }}
            .chart-legend {{
                display: flex;
                flex-wrap: wrap;
                justify-content: center;
                gap: 15px;
                margin-top: 15px;
            }}
            .legend-item {{
                display: flex;
                align-items: center;
                gap: 5px;
                font-size: 13px;
            }}
            .legend-color {{
                width: 12px;
                height: 12px;
                border-radius: 3px;
            }}
            .stats-summary {{
                background: white;
                border-radius: 12px;
                padding: 20px;
                margin-top: 20px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            }}
            .stats-grid {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 15px;
                text-align: center;
            }}
            .stat-item {{
                padding: 10px;
                background: #f8f9fa;
                border-radius: 8px;
            }}
            .stat-value {{
                font-size: 24px;
                font-weight: bold;
                color: #1e5ad7;
            }}
            .stat-label {{
                font-size: 13px;
                color: #666;
                margin-top: 5px;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="nav-bar">
                <h1 style="margin: 0; color: #1e5ad7;">📊 BÁO CÁO GIÁM SÁT RỬA TAY</h1>
                <div style="display: flex; gap: 10px;">
                    <a href="/?cam={cam_name}" class="btn-home">🏠 Live Stream</a>

                </div>
            </div>
            
            <!-- TAB CHUYỂN ĐỔI CHẾ ĐỘ XEM -->
            <div class="view-tabs">
                <a href="/summary?view_mode=camera&cam={cam_name}&date={date_input_display}&time_from={time_from}&time_to={time_to}" 
                   class="view-tab active">📊 Thống kê theo Camera</a>
                <a href="/summary?view_mode=latest&cam={cam_name}&date={date_input_display}&time_from={time_from}&time_to={time_to}" 
                   class="view-tab">🎬 Video Mới Nhất (Tất cả Camera)</a>
            </div>

            <form method="get" action="/summary">
                <input type="hidden" name="view_mode" value="camera">
                <div style="display: flex; gap: 10px; align-items: center; flex-wrap: wrap; justify-content: center;">
                    <b>📷 Camera:</b> 
                    <select name="cam" style="padding: 5px;">{cam_options_html}</select>
                    
                    <b>📅 Ngày:</b> 
                    <input type="date" name="date" value="{date_input_display}" style="padding: 5px;">
                    
                    <b>⏰ Từ:</b> 
                    <input type="time" name="time_from" value="{time_from}" style="padding: 5px;">
                    
                    <b>Đến:</b> 
                    <input type="time" name="time_to" value="{time_to}" style="padding: 5px;">
                    
                    <button type="submit" style="background:#1e5ad7; color:white; border:none; padding:8px 20px; border-radius:5px; cursor:pointer; font-weight:bold;">
                        🔍 Lọc Dữ Liệu
                    </button>
                </div>
            </form>
            
            <div class="summary-box">
                <h2 style="text-align:center; color:#1e5ad7; margin-top: 0;">
                    📍 Thống kê Camera: {cam_name} - Ngày {search_date}
                </h2>
                
                <div class="stat-grid">
                    <a href="/summary?{base_query}&type=all&view_mode=camera" class="stat-card {'active-filter' if filter_type=='all' else ''}">
                        <div class="stat-number">{total_bon}</div>
                        <div>Tổng lượt sử dụng bồn</div>
                    </a>
                    
                    <a href="/summary?{base_query}&type=vesinh&view_mode=camera" class="stat-card {'active-filter' if filter_type=='vesinh' else ''}">
                        <div class="stat-number">{n_tong_vesinh}</div>
                        <div>Có rửa tay</div>
                    </a>
                    
                    <a href="/summary?{base_query}&type=ngoai_khoa&view_mode=camera" class="stat-card {'active-filter' if filter_type=='ngoai_khoa' else ''}">
                        <div class="stat-number">{n_ngoai_khoa}</div>
                        <div>Ngoại khoa</div>
                    </a>
                    
                    <a href="/summary?{base_query}&type=thuong_quy&view_mode=camera" class="stat-card {'active-filter' if filter_type=='thuong_quy' else ''}">
                        <div class="stat-number">{n_thuong_quy}</div>
                        <div>Thường quy</div>
                    </a>
                    
                    <a href="/summary?{base_query}&type=sai_quy_trinh&view_mode=camera" class="stat-card {'active-filter' if filter_type=='sai_quy_trinh' else ''}" style="border-color: #dc3545;">
                        <div class="stat-number" style="color: #dc3545;">{n_sai_quy}</div>
                        <div>Rửa tay sai quy trình</div>
                    </a>
                    
                    <a href="/summary?{base_query}&type=tiep_xuc_khong_rua&view_mode=camera" class="stat-card {'active-filter' if filter_type=='tiep_xuc_khong_rua' else ''}" style="border-color: #ff9800;">
                        <div class="stat-number" style="color: #ff9800;">{n_tiep_xuc_khong_rua}</div>

                        <div>Tiếp xúc bồn không rửa</div>
                    </a>
                </div>
            </div>

            <!-- BIỂU ĐỒ TRÒN SO SÁNH -->
            <div class="chart-container">
                <div class="chart-box">
                    <h3>📊 PHÂN LOẠI RỬA TAY</h3>
                    <canvas id="pieChart"></canvas>
                    <div class="chart-legend">
                        <div class="legend-item"><span class="legend-color" style="background:#4caf50;"></span> Ngoại khoa: {n_ngoai_khoa} ({pie_percent['ngoai_khoa']}%)</div>
                        <div class="legend-item"><span class="legend-color" style="background:#2196f3;"></span> Thường quy: {n_thuong_quy} ({pie_percent['thuong_quy']}%)</div>
                        <div class="legend-item"><span class="legend-color" style="background:#ff9800;"></span> Sai quy trình: {n_sai_quy} ({pie_percent['sai_quy_trinh']}%)</div>
                        <div class="legend-item"><span class="legend-color" style="background:#f44336;"></span> Không rửa tay: {n_khong_rua + n_tiep_xuc_khong_rua} ({pie_percent['khong_rua_tay']}%)</div>
                    </div>
                </div>
                
                <div class="chart-box">
                    <h3>📊 TỶ LỆ TUÂN THỦ</h3>
                    <canvas id="complianceChart"></canvas>
                    <div class="stats-summary" style="margin-top: 15px;">
                        <div class="stats-grid">
                            <div class="stat-item">
                                <div class="stat-value">{n_ngoai_khoa + n_thuong_quy}</div>
                                <div class="stat-label">Đạt yêu cầu</div>
                            </div>
                            <div class="stat-item">
                                <div class="stat-value">{n_sai_quy}</div>
                                <div class="stat-label">Chưa đạt</div>
                            </div>
                            <div class="stat-item">
                                <div class="stat-value">{round((n_ngoai_khoa + n_thuong_quy) / total_bon * 100 if total_bon > 0 else 0, 1)}%</div>
                                <div class="stat-label">Tỷ lệ đạt</div>
                            </div>
                            <div class="stat-item">
                                <div class="stat-value">{total_bon}</div>
                                <div class="stat-label">Tổng lượt</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
    """

    # JavaScript để vẽ biểu đồ (giữ nguyên)
    html += f"""
    <script>
    document.addEventListener('DOMContentLoaded', function() {{
        // Pie Chart
        const pieCtx = document.getElementById('pieChart').getContext('2d');
        new Chart(pieCtx, {{
            type: 'pie',
            data: {{
                labels: ['Ngoại khoa', 'Thường quy', 'Sai quy trình', 'Không rửa tay'],
                datasets: [{{
                    data: [{n_ngoai_khoa}, {n_thuong_quy}, {n_sai_quy}, {n_khong_rua + n_tiep_xuc_khong_rua}],
                    backgroundColor: ['#4caf50', '#2196f3', '#ff9800', '#f44336'],
                    borderColor: '#ffffff',
                    borderWidth: 2
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: true,
                plugins: {{
                    legend: {{
                        display: false
                    }},
                    tooltip: {{
                        callbacks: {{
                            label: function(context) {{
                                const label = context.label || '';
                                const value = context.raw || 0;
                                const total = context.dataset.data.reduce((a, b) => a + b, 0);
                                const percentage = total > 0 ? ((value / total) * 100).toFixed(1) : 0;
                                return `${{label}}: ${{value}} (${{percentage}}%)`;
                            }}
                        }}
                    }}
                }}
            }}
        }});

        // Compliance Chart (Doughnut)
        const complianceCtx = document.getElementById('complianceChart').getContext('2d');
        const totalCompliant = {n_ngoai_khoa + n_thuong_quy};
        const totalNonCompliant = {n_sai_quy + n_khong_rua + n_tiep_xuc_khong_rua};
        
        new Chart(complianceCtx, {{
            type: 'doughnut',
            data: {{
                labels: ['Đạt yêu cầu', 'Không đạt'],
                datasets: [{{
                    data: [totalCompliant, totalNonCompliant],
                    backgroundColor: ['#4caf50', '#f44336'],
                    borderColor: '#ffffff',
                    borderWidth: 2
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: true,
                cutout: '60%',
                plugins: {{
                    legend: {{
                        display: false
                    }},
                    tooltip: {{
                        callbacks: {{
                            label: function(context) {{
                                const label = context.label || '';
                                const value = context.raw || 0;
                                const total = context.dataset.data.reduce((a, b) => a + b, 0);
                                const percentage = total > 0 ? ((value / total) * 100).toFixed(1) : 0;
                                return `${{label}}: ${{value}} (${{percentage}}%)`;
                            }}
                        }}
                    }}
                }}
            }}
        }});
    }});
    </script>
    """

    # Xử lý trường hợp filter_type == "menu"
    if filter_type == "menu":
        html += """
            <div style="text-align: center; padding: 50px; background: white; border-radius: 8px;">
                <h3>👆 Vui lòng chọn một bộ lọc từ các thẻ ở trên</h3>
                <p>Click vào từng thẻ để xem chi tiết theo từng loại</p>
            </div>
        </div>
        </body>
        </html>
        """
        return html

    # Tạo phần bảng với display_rows
    html += f"""
        <div class="filter-info">
            <h3 style="margin:0;">📋 {title_display} ({len(display_rows)} kết quả)</h3>
            <p style="margin:5px 0 0; color:#666;">
                Thời gian: {time_from} - {time_to} | Ngày: {search_date}
            </p>
        </div>

        <div style="overflow-x: auto;">
         <table style="min-width: 800px;">
            <thead>
                <tr>
                    <th>STT</th>
                    <th>Bắt đầu</th>
                    <th>Kết thúc</th>
                    <th>Video</th>
                    <th>NK</th>
                    <th>TQ</th>
                    <th>Ghi chú</th>
                    <th>Thời lượng</th>
                    <th>Xem</th>
                </tr>
            </thead>
            <tbody>
    """

    import re
    for row in reversed(display_rows):
        while len(row) < 9:
            row.append("")
        
        # Xác định loại để đánh dấu cột NK, TQ
        wash_type = extract_wash_type(row[6])
        nk_mark = "x" if wash_type == "Ngoai_khoa" else ""
        tq_mark = "x" if wash_type == "Thuong_quy" else ""
        
        html += "<tr>"
        for i, cell in enumerate(row):
            if i == 4:  # Cột NK
                html += f"<td>{nk_mark}</td>"
            elif i == 5:  # Cột TQ
                html += f"<td>{tq_mark}</td>"
            elif i == 8:  # Cột Xem video
                cell_str = str(cell)
                if '<a href=' in cell_str:
                    match = re.search(r"href='([^']+)'", cell_str)
                    if match:
                        watch_url = match.group(1)
                        html += f'<td><a href="{watch_url}" class="watch-link" target="_blank">▶ Xem</a></td>'
                    else:
                        html += f"<td>{cell_str}</td>"
                else:
                    html += f'<td><a href="{cell_str}" class="watch-link" target="_blank">▶ Xem</a></td>'
            else:
                html += f"<td>{cell}</td>"
        html += "</tr>"

    html += """
            </tbody>
         </table>
        </div>
        
        <br>
        <div style="text-align: center; margin: 20px 0;">
            <a href="/summary?view_mode=camera" style="color: #1e5ad7;">⟲ Quay lại bộ lọc</a>
        </div>
        
        </div>
    </body>
    </html>
    """

    return html


def render_latest_videos_view(cam_name, date_input_display, time_from, time_to, date_str):
    """Render view hiển thị video mới nhất từ tất cả camera (không có chọn camera)"""
    
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Video Mới Nhất - Tất Cả Camera</title>
        <meta charset="utf-8">
        <meta http-equiv="refresh" content="30">
        <style>
            body {{ background: #f0f2f5; font-family: 'Segoe UI', Tahoma, sans-serif; margin: 0; padding: 20px; }}
            .container {{ max-width: 1400px; margin: 0 auto; }}
            .nav-bar {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; flex-wrap: wrap; gap: 10px; }}
            .btn-home {{ background: #28a745; color: white; text-decoration: none; padding: 10px 20px; border-radius: 8px; font-weight: bold; }}
            .btn-home:hover {{ background: #218838; }}
            .view-tabs {{
                display: flex;
                gap: 10px;
                margin-bottom: 20px;
                background: white;
                padding: 10px;
                border-radius: 12px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            }}
            .view-tab {{
                padding: 10px 20px;
                border-radius: 8px;
                text-decoration: none;
                font-weight: bold;
                transition: 0.2s;
            }}
            .view-tab.active {{
                background: #1e5ad7;
                color: white;
            }}
            .view-tab:not(.active) {{
                background: #e9ecef;
                color: #495057;
            }}
            .view-tab:not(.active):hover {{
                background: #dee2e6;
            }}
            .video-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
                gap: 20px;
                margin-top: 20px;
            }}
            .video-card {{
                background: white;
                border-radius: 12px;
                overflow: hidden;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                transition: transform 0.2s;
                cursor: pointer;
            }}
            .video-card:hover {{
                transform: translateY(-5px);
                box-shadow: 0 8px 25px rgba(0,0,0,0.15);
            }}
            .video-thumb {{
                background: #1a1a2e;
                height: 180px;
                position: relative;
                overflow: hidden;
            }}
            .video-thumb img {{
                width: 100%;
                height: 100%;
                object-fit: cover;
            }}
            .cam-badge {{
                position: absolute;
                top: 10px;
                left: 10px;
                background: rgba(0,0,0,0.7);
                color: #00eaff;
                padding: 4px 10px;
                border-radius: 20px;
                font-size: 12px;
                font-weight: bold;
            }}
            .time-badge {{
                position: absolute;
                bottom: 10px;
                right: 10px;
                background: rgba(0,0,0,0.7);
                color: white;
                padding: 4px 8px;
                border-radius: 5px;
                font-size: 11px;
            }}
            .video-info {{
                padding: 15px;
            }}
            .video-name {{
                font-weight: bold;
                font-size: 14px;
                margin-bottom: 8px;
                color: #333;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }}
            .video-stats {{
                display: flex;
                gap: 15px;
                font-size: 12px;
                color: #666;
                margin-top: 10px;
                flex-wrap: wrap;
            }}
            .wash-type {{
                display: inline-block;
                padding: 2px 8px;
                border-radius: 12px;
                font-size: 11px;
                font-weight: bold;
            }}
            .wash-type.ngoai_khoa {{ background: #4caf50; color: white; }}
            .wash-type.thuong_quy {{ background: #2196f3; color: white; }}
            .wash-type.sai_quy_trinh {{ background: #ff9800; color: white; }}
            .wash-type.default {{ background: #6c757d; color: white; }}
            .loading {{
                text-align: center;
                padding: 50px;
                font-size: 18px;
                color: #666;
            }}
            .empty-state {{
                text-align: center;
                padding: 60px;
                background: white;
                border-radius: 12px;
                margin-top: 20px;
            }}
            .empty-state h3 {{
                color: #666;
                margin-bottom: 10px;

            }}
            .auto-refresh {{
                font-size: 12px;
                color: #6c757d;
                margin-bottom: 15px;
                text-align: right;
            }}
            .refresh-btn {{
                background: #17a2b8;
                color: white;
                border: none;
                padding: 5px 12px;
                border-radius: 5px;
                cursor: pointer;
                font-size: 12px;
                margin-left: 10px;
            }}
            .refresh-btn:hover {{
                background: #138496;
            }}
            .filter-form {{
                border: 2px solid #1e5ad7;
                padding: 20px;
                border-radius: 12px;
                background: white;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                margin-bottom: 20px;
            }}
            .filter-form .form-group {{
                display: flex;
                gap: 15px;
                align-items: center;
                flex-wrap: wrap;
                justify-content: center;
            }}
            .filter-form label {{
                font-weight: bold;
                color: #1e5ad7;
            }}
            .filter-form input, .filter-form select {{
                padding: 8px;
                border: 1px solid #ddd;
                border-radius: 5px;
            }}
            .filter-form button {{
                background: #1e5ad7;
                color: white;
                border: none;
                padding: 8px 20px;
                border-radius: 5px;
                cursor: pointer;
                font-weight: bold;
            }}
            .filter-form button:hover {{
                background: #0a3d8f;
            }}
            .info-note {{
                background: #e8f4fd;
                padding: 10px;
                border-radius: 8px;
                margin-bottom: 15px;
                font-size: 13px;
                color: #0066cc;
                text-align: center;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="nav-bar">
                <h1 style="margin: 0; color: #1e5ad7;">🎬 VIDEO MỚI NHẤT TỪ TẤT CẢ CAMERA</h1>
                <div style="display: flex; gap: 10px;">
                    <a href="/?cam={cam_name}" class="btn-home">🏠 Live Stream</a>
                </div>
            </div>
            
            <div class="view-tabs">
                <a href="/summary?view_mode=camera&cam={cam_name}&date={date_input_display}&time_from={time_from}&time_to={time_to}" 
                   class="view-tab">📊 Thống kê theo Camera</a>
                <a href="/summary?view_mode=latest&date={date_input_display}&time_from={time_from}&time_to={time_to}" 
                   class="view-tab active">🎬 Video Mới Nhất (Tất cả Camera)</a>
            </div>
            
            <!-- Form lọc chỉ có ngày và giờ, không có chọn camera -->
            <form class="filter-form" method="get" action="/summary">
                <input type="hidden" name="view_mode" value="latest">
                <div class="form-group">
                    <label>📅 Ngày:</label>
                    <input type="date" name="date" value="{date_input_display}" style="padding: 5px;">
                    
                    <label>⏰ Từ:</label>
                    <input type="time" name="time_from" value="{time_from}" style="padding: 5px;">
                    
                    <label>Đến:</label>
                    <input type="time" name="time_to" value="{time_to}" style="padding: 5px;">
                    
                    <button type="submit">
                        🔍 Lọc Video
                    </button>
                </div>
            </form>
            
            <div class="info-note">
                📌 Hiển thị <strong>50 video mới nhất</strong> từ tất cả camera trong khung giờ đã chọn (tối đa 10 video/camera)
            </div>
            
            <div class="auto-refresh">
                🔄 Tự động làm mới sau 30 giây
                <button class="refresh-btn" onclick="loadLatestVideos()">⟳ Làm mới ngay</button>
            </div>
            
            <div id="videoContainer" class="video-grid">
                <div class="loading">📡 Đang tải danh sách video...</div>
            </div>
        </div>

        
        <script>
            async function loadLatestVideos() {{
                try {{
                    const container = document.getElementById('videoContainer');
                    container.innerHTML = '<div class="loading">📡 Đang tải danh sách video...</div>';
                    
                    // Lấy thông tin từ URL hiện tại
                    const urlParams = new URLSearchParams(window.location.search);
                    const date = urlParams.get('date') || '{date_input_display}';
                    const timeFrom = urlParams.get('time_from') || '{time_from}';
                    const timeTo = urlParams.get('time_to') || '{time_to}';
                    
                    const response = await fetch(`/summary/latest_videos?date=${{date}}&time_from=${{timeFrom}}&time_to=${{timeTo}}`);
                    const data = await response.json();

                    
                    if (data.status === 'ok') {{
                        renderVideos(data.videos);
                    }} else {{
                        showError(data.message || 'Không thể tải video');
                    }}
                }} catch (error) {{
                    console.error('Error:', error);
                    showError('Lỗi kết nối đến server');
                }}
            }}
            
            function renderVideos(videos) {{
                const container = document.getElementById('videoContainer');
                
                if (!videos || videos.length === 0) {{
                    container.innerHTML = `
                        <div class="empty-state">
                            <h3>📭 Không có video nào trong khung giờ này</h3>
                            <p>Thử chọn khung giờ khác hoặc kiểm tra lại sau</p>
                            <button onclick="loadLatestVideos()" style="margin-top: 15px; padding: 8px 20px; background: #1e5ad7; color: white; border: none; border-radius: 5px; cursor: pointer;">
                                🔄 Thử lại
                            </button>
                        </div>
                    `;
                    return;
                }}
                
                let html = '';
                for (const video of videos) {{
                    const washClass = getWashClass(video.wash_type);
                    const washDisplay = getWashDisplay(video.wash_type);
                    
                    html += `
                        <div class="video-card" onclick="watchVideo('${{video.cam}}', '${{encodeURIComponent(video.filename)}}')">
                            <div class="video-thumb">
                                <div class="cam-badge">📷 ${{video.cam}}</div>
                                <div class="time-badge">⏰ ${{video.time}}</div>
                                <img src="/video_thumb?cam=${{video.cam}}&file=${{encodeURIComponent(video.filename)}}" 
                                     onerror="handleImageError(this)">
                            </div>
                            <div class="video-info">
                                <div class="video-name">${{video.filename}}</div>
                                <div class="video-stats">
                                    <span>⏱️ ${{video.active_sec || 0}}s</span>
                                    <span>🦶 ${{video.step_counts || 0}} bước</span>
                                    <span class="wash-type ${{washClass}}">${{washDisplay}}</span>
                                </div>

                            </div>
                        </div>
                    `;
                }}
                
                container.innerHTML = html;
            }}
            
            function handleImageError(img) {{
                img.onerror = null;
                img.src = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='100%25' height='100%25' viewBox='0 0 100 100'%3E%3Crect width='100%25' height='100%25' fill='%23333'/%3E%3Ctext x='50' y='50' text-anchor='middle' dy='.3em' fill='%23fff' font-size='12'%3E🎬%3C/text%3E%3C/svg%3E";
            }}
            
            function getWashClass(washType) {{
                if (washType === 'Ngoai_khoa') return 'ngoai_khoa';
                if (washType === 'Thuong_quy') return 'thuong_quy';
                if (washType === 'Rua_tay_khong_dung_quy_trinh') return 'sai_quy_trinh';
                return 'default';
            }}
            
            function getWashDisplay(washType) {{
                if (washType === 'Ngoai_khoa') return '🏥 Ngoại khoa';
                if (washType === 'Thuong_quy') return '📋 Thường quy';
                if (washType === 'Rua_tay_khong_dung_quy_trinh') return '⚠️ Sai quy trình';
                if (washType === 'Tiep_xuc_bon_khong_rua_tay') return '🚫 Tiếp xúc không rửa';
                if (washType === 'Khong_rua_tay') return '❌ Không rửa tay';
                return '📌 Chưa phân loại';
            }}
            
            function watchVideo(cam, filename) {{
                window.open(`/watch?file=${{filename}}`, '_blank');
            }}
            
            function showError(message) {{
                const container = document.getElementById('videoContainer');
                container.innerHTML = `
                    <div class="empty-state">
                        <h3>⚠️ Lỗi</h3>
                        <p>${{message}}</p>
                        <button onclick="loadLatestVideos()" style="margin-top: 15px; padding: 8px 20px; background: #1e5ad7; color: white; border: none; border-radius: 5px; cursor: pointer;">
                            🔄 Thử lại
                        </button>
                    </div>
                `;
            }}
            
            // Load video khi trang load
            loadLatestVideos();
            
            // Tự động làm mới mỗi 30 giây
            setInterval(loadLatestVideos, 30000);
        </script>
    </body>
    </html>
    """
    return html


# ==============================
# SCORE ROUTE — Upload video / folder để chấm điểm
# ==============================

SCORE_UPLOAD_DIR = os.path.join(BASE_DIR, "score_uploads")
os.makedirs(SCORE_UPLOAD_DIR, exist_ok=True)

STEP_MAPPING_SCORE = {
    # full names
    "Step1_Palm_Rubbing": "1",
    "Step2_Back_Hand_Rubbing": "2",
    "Step3_Interdigital_Rubbing": "3",
    "Step4_Finger_Back_Rubbing": "4",
    "Step5_Fingertip_Rotation": "5",
    "Step6_Thumb_Rubbing": "6",
    "Step7_Wrist_Rotation": "7",

    # left/right variants
    "Step1_Left": "1", "Step1_Right": "1",
    "Step2_Left": "2", "Step2_Right": "2",
    "Step3_Left": "3", "Step3_Right": "3",
    "Step4_Left": "4", "Step4_Right": "4",
    "Step5_Left": "5", "Step5_Right": "5",
    "Step6_Left": "6", "Step6_Right": "6",
    "Step7_Left": "7", "Step7_Right": "7",

    # short names
    "Palm_Rubbing": "1",
    "Back_Hand_Rubbing": "2",
    "Interdigital_Rubbing": "3",
    "Finger_Back_Rubbing": "4",
    "Fingertip_Rotation": "5",
    "Thumb_Rubbing": "6",
    "Wrist_Rotation": "7",

    # numeric fallback
    "0": "1",
    "1": "2",
    "2": "3",
    "3": "4",
    "4": "5",
    "5": "6",
    "6": "7",
}

STEP_LABELS_VN = {
    '1': 'Chà lòng bàn tay',        # Rub palms together
    '2': 'Chà mu bàn tay',           # Rub back of hands
    '3': 'Chà kẽ ngón tay',          # Interlace fingers
    '4': 'Chà mặt ngoài các ngón',   # Rub backs of fingers
    '5': 'Xoay đầu ngón tay',        # Rotational rubbing of thumbs
    '6': 'Chà ngón cái',             # Rub thumbs
    '7': 'Xoay cổ tay',              # Rotational rubbing of wrists
}


def analyze_video_score(video_path: str) -> dict:
    """
    Phân tích video rửa tay cận cảnh (30fps, 720p+):
    Dùng YOLO step model + CV2 gesture fallback để nhận diện 7 bước.
    CV2 gesture dùng skin mask + convex defects + geometric features.
    """
    result = {
        "filename": os.path.basename(video_path),
        "duration_sec": 0,
        "step_counts": 0,
        "steps_detected": {},
        "step_timeline": [],
        "wash_type": "Khong_rua_tay",
        "score": 0,
        "reason": "",
        "error": None,
    }

    # ── CV2 gesture helper ──────────────────────────────────────────────
    def _get_hand_features(frame):
        h, w = frame.shape[:2]
        roi = frame[int(h*0.05):int(h*0.95), int(w*0.05):int(w*0.95)]

        # FIX: Kết hợp YCrCb + LAB để robust hơn với ánh sáng bệnh viện
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        skin_ycrcb = cv2.inRange(ycrcb, np.array([0,133,77]), np.array([255,173,127]))

        # LAB color space — ổn định hơn với ánh sáng huỳnh quang bệnh viện
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        skin_lab = cv2.inRange(lab, np.array([20,130,100]), np.array([230,175,145]))

        # Kết hợp OR để tăng recall (bắt được nhiều tone da hơn)
        skin = cv2.bitwise_or(skin_ycrcb, skin_lab)

        skin  = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((7,7), np.uint8))
        skin  = cv2.morphologyEx(skin, cv2.MORPH_OPEN,  np.ones((3,3), np.uint8))
        cnts, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:2]
        total_area = sum(cv2.contourArea(c) for c in cnts)
        if total_area < 2000:   # giảm từ 3000 → 2000 để bắt tay nhỏ hơn
            return None
        all_cnt = np.vstack(cnts)
        hull = cv2.convexHull(all_cnt, returnPoints=False)
        nd, md = 0, 0.0
        try:
            defects = cv2.convexityDefects(all_cnt, hull)
            if defects is not None:
                depths = [d[0][3]/256 for d in defects if d[0][3]/256 > 6]  # giảm ngưỡng từ 8→6
                nd = len(depths)
                md = max(depths) if depths else 0.0
        except:
            pass
        hull_area = cv2.contourArea(cv2.convexHull(all_cnt))
        sol = total_area / hull_area if hull_area > 0 else 0
        x, y, cw, ch = cv2.boundingRect(all_cnt)
        asp = cw / ch if ch > 0 else 1
        rect = cv2.minAreaRect(all_cnt)
        rw, rh = rect[1]
        elo = max(rw,rh)/min(rw,rh) if min(rw,rh) > 0 else 1
        nh = min(len(cnts), 2)
        sk = cv2.countNonZero(skin) / (roi.shape[0]*roi.shape[1])
        ov = 0.0
        if len(cnts) >= 2:
            r1 = cv2.boundingRect(cnts[0]); r2 = cv2.boundingRect(cnts[1])
            ox = max(0, min(r1[0]+r1[2], r2[0]+r2[2]) - max(r1[0], r2[0]))
            oy = max(0, min(r1[1]+r1[3], r2[1]+r2[3]) - max(r1[1], r2[1]))
            ov = (ox*oy) / (min(r1[2]*r1[3], r2[2]*r2[3]) + 1)
        return dict(nd=nd, md=md, sol=sol, asp=asp, elo=elo, nh=nh, sk=sk, ov=ov)

    def _classify_gesture(f):
        """
        Rules khớp với MFH dataset (7 gestures × 6 viewpoints).
        Dùng làm fallback khi YOLO step model không detect được (video cận cảnh).
        Returns step '1'-'7' or None.
        FIX: Nới lỏng threshold để phù hợp với ánh sáng và góc camera bệnh viện.
        """
        if f is None or f['sk'] < 0.08:   # giảm từ 0.12 → 0.08 (da tay ít bị detect hơn)
            return None
        nd, md, sol = f['nd'], f['md'], f['sol']
        asp, elo, nh = f['asp'], f['elo'], f['nh']
        sk, ov = f['sk'], f['ov']

        # Step 7 — Xoay cổ tay: elongation lớn (FIX: nới lỏng threshold)
        if nh == 1 and elo > 1.9 and nd <= 5 and sol > 0.60:
            return '7'
        if nh == 2 and elo > 2.0 and nd <= 6 and sol > 0.65:
            return '7'

        # Step 6 — Chà ngón cái: 2 tay overlap (FIX: giảm từ ov>0.9,md>250 → ov>0.65,md>150)
        if nh == 2 and nd >= 4 and md > 150 and sol > 0.65 and ov > 0.65:
            return '6'
        if nh == 1 and nd >= 5 and md > 180 and sol > 0.70:
            return '6'

        # Step 5 — Xoay đầu ngón: 1 tay, nd >= 3 (FIX: nới lỏng md range)
        if nh == 1 and nd >= 3 and 80 < md < 320:
            return '5'
        if nh == 2 and nd >= 3 and 100 < md < 380 and ov > 0.70:
            return '5'

        # Step 3 — Chà kẽ ngón: 2 tay đan sâu (FIX: giảm từ md>350 → md>280)
        if nh == 2 and nd >= 4 and md > 280 and ov > 0.75:
            return '3'

        # Step 4 — Mặt ngoài ngón: 2 tay, ov thấp (FIX: nới lỏng ov)
        if nh == 2 and nd <= 4 and ov < 0.6 and sk > 0.18:
            return '4'
        if nh == 1 and elo > 1.3 and nd >= 3 and md > 60:
            return '4'

        # Step 2 — Mu bàn tay: 1 tay dài, ít defect (FIX: giảm elo từ 1.8 → 1.5)
        if nh == 1 and elo > 1.5 and nd <= 4:
            return '2'
        if nh == 2 and ov < 0.4 and nd <= 4 and elo > 1.3:
            return '2'

        # Step 1 — Chà lòng tay: 2 tay áp sát (FIX: giảm ngưỡng sol, ov)
        if nh == 2 and sol > 0.70 and nd <= 4 and ov > 0.20:
            return '1'
        if nh == 2 and ov > 0.55 and nd <= 3:
            return '1'

        return None

    # ── Phân tích video ─────────────────────────────────────────────────
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            result["error"] = "Không mở được video"
            return result

        fps_vid      = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        result["duration_sec"] = round(total_frames / fps_vid, 2)

        step_dur_sec  = {str(i): 0.0 for i in range(1, 8)}
        step_frame_ct = {str(i): 0   for i in range(1, 8)}

        SAMPLE_EVERY = max(1, int(fps_vid // 6))   # tăng lên ~6fps (từ 4fps) để bắt bước ngắn
        STABLE_THR   = 2                             # giảm từ 3 → 2: bắt được bước chỉ ~0.33s

        timeline         = []
        prev_step        = None
        stable_step      = None
        stable_count     = 0
        segment_start    = 0.0

        # Thử YOLO step model trước — nếu không detect gì → fallback CV2
        yolo_step_counts  = {str(i): 0.0 for i in range(1, 8)}
        yolo_total        = 0
        sample_fps = fps_vid / SAMPLE_EVERY if SAMPLE_EVERY > 0 else fps_vid
        seen_raw_labels = set()
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % SAMPLE_EVERY != 0:
                frame_idx += 1
                continue

            current_sec = frame_idx / fps_vid

            # --- YOLO attempt (silent fail) ---
# --- YOLO attempt (silent fail) ---
            yolo_step = None
            try:
                # Resize về 640px để YOLO hoạt động ổn định với video cận cảnh
                h_f, w_f = frame.shape[:2]
                scale = 640 / max(h_f, w_f)
                yolo_frame = cv2.resize(frame, (int(w_f * scale), int(h_f * scale))) if scale < 1 else frame

                with torch.no_grad():
                    # FIX: imgsz=640 (khớp với lúc train), conf=0.20 (tốt hơn 0.15)
                    sres = step_model_score.predict(
                        yolo_frame,
                        imgsz=640,
                        conf=0.20,
                        verbose=False,
                        device=device
                    )[0]

                if sres.boxes is not None and len(sres.boxes) > 0:
                    confs   = sres.boxes.conf.cpu().numpy()
                    cls_ids = sres.boxes.cls.cpu().numpy().astype(int)

                    # FIX: multi-conf voting — cộng dồn conf của cùng class, tránh chọn sai
                    yolo_votes = {}

                    for i in range(len(cls_ids)):
                        raw = sres.names.get(cls_ids[i], str(cls_ids[i]))
                        sl  = normalize_step_label(raw, cls_ids[i], STEP_MAPPING_SCORE)

                        dbg_key = f"{cls_ids[i]}::{raw}"
                        if dbg_key not in seen_raw_labels:
                            print(f"🧪 STEP LABEL DEBUG /score: cls_id={cls_ids[i]} raw='{raw}' -> mapped='{sl}'")
                            seen_raw_labels.add(dbg_key)

                        if sl in yolo_step_counts:
                            yolo_votes[sl] = yolo_votes.get(sl, 0.0) + float(confs[i])

                    if yolo_votes:
                        yolo_step = max(yolo_votes, key=yolo_votes.get)
                        best_conf = yolo_votes[yolo_step]
                        yolo_step_counts[yolo_step] += best_conf
                        yolo_total += 1

            except Exception as yolo_err:
                if frame_idx == 0:
                    print(f"⚠️ YOLO step predict error: {yolo_err}")

            # --- CV2 gesture classifier (luôn chạy, không phụ thuộc YOLO) ---
            cv2_step = None
            try:
                feats    = _get_hand_features(frame)
                cv2_step = _classify_gesture(feats)
            except Exception as cv2_err:
                print(f"⚠️ CV2 gesture error frame={frame_idx}: {cv2_err}")

            # Ưu tiên YOLO nếu detect được; fallback CV2
            best_step = yolo_step if yolo_step else cv2_step

            if best_step:
                step_frame_ct[best_step] += 1

                # Smooth tracking
                if best_step == stable_step:
                    stable_count += 1
                else:
                    stable_step  = best_step
                    stable_count = 1

                if stable_count >= STABLE_THR:
                    if best_step != prev_step:
                        if prev_step is not None:
                            dur = current_sec - segment_start
                            if dur >= 0.5:
                                timeline.append({
                                    "step":      prev_step,
                                    "label":     STEP_LABELS_VN.get(prev_step, f"Bước {prev_step}"),
                                    "start_sec": round(segment_start, 2),
                                    "end_sec":   round(current_sec, 2),
                                    "duration":  round(dur, 2),
                                })
                                step_dur_sec[prev_step] += dur
                        prev_step     = best_step
                        segment_start = current_sec

            frame_idx += 1

        cap.release()

        # Đóng segment cuối
        if prev_step:
            end_t = total_frames / fps_vid
            dur   = end_t - segment_start
            if dur >= 0.5:
                timeline.append({
                    "step":      prev_step,
                    "label":     STEP_LABELS_VN.get(prev_step, f"Bước {prev_step}"),
                    "start_sec": round(segment_start, 2),
                    "end_sec":   round(end_t, 2),
                    "duration":  round(dur, 2),
                })
                step_dur_sec[prev_step] += dur

        # Tổng hợp bước đã detect (FIX: giảm ngưỡng để bắt bước ngắn như Bước 7)
        steps_detected = {}
        for sid in range(1, 8):
            k    = str(sid)
            dur  = round(step_dur_sec[k], 2)
            fcnt = step_frame_ct[k]

            # FIX 1: estimated duration fallback
            if dur <= 0.0 and fcnt >= 1:
                dur = round(fcnt / max(sample_fps, 1e-6), 2)

            if fcnt >= 1 or dur >= 0.5:
                steps_detected[k] = {
                    "label": STEP_LABELS_VN[k],
                    "count": fcnt,
                    "duration_sec": dur,
                }

        total_step_count = len(steps_detected)  # số bước UNIQUE đạt
        active_sec       = result["duration_sec"]

        print(f"📊 /score: {os.path.basename(video_path)} | "
              f"dur={active_sec:.1f}s | steps={total_step_count}/7 | "
              f"detected={dict((k,v) for k,v in step_frame_ct.items() if v>0)} | "
              f"yolo={yolo_total}frames | yolo_counts={dict((k,round(v,2)) for k,v in yolo_step_counts.items() if v>0)}")

        # Scoring theo MFH dataset: 7 gestures
        # Time baseline: thường quy 30s, ngoại khoa 60s
        s_time  = min(100, (active_sec / 20.0) * 100)
        s_step  = min(100, (total_step_count / 7.0) * 100)
        final_score = round(s_step * 0.70 + s_time * 0.30, 1)

        if total_step_count >= 6 and active_sec >= 60:
            wash_type  = "Ngoai_khoa"
            result_txt = "ĐẠT CHUẨN NGOẠI KHOA"
        elif total_step_count >= 5 and active_sec >= 15:
            wash_type  = "Thuong_quy"
            result_txt = "ĐẠT CHUẨN THƯỜNG QUY"
        elif total_step_count >= 3 and active_sec >= 10:
            wash_type  = "Rua_tay_khong_dung_quy_trinh"
            result_txt = "KHÔNG ĐẠT (Thiếu bước)"
        elif total_step_count >= 1:
            wash_type  = "Rua_tay_khong_dung_quy_trinh"
            result_txt = "KHÔNG ĐẠT (Sơ sài)"
        else:
            wash_type  = "Khong_rua_tay"
            result_txt = "KHÔNG ĐẠT (Không rửa)"

        max_steps = 6 if wash_type == "Thuong_quy" else 7
        display_step_count = min(total_step_count, max_steps)
        reason = (f"{result_txt} | Tổng: {final_score}/100 | "
                  f"Bước: {display_step_count}/{max_steps} | Thời gian: {active_sec:.1f}s")

        result.update({
            "step_counts":    total_step_count,
            "steps_detected": steps_detected,
            "step_timeline":  timeline,
            "wash_type":      wash_type,
            "score":          final_score,
            "reason":         reason,
            "score_detail": {
                "time_score":  round(s_time, 1),
                "step_score":  round(s_step, 1),
                "final_score": final_score,
            }
        })

    except Exception as e:
        result["error"] = str(e)
        traceback.print_exc()

    return result


SCORE_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chấm Điểm Rửa Tay</title>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans+Thai:wght@300;500;700&display=swap" rel="stylesheet">
<style>
:root{--bg:#0a0e14;--panel:#111822;--border:#1e2d42;--accent:#00d4ff;--accent2:#00ff9d;--warn:#ffb300;--danger:#ff4d4d;--text:#c8d8e8;--muted:#4a6070;--mono:'IBM Plex Mono',monospace;--sans:'IBM Plex Sans Thai',sans-serif}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:var(--sans);min-height:100vh;padding:32px 24px}
body::before{content:'';position:fixed;inset:0;background-image:linear-gradient(rgba(0,212,255,.03) 1px,transparent 1px),linear-gradient(90deg,rgba(0,212,255,.03) 1px,transparent 1px);background-size:40px 40px;pointer-events:none}
.container{max-width:960px;margin:0 auto}
.header{display:flex;align-items:center;gap:16px;margin-bottom:40px;border-bottom:1px solid var(--border);padding-bottom:20px}
.header-icon{width:48px;height:48px;background:linear-gradient(135deg,var(--accent),var(--accent2));border-radius:12px;display:grid;place-items:center;font-size:24px;flex-shrink:0}
.header h1{font-size:22px;font-weight:700;letter-spacing:-.5px;color:#fff}
.header p{font-size:13px;color:var(--muted);margin-top:3px}
.back-btn{margin-left:auto;background:var(--panel);border:1px solid var(--border);color:var(--text);padding:8px 16px;border-radius:8px;font-size:13px;cursor:pointer;text-decoration:none;transition:border-color .2s}
.back-btn:hover{border-color:var(--accent);color:var(--accent)}
.upload-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:24px}
@media(max-width:640px){.upload-grid{grid-template-columns:1fr}}
.upload-card{background:var(--panel);border:1px solid var(--border);border-radius:16px;padding:28px 24px;cursor:pointer;transition:border-color .2s,transform .2s;position:relative;overflow:hidden}
.upload-card::before{content:'';position:absolute;inset:0;background:radial-gradient(circle at 50% 0%,rgba(0,212,255,.06),transparent 60%);pointer-events:none}
.upload-card:hover{border-color:var(--accent);transform:translateY(-2px)}
.upload-card.dragging{border-color:var(--accent2);background:rgba(0,255,157,.04)}
.upload-icon{font-size:36px;margin-bottom:12px}
.upload-card h3{font-size:15px;font-weight:700;color:#fff;margin-bottom:6px}
.upload-card p{font-size:12px;color:var(--muted);line-height:1.5}
.upload-hint{font-size:11px;font-family:var(--mono);color:var(--accent);margin-top:12px;opacity:.7}
input[type=file]{display:none}
.queue-header{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px}
.queue-header h2{font-size:13px;font-family:var(--mono);color:var(--muted);letter-spacing:1px;text-transform:uppercase}
.clear-btn{background:none;border:1px solid var(--border);color:var(--muted);font-size:12px;padding:4px 10px;border-radius:6px;cursor:pointer}
.clear-btn:hover{border-color:var(--danger);color:var(--danger)}
.queue-list{background:var(--panel);border:1px solid var(--border);border-radius:12px;margin-bottom:20px;overflow:hidden;display:none}
.queue-item{display:flex;align-items:center;gap:12px;padding:12px 16px;border-bottom:1px solid var(--border);font-size:13px}
.queue-item:last-child{border-bottom:none}
.queue-item .name{flex:1;font-family:var(--mono);color:var(--text);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.queue-item .size{font-size:11px;color:var(--muted);font-family:var(--mono);flex-shrink:0}
.queue-item .remove{background:none;border:none;color:var(--muted);cursor:pointer;font-size:16px;padding:0 4px}
.queue-item .remove:hover{color:var(--danger)}
.analyze-btn{width:100%;padding:16px;background:linear-gradient(135deg,var(--accent),var(--accent2));border:none;border-radius:12px;font-size:15px;font-weight:700;color:#000;cursor:pointer;transition:opacity .2s,transform .2s;font-family:var(--sans);margin-bottom:32px;display:none}
.analyze-btn:hover{opacity:.9;transform:translateY(-1px)}
.analyze-btn:disabled{opacity:.4;cursor:not-allowed;transform:none}
.progress-bar{height:3px;background:var(--border);border-radius:2px;margin-bottom:24px;overflow:hidden;display:none}
.progress-fill{height:100%;background:linear-gradient(90deg,var(--accent),var(--accent2));width:0%;transition:width .3s;border-radius:2px}
.results-section{display:none}
.results-header{display:flex;align-items:center;justify-content:space-between;margin-bottom:16px}
.results-header h2{font-size:16px;font-weight:700;color:#fff}
.results-count{font-size:12px;font-family:var(--mono);background:rgba(0,212,255,.1);color:var(--accent);padding:3px 10px;border-radius:20px}
.result-card{background:var(--panel);border:1px solid var(--border);border-radius:16px;margin-bottom:16px;overflow:hidden;animation:slideIn .3s ease}
@keyframes slideIn{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
.result-top{display:flex;align-items:center;gap:16px;padding:20px 24px;border-bottom:1px solid var(--border);cursor:pointer}
.result-badge{width:52px;height:52px;border-radius:12px;display:grid;place-items:center;font-size:22px;flex-shrink:0}
.badge-ngoai{background:rgba(0,255,157,.12);border:1px solid rgba(0,255,157,.3)}
.badge-thuong{background:rgba(0,212,255,.12);border:1px solid rgba(0,212,255,.3)}
.badge-sai{background:rgba(255,179,0,.12);border:1px solid rgba(255,179,0,.3)}
.badge-khong{background:rgba(255,77,77,.12);border:1px solid rgba(255,77,77,.3)}
.result-info{flex:1;min-width:0}
.result-filename{font-family:var(--mono);font-size:13px;color:var(--text);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-bottom:4px}
.result-type{font-size:12px;font-weight:700;letter-spacing:.5px}
.type-ngoai{color:var(--accent2)}.type-thuong{color:var(--accent)}.type-sai{color:var(--warn)}.type-khong{color:var(--danger)}
.result-score-big{text-align:right;flex-shrink:0}
.score-num{font-size:32px;font-weight:700;font-family:var(--mono);line-height:1}
.score-label{font-size:10px;color:var(--muted);margin-top:2px}
.result-detail{padding:0 24px;max-height:0;overflow:hidden;transition:max-height .35s ease,padding .35s}
.result-detail.open{max-height:900px;padding:20px 24px}
.stats-row{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:20px}
.stat-box{background:rgba(255,255,255,.03);border:1px solid var(--border);border-radius:10px;padding:12px;text-align:center}
.stat-box .val{font-size:20px;font-weight:700;font-family:var(--mono)}
.stat-box .lbl{font-size:11px;color:var(--muted);margin-top:3px}
.steps-label{font-size:11px;font-family:var(--mono);color:var(--muted);text-transform:uppercase;letter-spacing:1px;margin-bottom:12px}
.steps-grid{display:grid;grid-template-columns:repeat(7,1fr);gap:8px;margin-bottom:20px}
@media(max-width:700px){.steps-grid{grid-template-columns:repeat(4,1fr)}}
@media(max-width:420px){.steps-grid{grid-template-columns:repeat(2,1fr)}}
.step-card{border-radius:12px;padding:0;text-align:center;border:1px solid var(--border);background:rgba(255,255,255,.02);overflow:hidden;transition:border-color .2s,transform .2s}
.step-card.done{background:rgba(0,255,157,.06);border-color:rgba(0,255,157,.35)}
.step-card:hover{transform:translateY(-2px)}
.step-card .step-icon{width:100%;aspect-ratio:1;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,.2);overflow:hidden;padding:6px}
.step-card .step-icon svg{width:100%;height:100%}
.step-card.done .step-icon{background:rgba(0,255,157,.08)}
.step-card .step-body{padding:8px 6px 10px}
.step-card .step-num{font-size:11px;font-weight:700;font-family:var(--mono);color:var(--muted);margin-bottom:3px}
.step-card.done .step-num{color:var(--accent2)}
.step-card .step-lbl{font-size:10px;color:var(--muted);line-height:1.3;min-height:26px}
.step-card.done .step-lbl{color:var(--text)}
.step-card .step-dur{font-size:10px;font-family:var(--mono);color:var(--accent2);margin-top:4px}
.step-card .step-check{font-size:16px;margin-top:2px}
.timeline-bar{height:32px;background:rgba(255,255,255,.04);border-radius:8px;overflow:hidden;position:relative;margin-bottom:8px}
.tl-seg{position:absolute;top:0;height:100%;display:flex;align-items:center;justify-content:center;font-size:10px;font-family:var(--mono);color:rgba(0,0,0,.8);font-weight:700;overflow:hidden}
.score-bar-wrap{margin-top:4px;margin-bottom:16px}
.score-bar-row{display:flex;align-items:center;gap:10px;margin-bottom:8px}
.score-bar-label{font-size:12px;color:var(--muted);width:80px;flex-shrink:0}
.score-bar-track{flex:1;height:8px;background:rgba(255,255,255,.06);border-radius:4px;overflow:hidden}
.score-bar-fill{height:100%;border-radius:4px;transition:width .6s ease}
.score-bar-val{font-size:12px;font-family:var(--mono);color:var(--text);width:40px;text-align:right;flex-shrink:0}
.reason-box{margin-top:4px;padding:12px;background:rgba(255,255,255,.03);border:1px solid var(--border);border-radius:8px;font-size:12px;color:var(--muted);font-family:var(--mono);line-height:1.6}
.chevron{transition:transform .3s;color:var(--muted);font-size:18px}
.chevron.open{transform:rotate(180deg)}
.error-card{background:rgba(255,77,77,.06);border:1px solid rgba(255,77,77,.2);border-radius:12px;padding:16px 20px;color:var(--danger);font-size:13px;margin-bottom:12px}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div class="header-icon">🧼</div>
    <div>
      <h1>Chấm Điểm Rửa Tay</h1>
      <p>Upload video cận cảnh → nhận diện bước + tính điểm tự động</p>
    </div>
    <a href="/" class="back-btn">← Trang chủ</a>
  </div>

  <div class="upload-grid">
    <div class="upload-card" id="dropSingle" onclick="document.getElementById('inputSingle').click()">
      <div class="upload-icon">🎬</div>
      <h3>Upload 1 video</h3>
      <p>Chọn hoặc kéo thả 1 file video MP4 vào đây để chấm điểm ngay</p>
      <div class="upload-hint">▸ .mp4 · .avi · .mov · .mkv</div>
      <input type="file" id="inputSingle" accept="video/*">
    </div>
    <div class="upload-card" id="dropFolder" onclick="document.getElementById('inputFolder').click()">
      <div class="upload-icon">📁</div>
      <h3>Upload cả folder</h3>
      <p>Chọn nhiều file cùng lúc để batch chấm điểm toàn bộ</p>
      <div class="upload-hint">▸ Chọn nhiều file (Ctrl+A)</div>
      <input type="file" id="inputFolder" accept="video/*" multiple>
    </div>
  </div>

  <div class="queue-header" id="queueHeader" style="display:none">
    <h2>📋 Hàng chờ xử lý</h2>
    <button class="clear-btn" onclick="clearQueue()">Xoá tất cả</button>
  </div>
  <div class="queue-list" id="queueList"></div>
  <button class="analyze-btn" id="analyzeBtn" onclick="startAnalysis()">⚡ Chấm Điểm Tất Cả</button>
  <div class="progress-bar" id="progressBar"><div class="progress-fill" id="progressFill"></div></div>

  <div class="results-section" id="resultsSection">
    <div class="results-header">
      <h2>Kết Quả Phân Tích</h2>
      <span class="results-count" id="resultsCount">0 video</span>
    </div>
    <div id="resultsList"></div>
  </div>
</div>

<script>
const STEP_COLORS={'1':'#00d4ff','2':'#00ff9d','3':'#ffb300','4':'#ff6b6b','5':'#c77dff','6':'#48dbfb'};
let fileQueue=[];
function formatSize(b){return b<1048576?(b/1024).toFixed(1)+' KB':(b/1048576).toFixed(1)+' MB'}
function addFiles(files){for(const f of files){if(!fileQueue.find(q=>q.name===f.name))fileQueue.push({file:f,name:f.name,size:f.size})}renderQueue()}
function renderQueue(){
  const list=document.getElementById('queueList'),header=document.getElementById('queueHeader'),btn=document.getElementById('analyzeBtn');
  if(!fileQueue.length){list.style.display='none';header.style.display='none';btn.style.display='none';return}
  list.style.display='block';header.style.display='flex';btn.style.display='block';
  btn.textContent='⚡ Chấm Điểm '+fileQueue.length+' Video';
  list.innerHTML=fileQueue.map((f,i)=>`<div class="queue-item"><span style="font-size:18px">🎬</span><span class="name">${f.name}</span><span class="size">${formatSize(f.size)}</span><button class="remove" onclick="removeFile(${i})">×</button></div>`).join('');
}
function removeFile(i){fileQueue.splice(i,1);renderQueue()}
function clearQueue(){fileQueue=[];renderQueue()}
document.getElementById('inputSingle').addEventListener('change',e=>addFiles(e.target.files));
document.getElementById('inputFolder').addEventListener('change',e=>addFiles(e.target.files));
['dropSingle','dropFolder'].forEach(id=>{
  const el=document.getElementById(id);
  el.addEventListener('dragover',e=>{e.preventDefault();el.classList.add('dragging')});
  el.addEventListener('dragleave',()=>el.classList.remove('dragging'));
  el.addEventListener('drop',e=>{e.preventDefault();el.classList.remove('dragging');addFiles(e.dataTransfer.files)});
});

async function startAnalysis(){
  if(!fileQueue.length)return;
  const btn=document.getElementById('analyzeBtn'),bar=document.getElementById('progressBar'),
        fill=document.getElementById('progressFill'),section=document.getElementById('resultsSection'),
        resList=document.getElementById('resultsList'),resCount=document.getElementById('resultsCount');
  btn.disabled=true;btn.textContent='⏳ Đang phân tích...';
  bar.style.display='block';fill.style.width='5%';
  section.style.display='block';resList.innerHTML='';
  const allResults=[],total=fileQueue.length;
  for(let i=0;i<total;i++){
    const item=fileQueue[i];
    fill.style.width=((i/total)*90+5)+'%';
    btn.textContent=`⏳ Đang xử lý ${i+1}/${total}: ${item.name}`;
    try{
      const fd=new FormData();fd.append('video',item.file,item.name);
      const resp=await fetch('/score/api',{method:'POST',body:fd});
      const data=await resp.json();
      if(data.status==='ok'&&data.results.length>0){
        const r=data.results[0];allResults.push(r);
        resList.insertAdjacentHTML('afterbegin',buildCard(r));
      }
    }catch(err){resList.insertAdjacentHTML('afterbegin',`<div class="error-card">❌ Lỗi <b>${item.name}</b>: ${err.message}</div>`);}
  }
  fill.style.width='100%';resCount.textContent=allResults.length+' video';
  btn.disabled=false;btn.textContent='✅ Hoàn tất — Phân tích thêm';
  setTimeout(()=>{fill.style.width='0%';bar.style.display='none'},1000);
}

function buildCard(r){
  const typeMap={
    'Ngoai_khoa':{cls:'ngoai',icon:'🏆',label:'NGOẠI KHOA',sc:'#00ff9d'},
    'Thuong_quy':{cls:'thuong',icon:'✅',label:'THƯỜNG QUY',sc:'#00d4ff'},
    'Rua_tay_khong_dung_quy_trinh':{cls:'sai',icon:'⚠️',label:'SAI QUY TRÌNH',sc:'#ffb300'},
    'Tiep_xuc_bon_khong_rua_tay':{cls:'khong',icon:'❌',label:'TIẾP XÚC NGẮN',sc:'#ff4d4d'},
    'Khong_rua_tay':{cls:'khong',icon:'❌',label:'KHÔNG RỬA TAY',sc:'#ff4d4d'},
  };
  const t=typeMap[r.wash_type]||{cls:'khong',icon:'❓',label:r.wash_type,sc:'#888'};
  const sd=r.score_detail||{},steps=r.steps_detected||{},tl=r.step_timeline||[],dur=r.duration_sec||0;

  const STEP_SVGS={
    '1':`<svg viewBox="0 0 80 80" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="8" y="30" width="64" height="28" rx="14" fill="#1e3a5a" stroke="#00d4ff" stroke-width="1.5"/>
      <rect x="14" y="35" width="52" height="18" rx="9" fill="#00d4ff" opacity=".15"/>
      <path d="M18 44 Q40 36 62 44" stroke="#00d4ff" stroke-width="2" stroke-linecap="round"/>
      <path d="M18 48 Q40 40 62 48" stroke="#00d4ff" stroke-width="1.5" stroke-linecap="round" opacity=".5"/>
      <circle cx="40" cy="18" r="5" fill="#00d4ff" opacity=".6"/>
      <path d="M38 23 Q40 28 40 30" stroke="#00d4ff" stroke-width="1.5" stroke-linecap="round"/>
    </svg>`,
    '2':`<svg viewBox="0 0 80 80" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="6" y="26" width="30" height="36" rx="10" fill="#1a4a2a" stroke="#00ff9d" stroke-width="1.5"/>
      <rect x="44" y="18" width="30" height="36" rx="10" fill="#1a4a2a" stroke="#00ff9d" stroke-width="1.5"/>
      <line x1="36" y1="38" x2="44" y2="38" stroke="#00ff9d" stroke-width="2" stroke-linecap="round"/>
      <path d="M10 38 Q21 32 30 38 Q21 44 10 38Z" fill="#00ff9d" opacity=".25"/>
      <path d="M50 30 Q59 25 68 30 Q59 35 50 30Z" fill="#00ff9d" opacity=".25"/>
      <path d="M12 34 Q21 30 30 34M12 42 Q21 46 30 42" stroke="#00ff9d" stroke-width="1" opacity=".5"/>
    </svg>`,
    '3':`<svg viewBox="0 0 80 80" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="6" y="24" width="32" height="36" rx="10" fill="#3a2a00" stroke="#ffb300" stroke-width="1.5"/>
      <rect x="42" y="20" width="32" height="36" rx="10" fill="#3a2a00" stroke="#ffb300" stroke-width="1.5"/>
      <g stroke="#ffb300" stroke-width="1.8" stroke-linecap="round">
        <line x1="20" y1="28" x2="60" y2="28"/>
        <line x1="20" y1="34" x2="60" y2="34"/>
        <line x1="20" y1="40" x2="60" y2="40"/>
        <line x1="20" y1="46" x2="60" y2="46"/>
        <line x1="20" y1="52" x2="60" y2="52"/>
      </g>
      <rect x="34" y="22" width="12" height="36" fill="#3a2a00" opacity=".7"/>
    </svg>`,
    '4':`<svg viewBox="0 0 80 80" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="10" y="28" width="26" height="34" rx="9" fill="#3a1a1a" stroke="#ff6b6b" stroke-width="1.5" transform="rotate(-10 10 28)"/>
      <rect x="44" y="22" width="26" height="34" rx="9" fill="#3a1a1a" stroke="#ff6b6b" stroke-width="1.5" transform="rotate(10 44 22)"/>
      <path d="M36 40 Q40 35 44 40" stroke="#ff6b6b" stroke-width="2" stroke-linecap="round"/>
      <g opacity=".4">
        <line x1="15" y1="38" x2="36" y2="38" stroke="#ff6b6b" stroke-width="1.2"/>
        <line x1="15" y1="44" x2="36" y2="44" stroke="#ff6b6b" stroke-width="1.2"/>
        <line x1="44" y1="38" x2="65" y2="38" stroke="#ff6b6b" stroke-width="1.2"/>
        <line x1="44" y1="44" x2="65" y2="44" stroke="#ff6b6b" stroke-width="1.2"/>
      </g>
    </svg>`,
    '5':`<svg viewBox="0 0 80 80" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="24" y="32" width="32" height="28" rx="10" fill="#2a1a3a" stroke="#c77dff" stroke-width="1.5"/>
      <ellipse cx="40" cy="22" rx="10" ry="13" fill="#2a1a3a" stroke="#c77dff" stroke-width="1.5"/>
      <path d="M32 30 Q40 24 48 30" stroke="#c77dff" stroke-width="1.5" stroke-linecap="round"/>
      <circle cx="40" cy="18" r="4" fill="#c77dff" opacity=".4"/>
      <path d="M36 22 Q40 26 44 22" stroke="#c77dff" stroke-width="1.5" stroke-linecap="round" opacity=".7"/>
      <path d="M30 40 Q40 36 50 40M30 46 Q40 50 50 46" stroke="#c77dff" stroke-width="1" opacity=".4"/>
    </svg>`,
    '6':`<svg viewBox="0 0 80 80" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect x="20" y="34" width="40" height="26" rx="10" fill="#0a2a3a" stroke="#48dbfb" stroke-width="1.5"/>
      <path d="M28 34 Q40 16 52 34" stroke="#48dbfb" stroke-width="2" stroke-linecap="round" fill="none"/>
      <circle cx="40" cy="18" r="6" fill="#0a2a3a" stroke="#48dbfb" stroke-width="1.5"/>
      <path d="M35 18 Q40 22 45 18" stroke="#48dbfb" stroke-width="1.5" stroke-linecap="round" opacity=".8"/>
      <path d="M26 44 Q40 40 54 44M26 50 Q40 54 54 50" stroke="#48dbfb" stroke-width="1" opacity=".4"/>
      <circle cx="40" cy="18" r="2.5" fill="#48dbfb" opacity=".7"/>
    </svg>`,
    '7':`<svg viewBox="0 0 80 80" fill="none" xmlns="http://www.w3.org/2000/svg">
      <ellipse cx="40" cy="42" rx="22" ry="14" fill="#1a0a2a" stroke="#e879f9" stroke-width="1.5"/>
      <path d="M18 42 Q40 20 62 42" stroke="#e879f9" stroke-width="2" stroke-linecap="round" fill="none"/>
      <path d="M22 42 Q40 60 58 42" stroke="#e879f9" stroke-width="1.5" stroke-linecap="round" fill="none" opacity=".5"/>
      <path d="M40 28 L40 22 M40 62 L40 56" stroke="#e879f9" stroke-width="1.5" stroke-linecap="round"/>
      <circle cx="40" cy="42" r="5" fill="#e879f9" opacity=".3" stroke="#e879f9" stroke-width="1"/>
      <path d="M26 34 Q40 28 54 34" stroke="#e879f9" stroke-width="1" opacity=".4" stroke-linecap="round"/>
    </svg>`,
  };
  const STEP_NAMES={
    '1':'Chà lòng bàn tay',
    '2':'Chà mu bàn tay',
    '3':'Chà kẽ ngón tay',
    '4':'Chà mặt ngoài ngón',
    '5':'Xoay đầu ngón tay',
    '6':'Chà ngón cái',
    '7':'Xoay cổ tay',
  };
  const isThanhQuy = r.wash_type === 'Thuong_quy';
  const stepsToShow = isThanhQuy ? [1,2,3,4,5,6] : [1,2,3,4,5,6,7];
  const stepsHtml=stepsToShow.map(n=>{
    const k=String(n),s=steps[k],done=!!s;
    const dur=done?s.duration_sec.toFixed(1)+'s':'';
    return `<div class="step-card ${done?'done':''}">
      <div class="step-icon">${STEP_SVGS[k]||''}</div>
      <div class="step-body">
        <div class="step-num">BƯỚC ${n}</div>
        <div class="step-lbl">${STEP_NAMES[k]}</div>
        ${done?`<div class="step-dur">${dur}</div><div class="step-check">✓</div>`:'<div class="step-check" style="color:var(--muted);opacity:.3">○</div>'}
      </div>
    </div>`;
  }).join('');

    const filteredTl = isThanhQuy ? tl.filter(seg => seg.step !== '7') : tl;

    // Gom segments cùng bước → 1 block liên tục, sắp xếp theo thứ tự xuất hiện đầu tiên
    const stepOrder = [];
    const stepMerged = {};
    for(const seg of filteredTl){
      if(!stepMerged[seg.step]){
        stepMerged[seg.step] = {step:seg.step, label:seg.label, total:0, first:seg.start_sec};
        stepOrder.push(seg.step);
      }
      stepMerged[seg.step].total += seg.duration;
    }
    stepOrder.sort((a,b)=>stepMerged[a].first - stepMerged[b].first);
    const totalDur = stepOrder.reduce((s,k)=>s+stepMerged[k].total, 0);

    const tlHtml = dur>0&&stepOrder.length ? (() => {
      let html='', pos=0;
      for(const k of stepOrder){
        const m=stepMerged[k];
        const w=((m.total/dur)*100).toFixed(2);
        const l=((pos/dur)*100).toFixed(2);
        const c=STEP_COLORS[k]||'#888';
        html+=`<div class="tl-seg" style="left:${l}%;width:${w}%;background:${c}" title="B${k}: ${m.total.toFixed(1)}s tổng">${parseFloat(w)>4?k:''}</div>`;
        pos+=m.total;
      }
      return html;
    })() : '';

// Text timeline cũng gom lại
const tlText = stepOrder.map(k=>`B${k}:${stepMerged[k].total.toFixed(1)}s`).join(' → ');

  const bars=[
    {label:'Bước',val:sd.step_score||0,color:'#00ff9d'},
    {label:'Thời gian',val:sd.time_score||0,color:'#00d4ff'},
    {label:'Tổng',val:r.score||0,color:t.sc},
  ].map(b=>`<div class="score-bar-row"><span class="score-bar-label">${b.label}</span><div class="score-bar-track"><div class="score-bar-fill" style="width:${b.val}%;background:${b.color}"></div></div><span class="score-bar-val">${b.val.toFixed(1)}</span></div>`).join('');

  const uid='r_'+Math.random().toString(36).slice(2);
  return `<div class="result-card">
    <div class="result-top" onclick="toggleDetail('${uid}')">
      <div class="result-badge badge-${t.cls}">${t.icon}</div>
      <div class="result-info">
        <div class="result-filename">${r.filename}</div>
        <div class="result-type type-${t.cls}">${t.label}</div>
      </div>
      <div class="result-score-big">
        <div class="score-num" style="color:${t.sc}">${(r.score||0).toFixed(1)}</div>
        <div class="score-label">/ 100 điểm</div>
      </div>
      <span class="chevron" id="chev_${uid}">⌄</span>
    </div>
    <div class="result-detail" id="${uid}">
      <div class="stats-row">
        <div class="stat-box"><div class="val" style="color:#00d4ff">${dur.toFixed(1)}s</div><div class="lbl">Thời lượng</div></div>
       <div class="stat-box"><div class="val" style="color:#00ff9d">${isThanhQuy?Math.min(r.step_counts,6):r.step_counts}/${isThanhQuy?6:7}</div><div class="lbl">Bước đạt</div></div>
        <div class="stat-box"><div class="val" style="color:${t.sc}">${(r.score||0).toFixed(1)}</div><div class="lbl">Tổng điểm</div></div>
      </div>
      <div class="steps-label">Nhận diện bước theo quy trình thường quy</div>
      <div class="steps-grid">${stepsHtml}</div>
      ${filteredTl.length?`<div class="steps-label">Timeline</div><div class="timeline-bar">${tlHtml}</div><div style="font-size:11px;color:var(--muted);margin-bottom:16px;font-family:var(--mono)">${filteredTl.map(s=>`B${s.step}:${s.start_sec.toFixed(1)}–${s.end_sec.toFixed(1)}s`).join(' · ')}</div>`:''}
      <div class="steps-label">Điểm thành phần</div>
      <div class="score-bar-wrap">${bars}</div>
      <div class="reason-box">${r.reason}</div>
    </div>
  </div>`;
}
function toggleDetail(uid){document.getElementById(uid).classList.toggle('open');document.getElementById('chev_'+uid).classList.toggle('open')}
</script>
</body>
</html>"""


@app.route("/score")
def score_page():
    return render_template_string(SCORE_HTML)


@app.route("/score/api", methods=["POST"])
def score_api():
    results = []
    single = request.files.get("video")
    multi  = request.files.getlist("videos[]")
    files_to_process = []
    if single:  files_to_process.append(single)
    if multi:   files_to_process.extend(multi)
    if not files_to_process:
        return jsonify({"status": "error", "message": "Không có file nào được upload"}), 400

    saved_paths = []
    for f in files_to_process:
        fname = re.sub(r"[^\w\.\-]", "_", os.path.basename(f.filename or "video.mp4"))
        save_path = os.path.join(SCORE_UPLOAD_DIR, fname)
        f.save(save_path)
        saved_paths.append(save_path)

    for path in saved_paths:
        print(f"📊 Score analyzing: {os.path.basename(path)}")
        res = analyze_video_score(path)
        results.append(res)
        try:
            os.remove(path)
        except:
            pass

    return jsonify({"status": "ok", "count": len(results), "results": results})


# ==============================
# MAIN
# ==============================
if __name__ == "__main__":
    print("🔍 Kiểm tra model step labels...")
    step_labels = inspect_step_model_labels()
    print("🔍 Kiểm tra file video...")
    for cam_id, source in CAMERAS.items():
        if not source.startswith("rtsp"):
            if os.path.exists(source):
                print(f"✅ {cam_id}: {source} - Tồn tại")
            else:
                abs_path = os.path.abspath(source)
                if os.path.exists(abs_path):
                    print(f"✅ {cam_id}: {abs_path} - Tồn tại (đường dẫn tuyệt đối)")
                else:
                    print(f"❌ {cam_id}: {source} - KHÔNG TỒN TẠI!")
                    print(f"   Thư mục hiện tại: {os.getcwd()}")
                    if os.path.exists("video_test"):
                        print(f"   Các file trong video_test/: {os.listdir('video_test')}")

    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=str, default="cam1", help="Tên camera mặc định trên giao diện")
    parser.add_argument("--port", type=int, default=5000, help="Cổng chạy Web UI")
    parser.add_argument("--force-kill", action="store_true", help="Tự động kill process đang chiếm port")
    parser.add_argument("--auto-port", action="store_true", help="Tự động tăng port nếu bị chiếm")
    args = parser.parse_args()

    DEFAULT_CAM = args.cam
    set_active_cam(DEFAULT_CAM)
    PORT = args.port

    init_csv()

    # Auto-detect góc xoay camera từ ROI sink (chạy 1 lần khi khởi động)
    auto_detect_cam_rotation()

    # Hàm kill process đang chiếm port
    def kill_process_on_port(port):
        import subprocess
        import signal
        import os
        
        try:
            # Linux/Mac
            result = subprocess.run(
                f"lsof -ti:{port} | xargs -r kill -9",
                shell=True,
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                print(f"✅ Đã kill process trên port {port}")
                time.sleep(2)  # Đợi OS giải phóng port
                return True
        except:
            pass
        
        try:
            # Windows
            result = subprocess.run(
                f"netstat -ano | findstr :{port}",
                shell=True,
                capture_output=True,
                text=True
            )
            if result.stdout:
                lines = result.stdout.strip().split('\n')
                killed = False
                for line in lines:
                    parts = line.split()
                    if len(parts) >= 5:
                        pid = parts[4]
                        try:
                            subprocess.run(f"taskkill /F /PID {pid}", shell=True, capture_output=True)
                            print(f"✅ Đã kill process PID {pid} trên port {port}")
                            killed = True
                        except:
                            pass
                if killed:
                    time.sleep(2)
                    return True
        except:
            pass
        
        return False

    # Hàm kiểm tra port có sẵn không
    def is_port_available(port):
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(("0.0.0.0", port))
            s.close()
            return True
        except OSError:
            s.close()
            return False

    # Kiểm tra và xử lý port
    import socket
    
    # Nếu có flag force-kill hoặc auto-port, tự động xử lý không cần hỏi
    if args.force_kill or args.auto_port:
        original_port = PORT
        max_attempts = 10  # Thử tối đa 10 port
        
        for attempt in range(max_attempts):
            current_port = PORT + attempt if args.auto_port else PORT
            
            if is_port_available(current_port):
                PORT = current_port
                print(f"✅ Port {PORT} sẵn sàng")
                break
            else:
                print(f"❌ Port {current_port} đang bị chiếm.")
                
                if args.force_kill:
                    print(f"🔄 Đang thử kill process trên port {current_port}...")
                    if kill_process_on_port(current_port):
                        if is_port_available(current_port):
                            PORT = current_port
                            print(f"✅ Đã giải phóng port {current_port} thành công")
                            break
                    else:
                        print(f"⚠️ Không thể kill process trên port {current_port}")
                
                # Nếu là auto-port, tiếp tục vòng lặp để thử port tiếp theo
                if args.auto_port:
                    print(f"🔄 Thử port {current_port + 1}...")
                    continue
                else:
                    # Nếu không phải auto-port và không kill được, thoát
                    print("❌ Không thể tiếp tục. Thoát.")
                    os._exit(1)
        else:
            print(f"❌ Đã thử {max_attempts} port nhưng đều bị chiếm. Thoát.")
            os._exit(1)
    else:
        # Chế độ tương tác (hỏi người dùng)
        if not is_port_available(PORT):
            print(f"❌ Port {PORT} đang bị chiếm.")
            print("💡 Gợi ý: Thêm --force-kill để tự động kill process")
            print("💡 Gợi ý: Thêm --auto-port để tự động tìm port trống")
            
            response = input(f"Bạn có muốn kill process đang chiếm port {PORT} không? (y/n, mặc định n): ").lower()
            if response == 'y':
                if kill_process_on_port(PORT):
                    print(f"✅ Đã giải phóng port {PORT}")
                else:
                    print(f"❌ Không thể giải phóng port. Thoát.")
                    os._exit(1)
            else:
                response2 = input(f"Bạn có muốn dùng port khác không? (y/n, mặc định n): ").lower()
                if response2 == 'y':
                    new_port = input("Nhập port mới (vd: 5001): ").strip()
                    if new_port.isdigit():
                        PORT = int(new_port)
                        print(f"✅ Chuyển sang port {PORT}")
                    else:
                        print("❌ Port không hợp lệ. Thoát.")
                        os._exit(1)
                else:
                    print("❌ Thoát.")
                    os._exit(1)
        else:
            print(f"✅ Port {PORT} sẵn sàng")

    # Tạo file PID để dễ kill sau này
    pid_file = os.path.join(BASE_DIR, "running.pid")
    try:
        with open(pid_file, "w") as f:
            f.write(str(os.getpid()))
        print(f"📝 Đã ghi PID {os.getpid()} vào {pid_file}")
    except:
        pass

    # Khởi động các luồng cho tất cả camera
    for cam_id in CAMERAS.keys():
        threading.Thread(target=producer_loop, args=(cam_id,), daemon=True).start()
        threading.Thread(target=cutter_loop, args=(cam_id,), daemon=True).start()
        print(f"✅ Đã kích hoạt thu thập ngầm cho: {cam_id}")

    # Các luồng hậu kỳ dùng chung
    threading.Thread(target=transcode_worker, daemon=True).start()
    threading.Thread(target=rtsp_hourly_recorder, daemon=True).start()

    print(f"🚀 HỆ THỐNG ĐANG CHẠY NGẦM {len(CAMERAS)} CAMERA")
    print(f"👉 Link báo cáo: http://localhost:{PORT}/summary")
    
    try:
        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)
        print(f"👉 Link báo cáo từ xa: http://{local_ip}:{PORT}/summary")
    except:
        pass

    import logging
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)

    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True, use_reloader=False)
