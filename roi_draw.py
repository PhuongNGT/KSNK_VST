#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
roi_draw.py — vẽ lại ROI bám sát bồn rửa tay trên frame thật của segment.

Ví dụ:
  python roi_draw.py --cam gmhs_7_10 --video runs\video_output\hourly_record\gmhs_7_10\20260929\0200_seg30.mp4
  python roi_draw.py --cam pm15 --video ...\0700_seg30.mp4 --sec 600 --assist

Tương thích định dạng roi/camX.json của app_run.py:
  {"image_size":{"w":..,"h":..}, "fixed_objects":{"sink":[{"x1":..,"y1":..,"x2":..,"y2":..}], ...}}
Các nhãn/khóa khác trong file được giữ nguyên.

Phím:
  1 sink   2 sink_basin   3 tap   4 soap   5 soap_dispenser   6 mirror_ignore
  kéo chuột trái : vẽ hộp cho nhãn đang chọn
  d              : xóa hộp dưới con trỏ        u : undo
  n / p          : tua tới / lui 10 s          N / P : tua 60 s
  h              : bật/tắt heatmap (khi --assist)
  s              : lưu (tự backup file cũ)     q / ESC : thoát
"""
import argparse, json, os, shutil, sys, time
from datetime import datetime

import cv2
import numpy as np

ROI_DIR = "roi"
ALIAS = {  # giống V96_ROI_LEGACY_ALIAS trong app_run.py
    "dsa_l6": "cam1", "pttn_l6": "cam2", "gmhs_1_2": "cam3", "gmhs_3_6": "cam4",
    "gmhs_7_10": "cam6", "gmhs_11_14": "cam8", "cam9": "cam9", "pm15": "cam10",
}
LABELS = {ord("1"): "sink", ord("2"): "sink_basin", ord("3"): "tap",
          ord("4"): "soap", ord("5"): "soap_dispenser", ord("6"): "mirror_ignore"}
COLORS = {"sink": (0, 255, 0), "sink_basin": (0, 200, 255), "tap": (255, 128, 0),
          "soap": (255, 0, 255), "soap_dispenser": (200, 0, 200), "mirror_ignore": (0, 0, 255)}


def roi_path(cam):
    return os.path.join(ROI_DIR, f"{ALIAS.get(cam, cam)}.json")


def load(cam):
    p = roi_path(cam)
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"image_size": {}, "fixed_objects": {}}


def save(cam, data):
    p = roi_path(cam)
    os.makedirs(ROI_DIR, exist_ok=True)
    if os.path.isfile(p):
        bak = p + f".bak_{datetime.now():%Y%m%d_%H%M%S}"
        shutil.copy2(p, bak)
        print(f"backup -> {bak}")
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)
    print(f"saved  -> {p}")


def scale_boxes(data, fw, fh):
    """Đưa hộp trong file (theo image_size cũ) về toạ độ frame hiện tại."""
    img = data.get("image_size") or {}
    sw, sh = int(img.get("w") or fw), int(img.get("h") or fh)
    kx, ky = fw / max(1, sw), fh / max(1, sh)
    out = {}
    for name, boxes in (data.get("fixed_objects") or {}).items():
        out[name] = [[int(b["x1"] * kx), int(b["y1"] * ky), int(b["x2"] * kx), int(b["y2"] * ky)]
                     for b in boxes if isinstance(b, dict) and all(k in b for k in ("x1", "y1", "x2", "y2"))]
    return out


class Heat:
    """Heatmap vị trí người ĐỨNG YÊN (tâm thân + điểm chân) — gợi ý chỗ người rửa tay đứng."""

    def __init__(self, video, fw, fh, model_path, every_sec=2.0, max_samples=900):
        self.map = np.zeros((fh, fw), np.float32)
        try:
            from ultralytics import YOLO
        except Exception as e:
            print("assist: cần ultralytics:", e); return
        if not os.path.isfile(model_path):
            print("assist: không thấy model", model_path); return
        model = YOLO(model_path)
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 10
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(fps * every_sec))
        prev = {}
        n = 0
        t0 = time.time()
        for idx in range(0, total, step):
            if n >= max_samples: break
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            if not ok: break
            n += 1
            r = model.predict(fr, imgsz=416, conf=0.25, classes=[0], verbose=False)[0]
            cur = []
            for b in (r.boxes or []):
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                cur.append((x1, y1, x2, y2))
            # đứng yên = có hộp ở mẫu trước cách < 1/2 bề rộng thân
            for (x1, y1, x2, y2) in cur:
                cx = (x1 + x2) / 2; w = max(1, x2 - x1)
                still = any(abs(cx - (px1 + px2) / 2) < 0.5 * w for (px1, py1, px2, py2) in prev.get("b", []))
                if not still: continue
                chest = (int(cx), int(y1 + 0.35 * (y2 - y1)))
                foot = (int(cx), int(min(fh - 1, y2)))
                cv2.circle(self.map, chest, 12, 1.0, -1)
                cv2.circle(self.map, foot, 8, 0.6, -1)
            prev["b"] = cur
            if n % 50 == 0:
                print(f"assist: {n} mẫu, {time.time() - t0:.0f}s")
        cap.release()
        if self.map.max() > 0:
            self.map = cv2.GaussianBlur(self.map, (0, 0), 6)
            self.map /= self.map.max()

    def overlay(self, frame):
        if self.map.max() <= 0: return frame
        hm = cv2.applyColorMap((self.map * 255).astype(np.uint8), cv2.COLORMAP_JET)
        mask = (self.map > 0.05)[..., None]
        return np.where(mask, (0.55 * frame + 0.45 * hm).astype(np.uint8), frame)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", required=True, help="semantic id (gmhs_7_10, pm15 ...) hoặc camX")
    ap.add_argument("--video", help="segment mp4 để lấy frame")
    ap.add_argument("--image", help="hoặc ảnh tĩnh")
    ap.add_argument("--sec", type=float, default=0.0, help="giây bắt đầu trong video")
    ap.add_argument("--assist", action="store_true", help="heatmap người đứng yên (cần ultralytics)")
    ap.add_argument("--model", default="yolo11n.pt")
    args = ap.parse_args()

    cap = None
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened(): sys.exit(f"không mở được video {args.video}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 10
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        pos = int(args.sec * fps)
    elif args.image:
        fps, total, pos = 1, 1, 0
    else:
        sys.exit("cần --video hoặc --image")

    def grab(p):
        if cap is None:
            return cv2.imread(args.image)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, p)))
        ok, fr = cap.read()
        return fr if ok else None

    frame = grab(pos)
    if frame is None: sys.exit("không đọc được frame")
    fh, fw = frame.shape[:2]
    data = load(args.cam)
    boxes = scale_boxes(data, fw, fh)
    heat = Heat(args.video, fw, fh, args.model) if (args.assist and args.video) else None
    show_heat = heat is not None
    label = "sink"
    drag = {"on": False, "a": None, "b": None}
    mouse = [0, 0]
    undo = []

    win = f"ROI {args.cam} -> {roi_path(args.cam)}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def on_mouse(ev, x, y, flags, _):
        mouse[0], mouse[1] = x, y
        if ev == cv2.EVENT_LBUTTONDOWN:
            drag.update(on=True, a=(x, y), b=(x, y))
        elif ev == cv2.EVENT_MOUSEMOVE and drag["on"]:
            drag["b"] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and drag["on"]:
            drag["on"] = False
            (x1, y1), (x2, y2) = drag["a"], (x, y)
            x1, x2 = sorted((max(0, x1), min(fw - 1, x2))); y1, y2 = sorted((max(0, y1), min(fh - 1, y2)))
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                undo.append(json.dumps(boxes))
                boxes.setdefault(label, []).append([x1, y1, x2, y2])

    cv2.setMouseCallback(win, on_mouse)

    def render():
        img = heat.overlay(frame) if (heat and show_heat) else frame.copy()
        for name, bl in boxes.items():
            c = COLORS.get(name, (200, 200, 200))
            for (x1, y1, x2, y2) in bl:
                cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
                cv2.putText(img, name, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
        if drag["on"] and drag["a"] and drag["b"]:
            cv2.rectangle(img, drag["a"], drag["b"], COLORS.get(label, (255, 255, 255)), 1)
        t = f"label=[{label}]  t={pos / fps:.0f}s  1-6 doi nhan | keo chuot ve | d xoa | u undo | n/p +-10s | h heat | s luu | q thoat"
        cv2.rectangle(img, (0, 0), (fw, 22), (0, 0, 0), -1)
        cv2.putText(img, t, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        return img

    while True:
        cv2.imshow(win, render())
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27): break
        if k in LABELS: label = LABELS[k]
        elif k == ord("u") and undo: boxes.clear(); boxes.update(json.loads(undo.pop()))
        elif k == ord("d"):
            mx, my = mouse
            for name, bl in boxes.items():
                hit = [b for b in bl if b[0] <= mx <= b[2] and b[1] <= my <= b[3]]
                if hit:
                    undo.append(json.dumps(boxes)); bl.remove(hit[-1]); break
        elif k == ord("h"): show_heat = not show_heat
        elif k in (ord("n"), ord("p"), ord("N"), ord("P")) and cap is not None:
            d = (10 if k in (ord("n"), ord("p")) else 60) * fps * (1 if k in (ord("n"), ord("N")) else -1)
            pos = int(max(0, min(total - 1, pos + d)))
            nf = grab(pos)
            if nf is not None: frame = nf
        elif k == ord("s"):
            data["image_size"] = {"w": fw, "h": fh}
            fo = data.setdefault("fixed_objects", {})
            for name in list(fo.keys()) + list(boxes.keys()):
                if name in boxes:
                    fo[name] = [{"x1": int(a), "y1": int(b), "x2": int(c), "y2": int(d)} for a, b, c, d in boxes[name]]
            data["updated_at"] = datetime.now().isoformat(timespec="seconds")
            data["updated_by"] = "roi_draw.py"
            save(args.cam, data)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
