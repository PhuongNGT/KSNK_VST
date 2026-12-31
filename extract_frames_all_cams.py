# extract_frames_flat_per_cam.py
# dataset_images/cam1..cam6/*video*  ->  frames_out/camX/*.jpg
# All frames of a cam go into ONE folder per cam (no per-video subfolder).
# Filename includes video stem + frame index to avoid collisions.
#
# Prefer ffmpeg; fallback to OpenCV if ffmpeg missing.

import os
import re
import sys
import argparse
import shutil
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".m4v", ".webm"}

def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None

def safe_stem(name: str) -> str:
    name = re.sub(r"[^\w\-.]+", "_", name, flags=re.UNICODE)
    return name.strip("_")

def list_videos(root: Path):
    vids = []
    for cam_dir in sorted(root.glob("cam*")):
        if not cam_dir.is_dir():
            continue
        for p in cam_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                vids.append((cam_dir.name, p))
    return vids

def run_cmd(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return p.returncode, p.stdout, p.stderr

def extracted_any(cam_out_dir: Path, video_stem: str) -> bool:
    # Check if there are any frames for this video already in cam folder
    # Pattern: <video_stem>__f000001.jpg
    pat = f"{video_stem}__f"
    for f in cam_out_dir.glob(f"{video_stem}__f*.jpg"):
        if f.is_file():
            return True
    return False

def extract_with_ffmpeg_flat(video_path: Path, cam_out_dir: Path, every_sec: float,
                             max_frames: int, resize: int | None, quality: int):
    cam_out_dir.mkdir(parents=True, exist_ok=True)

    video_stem = safe_stem(video_path.stem)

    # Skip if already extracted this video
    if extracted_any(cam_out_dir, video_stem):
        return "SKIP (exists)"

    fps = 1.0 / every_sec
    vf = [f"fps={fps}"]
    if resize is not None and resize > 0:
        vf.append(f"scale='if(gte(iw,ih),{resize},-1)':'if(gte(iw,ih),-1,{resize})'")

    # Important: output pattern goes directly into cam folder, with stem included
    out_pattern = str(cam_out_dir / f"{video_stem}__f%06d.jpg")

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-vf", ",".join(vf),
        "-q:v", str(quality),
    ]
    if max_frames and max_frames > 0:
        cmd += ["-frames:v", str(max_frames)]
    cmd += [out_pattern]

    rc, _, err = run_cmd(cmd)
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed: {video_path}\n{err}")

    return "OK"

def extract_with_opencv_flat(video_path: Path, cam_out_dir: Path, every_sec: float,
                             max_frames: int, resize: int | None):
    try:
        import cv2
    except Exception as e:
        raise RuntimeError("OpenCV not available. Install: pip install opencv-python") from e

    cam_out_dir.mkdir(parents=True, exist_ok=True)
    video_stem = safe_stem(video_path.stem)

    if extracted_any(cam_out_dir, video_stem):
        return "SKIP (exists)"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1e-6:
        fps = 25.0

    step = max(1, int(round(fps * every_sec)))
    saved = 0
    frame_id = 0

    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 95]

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_id % step == 0:
            if resize is not None and resize > 0:
                h, w = frame.shape[:2]
                if w >= h:
                    new_w = resize
                    new_h = int(h * resize / w)
                else:
                    new_h = resize
                    new_w = int(w * resize / h)
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

            out_path = cam_out_dir / f"{video_stem}__f{saved+1:06d}.jpg"
            cv2.imwrite(str(out_path), frame, encode_param)
            saved += 1
            if max_frames and max_frames > 0 and saved >= max_frames:
                break

        frame_id += 1

    cap.release()
    return "OK"

def count_frames_for_video(cam_out_dir: Path, video_stem: str) -> int:
    return len(list(cam_out_dir.glob(f"{video_stem}__f*.jpg")))

def process_one(cam_name: str, video_path: Path, out_root: Path,
                every_sec: float, max_frames: int, resize: int | None,
                quality: int, use_ffmpeg: bool):
    cam_out_dir = out_root / cam_name
    video_stem = safe_stem(video_path.stem)

    if use_ffmpeg:
        status = extract_with_ffmpeg_flat(video_path, cam_out_dir, every_sec, max_frames, resize, quality)
    else:
        status = extract_with_opencv_flat(video_path, cam_out_dir, every_sec, max_frames, resize)

    n = count_frames_for_video(cam_out_dir, video_stem)
    return f"{status}  {cam_name}/{video_path.name} -> {n} frames (in {cam_out_dir})"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="dataset_images", help="Folder chứa cam1..cam6")
    ap.add_argument("--out", type=str, default="frames_out", help="Folder output frames")
    ap.add_argument("--every_sec", type=float, default=1.0,
                    help="Mỗi bao nhiêu giây lấy 1 frame (vd 0.5=2fps, 2.0=0.5fps)")
    ap.add_argument("--max_frames", type=int, default=0, help="Giới hạn số frame / video (0=không giới hạn)")
    ap.add_argument("--resize", type=int, default=0, help="Resize cạnh dài về N px (0=giữ nguyên)")
    ap.add_argument("--quality", type=int, default=3, help="ffmpeg -q:v (2 tốt hơn, 5 nhẹ hơn)")
    ap.add_argument("--workers", type=int, default=4, help="Số luồng chạy song song")
    ap.add_argument("--force_opencv", action="store_true", help="Bỏ qua ffmpeg, dùng OpenCV")
    args = ap.parse_args()

    root = Path(args.root)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    resize = args.resize if args.resize and args.resize > 0 else None

    vids = list_videos(root)
    if not vids:
        print(f"Không tìm thấy video trong: {root}")
        sys.exit(1)

    use_ffmpeg = has_ffmpeg() and (not args.force_opencv)
    print(f"Found {len(vids)} videos. Backend = {'ffmpeg' if use_ffmpeg else 'opencv'}")
    print(f"Output: one folder per cam under: {out_root}")

    ok = 0
    fail = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futures = []
        for cam_name, vp in vids:
            futures.append(ex.submit(
                process_one, cam_name, vp, out_root,
                args.every_sec, args.max_frames, resize,
                args.quality, use_ffmpeg
            ))

        for f in as_completed(futures):
            try:
                print(f.result())
                ok += 1
            except Exception as e:
                print(f"FAIL: {e}")
                fail += 1

    print(f"\nDone. OK={ok}, FAIL={fail}")
    if fail > 0:
        sys.exit(2)

if __name__ == "__main__":
    main()

