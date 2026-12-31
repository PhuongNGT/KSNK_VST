import json
from PIL import Image

# ====== ĐIỀN ĐÚNG 2 ĐƯỜNG DẪN ======
IMG_PATH   = "frames_out/cam10/cam10.jpg"
LABEL_PATH = "labels_cam_goc/cam10.txt"

# ====== MAPPING ĐÚNG VỚI FILE LABEL (.txt) HIỆN TẠI ======
# cid: 0 -> sink
#      1 -> tap
#      2 -> soap_dispenser
#      3 -> (unused)
#      4 -> sink_basin
CLASSES = [
    "sink",            # 0
    "tap",             # 1
    "soap_dispenser",  # 2
    "unused",          # 3 (không dùng, nhưng phải chừa chỗ)
    "sink_basin",      # 4
]

# ====== CHỈ LẤY VẬT CỐ ĐỊNH (ROI gốc) ======
KEEP = {"sink", "sink_basin", "tap", "soap_dispenser"}

img = Image.open(IMG_PATH)
W, H = img.size

fixed = {}
with open(LABEL_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        cid, xc, yc, bw, bh = line.split()
        cid = int(cid)
        if cid < 0 or cid >= len(CLASSES):
            continue  # tránh out-of-range nếu sau này lỡ thêm class

        name = CLASSES[cid]
        if name not in KEEP:
            continue

        xc, yc, bw, bh = map(float, (xc, yc, bw, bh))

        # YOLO normalized -> pixel xyxy
        x1 = int(round((xc - bw/2) * W))
        y1 = int(round((yc - bh/2) * H))
        x2 = int(round((xc + bw/2) * W))
        y2 = int(round((yc + bh/2) * H))

        fixed.setdefault(name, []).append({
            "x1": x1, "y1": y1,
            "x2": x2, "y2": y2
        })

out = {
    "camera": "cam8",
    "image_size": {"w": W, "h": H},
    "fixed_objects": fixed
}

# --- PHẦN SỬA ĐỔI ---
OUTPUT_FILE = "roi_config.json"  # Bạn có thể đổi tên file tùy ý

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print(f"Success! Saved to: {OUTPUT_FILE}")

