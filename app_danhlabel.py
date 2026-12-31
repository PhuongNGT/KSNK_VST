# app.py
import os, json, shutil
from flask import Flask, render_template, request, jsonify, send_from_directory

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(APP_DIR, "frames_out")
ANN_DIR = os.path.join(APP_DIR, "dataset_labels")  # nơi lưu annotation
os.makedirs(ANN_DIR, exist_ok=True)

app = Flask(__name__, static_folder="static", template_folder="templates")

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}

# =========================
# Helpers
# =========================
def list_cameras():
    if not os.path.isdir(DATASET_DIR):
        return []
    cams = []
    for name in sorted(os.listdir(DATASET_DIR)):
        p = os.path.join(DATASET_DIR, name)
        if os.path.isdir(p) and name.lower().startswith("cam"):
            cams.append(name)
    return cams

def list_images(camera: str):
    items = []
    if camera == "all":
        cams = list_cameras()
    else:
        cams = [camera] if camera in list_cameras() else []

    for cam in cams:
        cam_dir = os.path.join(DATASET_DIR, cam)
        if not os.path.isdir(cam_dir):
            continue
        for fn in sorted(os.listdir(cam_dir)):
            ext = os.path.splitext(fn)[1].lower()
            if ext in IMG_EXT:
                img_id = f"{cam}/{fn}"  # id dùng để lưu ann: cam1/xxx.jpg
                items.append({
                    "camera": cam,
                    "id": img_id,
                    "url": f"/imgs/{img_id}"
                })
    return items

def ann_path(image_id: str):
    safe = image_id.replace("/", "__")
    return os.path.join(ANN_DIR, safe + ".json")

def yolo_txt_path(image_id: str):
    safe = image_id.replace("/", "__")
    return os.path.join(ANN_DIR, safe + ".txt")

def image_abs_path(image_id: str):
    # image_id: cam1/xxx.jpg -> abs
    return os.path.join(DATASET_DIR, image_id)

# =========================
# Pages
# =========================
@app.route("/")
def index():
    return render_template("index.html")

# =========================
# Serve images
# =========================
@app.route("/imgs/<path:relpath>")
def serve_img(relpath):
    return send_from_directory(DATASET_DIR, relpath)

# =========================
# APIs
# =========================
@app.get("/api/cameras")
def api_cameras():
    cams = list_cameras()
    return jsonify({"ok": True, "items": ["all"] + cams})

@app.get("/api/images")
def api_images():
    camera = request.args.get("camera", "all")
    items = list_images(camera)
    return jsonify({"ok": True, "items": items})

@app.get("/api/ann/load")
def api_ann_load():
    image_id = request.args.get("image_id", "")
    if not image_id:
        return jsonify({"ok": False, "error": "missing image_id"}), 400

    p = ann_path(image_id)
    if not os.path.isfile(p):
        return jsonify({"ok": True, "shapes": []})

    with open(p, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return jsonify({"ok": True, "shapes": obj.get("shapes", [])})

@app.post("/api/ann/save")
def api_ann_save():
    data = request.get_json(force=True) or {}
    image_id = data.get("image_id", "")
    shapes = data.get("shapes", [])
    if not image_id:
        return jsonify({"ok": False, "error": "missing image_id"}), 400

    payload = {"image_id": image_id, "shapes": shapes}
    with open(ann_path(image_id), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # export YOLO txt (normalized)
    class_map = {
        "person": 0, "hand": 1, "sink": 2, "tap": 3, "soap_dispenser": 4, "brush": 5
    }
    lines = []
    for s in shapes:
        cls = s.get("class")
        coords = s.get("coords", [0, 0, 0, 0])
        if cls not in class_map or len(coords) != 4:
            continue
        x, y, w, h = coords  # percent
        cx = (x + w / 2.0) / 100.0
        cy = (y + h / 2.0) / 100.0
        ww = w / 100.0
        hh = h / 100.0
        lines.append(f"{class_map[cls]} {cx:.6f} {cy:.6f} {ww:.6f} {hh:.6f}")

    with open(yolo_txt_path(image_id), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))

    return jsonify({"ok": True, "saved": True})

@app.post("/api/image/delete")
def api_image_delete():
    """
    Xoá ảnh vật lý + annotation json + yolo txt
    body: { image_id: "cam1/xxx.jpg" }
    """
    data = request.get_json(force=True) or {}
    image_id = data.get("image_id", "")
    if not image_id:
        return jsonify({"ok": False, "error": "missing image_id"}), 400

    img_p = image_abs_path(image_id)
    ann_p = ann_path(image_id)
    yolo_p = yolo_txt_path(image_id)

    # safety: chỉ cho xoá trong DATASET_DIR
    try:
        img_real = os.path.realpath(img_p)
        root_real = os.path.realpath(DATASET_DIR)
        if not img_real.startswith(root_real + os.sep):
            return jsonify({"ok": False, "error": "invalid path"}), 400
    except Exception:
        return jsonify({"ok": False, "error": "path check failed"}), 400

    removed = {"image": False, "ann": False, "yolo": False}

    if os.path.isfile(img_p):
        os.remove(img_p)
        removed["image"] = True
    if os.path.isfile(ann_p):
        os.remove(ann_p)
        removed["ann"] = True
    if os.path.isfile(yolo_p):
        os.remove(yolo_p)
        removed["yolo"] = True

    return jsonify({"ok": True, "removed": removed})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

