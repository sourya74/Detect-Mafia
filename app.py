"""Web UI for labelling, training and testing (fully offline).

    .\\.venv\\Scripts\\python app.py
then open http://127.0.0.1:5000 in a browser (start.ps1 does all of this for you).

Environment variables: OBJDET_HOST (default 127.0.0.1), OBJDET_PORT (default 5000).
"""
import io
import threading
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps
from werkzeug.utils import secure_filename

from detect import Detector
from train import BASE_MODEL, CUSTOM_MODEL, IMG_DIR, Trainer, load_annotations, save_annotations

ROOT = Path(__file__).parent
ALLOWED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__, static_folder=str(ROOT / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
trainer = Trainer()
ann_lock = threading.Lock()
_detectors = {}
_det_lock = threading.Lock()


def get_detector(kind):
    with _det_lock:
        if kind not in _detectors:
            path = CUSTOM_MODEL if kind == "custom" else BASE_MODEL
            if not (path / "config.json").exists():
                return None
            _detectors[kind] = Detector(model_dir=path, conf=0.5)
        return _detectors[kind]


def reset_custom():
    with _det_lock:
        _detectors.pop("custom", None)


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/images/<path:name>")
def image_file(name):
    return send_from_directory(IMG_DIR, name)


@app.get("/api/images")
def list_images():
    ann = load_annotations()
    files = sorted(p.name for p in IMG_DIR.glob("*") if p.suffix.lower() in ALLOWED) if IMG_DIR.exists() else []
    labels = sorted({b["label"] for bs in ann.values() for b in bs})
    return jsonify(images=[{"name": f, "boxes": ann.get(f, [])} for f in files], labels=labels)


@app.post("/api/upload")
def upload():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in request.files.getlist("files"):
        ext = Path(f.filename or "").suffix.lower()
        if ext not in ALLOWED:
            continue
        stem = secure_filename(Path(f.filename).stem) or "img"
        name = f"{stem}_{uuid.uuid4().hex[:6]}{ext}"
        # verify it's a real image, and bake EXIF rotation in so boxes match what the browser shows
        img = Image.open(f.stream)
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.save(IMG_DIR / name, quality=95)
        saved.append(name)
    return jsonify(saved=saved)


@app.post("/api/annotations/<path:name>")
def set_annotations(name):
    boxes = request.get_json(force=True).get("boxes", [])
    clean = []
    for b in boxes:
        label = str(b.get("label", "")).strip()
        if label and b.get("w", 0) > 1 and b.get("h", 0) > 1:
            clean.append({"label": label, **{k: round(float(b[k]), 1) for k in ("x", "y", "w", "h")}})
    with ann_lock:
        ann = load_annotations()
        ann[name] = clean
        save_annotations(ann)
    return jsonify(ok=True, boxes=clean)


@app.delete("/api/images/<path:name>")
def delete_image(name):
    p = IMG_DIR / Path(name).name
    if p.exists():
        p.unlink()
    with ann_lock:
        ann = load_annotations()
        ann.pop(p.name, None)
        save_annotations(ann)
    return jsonify(ok=True)


@app.post("/api/train")
def train():
    body = request.get_json(force=True)
    epochs = max(1, min(300, int(body.get("epochs", 20))))
    ok = trainer.start(epochs, on_done=reset_custom, fast=bool(body.get("fast", True)))
    return jsonify(ok=ok, message=None if ok else "Training is already running")


@app.post("/api/train/stop")
def train_stop():
    return jsonify(ok=trainer.stop())


@app.get("/api/train/status")
def train_status():
    return jsonify({**trainer.status(), "custom_ready": (CUSTOM_MODEL / "config.json").exists()})


@app.post("/api/detect")
def detect():
    kind = request.form.get("model", "custom")
    conf = float(request.form.get("conf", 0.5))
    det = get_detector(kind)
    if det is None:
        return jsonify(error="The custom model has not been trained yet. Train it first."), 400
    img = Image.open(io.BytesIO(request.files["file"].read()))
    img = ImageOps.exif_transpose(img).convert("RGB")
    det.conf = conf
    with _det_lock:
        dets = det.detect(img)
    return jsonify(width=img.width, height=img.height,
                   detections=[{"label": n, "score": round(s, 3), "box": b} for n, s, b in dets])


if __name__ == "__main__":
    import os
    host = os.environ.get("OBJDET_HOST", "127.0.0.1")
    port = int(os.environ.get("OBJDET_PORT", "5000"))
    print(f"Open the UI at http://127.0.0.1:{port}", flush=True)
    app.run(host=host, port=port, threaded=True)
