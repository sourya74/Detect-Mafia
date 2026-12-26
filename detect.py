"""Offline object detection with RT-DETRv2 from the command line.

The model is loaded from ./models only; no network access is made.

Examples:
    python detect.py --image photo.jpg                 # writes photo_detected.jpg
    python detect.py --video clip.mp4                  # video file
    python detect.py --webcam                          # live webcam (press q to quit)
    python detect.py --image photo.jpg --conf 0.6
    python detect.py --image photo.jpg --model models/custom   # use your trained model
"""
import argparse
import os
import time
from pathlib import Path

# Never let Hugging Face go online
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

MODEL_DIR = Path(__file__).parent / "models" / "rtdetr_v2_r18vd"


class Detector:
    def __init__(self, model_dir=MODEL_DIR, conf=0.5):
        if not Path(model_dir).exists():
            raise SystemExit(f"Model not found: {model_dir}\nRun once first: python download_model.py")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForObjectDetection.from_pretrained(model_dir, local_files_only=True)
        self.model.to(self.device).eval()
        self.labels = self.model.config.id2label
        self.conf = conf
        torch.set_num_threads(max(1, os.cpu_count() or 1))

    @torch.inference_mode()
    def detect(self, image: Image.Image):
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        result = self.processor.post_process_object_detection(
            outputs, target_sizes=torch.tensor([(image.height, image.width)]), threshold=self.conf
        )[0]
        return [
            (self.labels[int(l)], float(s), [int(v) for v in b.tolist()])
            for s, l, b in zip(result["scores"], result["labels"], result["boxes"])
        ]


def color_for(name):
    rng = np.random.default_rng(abs(hash(name)) % (2**32))
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def draw(frame_bgr, detections):
    for name, score, (x1, y1, x2, y2) in detections:
        c = color_for(name)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), c, 2)
        text = f"{name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame_bgr, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), c, -1)
        cv2.putText(frame_bgr, text, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return frame_bgr


def run_image(det, path):
    img = Image.open(path).convert("RGB")
    t = time.time()
    dets = det.detect(img)
    print(f"{len(dets)} objects ({time.time() - t:.2f}s):")
    for name, score, box in dets:
        print(f"  {name:15s} {score:.2f}  {box}")
    out = draw(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), dets)
    out_path = Path(path).with_name(Path(path).stem + "_detected.jpg")
    cv2.imwrite(str(out_path), out)
    print(f"Saved: {out_path}")


def run_stream(det, source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {source}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.time()
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw(frame, det.detect(rgb))
        cv2.putText(frame, f"{1 / (time.time() - t):.1f} FPS", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Offline Object Detection (q = quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Offline object detection (RT-DETRv2)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", help="path to an image")
    g.add_argument("--video", help="path to a video file")
    g.add_argument("--webcam", action="store_true", help="use webcam 0")
    ap.add_argument("--conf", type=float, default=0.5, help="confidence threshold (0-1)")
    ap.add_argument("--model", default=str(MODEL_DIR),
                    help="model folder (default: base COCO model; use models/custom for your trained model)")
    args = ap.parse_args()

    det = Detector(model_dir=args.model, conf=args.conf)
    print(f"Model loaded on {det.device}")
    if args.image:
        run_image(det, args.image)
    elif args.video:
        run_stream(det, args.video)
    else:
        run_stream(det, 0)


if __name__ == "__main__":
    main()
