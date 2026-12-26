"""Fine-tune RT-DETRv2 on a handful of labelled images (runs on CPU).

The web UI (app.py) runs this in a background thread. It can also be run directly:
    python train.py --epochs 20          # fast mode (512px, frozen backbone)
    python train.py --epochs 20 --full   # full mode (640px, whole model)
"""
import argparse
import json
import math
import os
import random
import threading
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from PIL import Image, ImageEnhance, ImageOps
from transformers import AutoImageProcessor, AutoModelForObjectDetection

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
IMG_DIR = DATA_DIR / "images"
ANN_FILE = DATA_DIR / "annotations.json"
BASE_MODEL = ROOT / "models" / "rtdetr_v2_r18vd"
CUSTOM_MODEL = ROOT / "models" / "custom"

COPIES_PER_EPOCH = 4  # augmented copies of each image per epoch
BATCH_SIZE = 2        # safe for 8 GB RAM
FAST_SIZE = 512       # input resolution in fast mode


def load_annotations():
    if ANN_FILE.exists():
        return json.loads(ANN_FILE.read_text(encoding="utf-8"))
    return {}


def save_annotations(ann):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ANN_FILE.write_text(json.dumps(ann, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- augmentation
def augment(img, boxes):
    """img: PIL RGB, boxes: list of (label, x, y, w, h) in pixels. Boxes are transformed with the image."""
    W, H = img.size
    boxes = [list(b) for b in boxes]

    # 1) horizontal flip
    if random.random() < 0.5:
        img = ImageOps.mirror(img)
        for b in boxes:
            b[1] = W - b[1] - b[3]

    # 2) random crop that keeps every box inside (zoom-in)
    if random.random() < 0.7:
        ux1 = min(b[1] for b in boxes)
        uy1 = min(b[2] for b in boxes)
        ux2 = max(b[1] + b[3] for b in boxes)
        uy2 = max(b[2] + b[4] for b in boxes)
        cx1 = int(random.uniform(0, max(0, ux1)))
        cy1 = int(random.uniform(0, max(0, uy1)))
        cx2 = int(random.uniform(min(W, ux2), W))
        cy2 = int(random.uniform(min(H, uy2), H))
        if cx2 - cx1 > 16 and cy2 - cy1 > 16:
            img = img.crop((cx1, cy1, cx2, cy2))
            for b in boxes:
                b[1] -= cx1
                b[2] -= cy1
            W, H = img.size

    # 3) zoom-out: paste onto a larger canvas (teaches smaller objects)
    if random.random() < 0.3:
        f = random.uniform(1.2, 2.0)
        nW, nH = int(W * f), int(H * f)
        fill = tuple(int(c) for c in img.resize((1, 1)).getpixel((0, 0)))
        canvas = Image.new("RGB", (nW, nH), fill)
        ox, oy = random.randint(0, nW - W), random.randint(0, nH - H)
        canvas.paste(img, (ox, oy))
        img = canvas
        for b in boxes:
            b[1] += ox
            b[2] += oy
        W, H = img.size

    # 4) colour jitter
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.65, 1.35))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.7, 1.3))
    img = ImageEnhance.Color(img).enhance(random.uniform(0.6, 1.4))
    if random.random() < 0.1:
        img = ImageOps.grayscale(img).convert("RGB")

    # 5) scale jitter
    if random.random() < 0.5:
        s = random.uniform(0.6, 1.0)
        img = img.resize((max(32, int(W * s)), max(32, int(H * s))))
        for b in boxes:
            b[1:] = [v * s for v in b[1:]]

    # clip
    W, H = img.size
    out = []
    for lab, x, y, w, h in boxes:
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        if x2 - x1 > 2 and y2 - y1 > 2:
            out.append((lab, x1, y1, x2 - x1, y2 - y1))
    return img, out


# ---------------------------------------------------------------- trainer
class Trainer:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"running": False, "epoch": 0, "epochs": 0, "step": 0, "steps": 0,
                      "loss": None, "log": [], "error": None, "finished_at": None}

    def _log(self, msg):
        print(msg, flush=True)
        with self.lock:
            self.state["log"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
            self.state["log"] = self.state["log"][-200:]

    def status(self):
        with self.lock:
            return dict(self.state, log=list(self.state["log"]))

    def start(self, epochs, on_done=None, fast=True):
        with self.lock:
            if self.state["running"]:
                return False
            self.state.update(running=True, epoch=0, epochs=epochs, step=0, steps=0,
                              loss=None, log=[], error=None, finished_at=None)
        threading.Thread(target=self._run_safe, args=(epochs, on_done, fast), daemon=True).start()
        return True

    def stop(self):
        with self.lock:
            if self.state["running"]:
                self.state["stop"] = True
                return True
        return False

    def _run_safe(self, epochs, on_done, fast):
        try:
            self.run(epochs, fast=fast)
            if on_done:
                on_done()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self._log(f"ERROR: {e}")
            with self.lock:
                self.state["error"] = str(e)
        finally:
            with self.lock:
                self.state["running"] = False
                self.state["finished_at"] = time.time()

    def run(self, epochs, fast=True):
        with self.lock:
            self.state["stop"] = False
        ann = load_annotations()
        items = []
        for fname, boxes in ann.items():
            p = IMG_DIR / fname
            if p.exists() and boxes:
                items.append((p, [(b["label"], b["x"], b["y"], b["w"], b["h"]) for b in boxes]))
        if not items:
            raise RuntimeError("No labelled images found. Draw boxes on your images first.")

        labels = sorted({b[0] for _, bs in items for b in bs})
        id2label = {i: l for i, l in enumerate(labels)}
        label2id = {l: i for i, l in id2label.items()}
        self._log(f"{len(items)} images, classes: {', '.join(labels)}")

        torch.set_num_threads(max(1, os.cpu_count() or 1))
        processor = AutoImageProcessor.from_pretrained(BASE_MODEL, local_files_only=True)
        model = AutoModelForObjectDetection.from_pretrained(
            BASE_MODEL, local_files_only=True, id2label=id2label, label2id=label2id,
            ignore_mismatched_sizes=True,
        )
        model.train()

        if fast:
            # Fast mode: smaller input + frozen backbone -> roughly 2x faster on CPU
            processor.size = {"height": FAST_SIZE, "width": FAST_SIZE}
            for n, p in model.named_parameters():
                if "backbone" in n:
                    p.requires_grad_(False)
            self._log(f"Fast mode: {FAST_SIZE}px input, backbone frozen")
        else:
            self._log("Full mode: 640px input, training the whole model")

        backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
        rest = [p for n, p in model.named_parameters() if "backbone" not in n]
        groups = [{"params": rest, "lr": 1e-4}]
        if backbone:
            groups.append({"params": backbone, "lr": 1e-5})
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)

        images = [(Image.open(p).convert("RGB"), bs) for p, bs in items]
        per_epoch = len(images) * COPIES_PER_EPOCH
        steps_per_epoch = math.ceil(per_epoch / BATCH_SIZE)
        total = steps_per_epoch * epochs
        warmup = min(20, total // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / max(1, warmup) if s < warmup
            else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))) * 0.95 + 0.05)
        with self.lock:
            self.state["steps"] = total

        step, t0 = 0, time.time()
        for ep in range(1, epochs + 1):
            pool = [i for i in range(len(images)) for _ in range(COPIES_PER_EPOCH)]
            random.shuffle(pool)
            ep_losses = []
            for bi in range(0, len(pool), BATCH_SIZE):
                batch_imgs, batch_anns = [], []
                for k, idx in enumerate(pool[bi:bi + BATCH_SIZE]):
                    img, bs = augment(*images[idx])
                    if not bs:  # augmentation cropped every box away; use the original
                        img, bs = images[idx]
                    batch_imgs.append(img)
                    batch_anns.append({"image_id": k, "annotations": [
                        {"bbox": [x, y, w, h], "category_id": label2id[l], "area": w * h, "iscrowd": 0}
                        for l, x, y, w, h in bs]})
                enc = processor(images=batch_imgs, annotations=batch_anns, return_tensors="pt")
                out = model(pixel_values=enc["pixel_values"], labels=enc["labels"])
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                ep_losses.append(out.loss.item())
                with self.lock:
                    self.state.update(step=step, epoch=ep, loss=round(out.loss.item(), 4))
                    stop = self.state.get("stop")
                if stop:
                    break
            if stop:
                self._log(f"Stopped at epoch {ep}. Saving the model trained so far...")
                break
            eta = (time.time() - t0) / step * (total - step)
            self._log(f"epoch {ep}/{epochs}  loss {sum(ep_losses) / len(ep_losses):.3f}  "
                      f"(~{int(eta // 60)}m {int(eta % 60)}s left)")

        CUSTOM_MODEL.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(CUSTOM_MODEL)
        processor.save_pretrained(CUSTOM_MODEL)
        self._log(f"Model saved: {CUSTOM_MODEL}  (total {int(time.time() - t0)}s)")

        # sanity check: what the model sees on the training images
        model.eval()
        with torch.inference_mode():
            for p, bs in items:
                img = Image.open(p).convert("RGB")
                enc = processor(images=img, return_tensors="pt")
                res = processor.post_process_object_detection(
                    model(**enc), target_sizes=torch.tensor([(img.height, img.width)]), threshold=0.4)[0]
                found = [f"{id2label[int(l)]} {s:.2f}" for s, l in zip(res["scores"], res["labels"])]
                self._log(f"check {p.name}: labelled {len(bs)} | found: {', '.join(found) or 'nothing'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fine-tune RT-DETRv2 on data/annotations.json")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--full", action="store_true", help="640px + whole model (slower, slightly better)")
    args = ap.parse_args()
    t = Trainer()
    t.run(args.epochs, fast=not args.full)
