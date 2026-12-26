"""Standalone offline object detector for IoT devices such as the Raspberry Pi.

Requires: onnxruntime, opencv-python-headless, numpy   (PyTorch is NOT required)
Optional: gpiozero (LED / buzzer / relay), paho-mqtt (messages over the local network)

Examples:
    python edge_detect.py                              # webcam 0, model_384.onnx, console only
    python edge_detect.py --show                       # live preview window (needs a display)
    python edge_detect.py --gpio-pin 17                # drive GPIO17 high on detection
    python edge_detect.py --save-dir captures          # save annotated snapshots
    python edge_detect.py --mqtt-host 192.168.1.10     # publish JSON to a local MQTT broker
    python edge_detect.py --camera http://192.168.1.50:81/stream   # ESP32-CAM / IP camera
    python edge_detect.py --image test.jpg             # run on a single image
"""
import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------ detector
class EdgeDetector:
    def __init__(self, model_path, conf=0.5, threads=None, labels_path=None):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = threads or os.cpu_count() or 1
        self.sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.size = int(self.sess.get_inputs()[0].shape[2])
        labels_path = Path(labels_path or Path(model_path).with_name("labels.json"))
        self.labels = {int(k): v for k, v in json.loads(labels_path.read_text(encoding="utf-8")).items()}
        self.conf = conf

    def detect(self, frame_bgr):
        """frame_bgr: OpenCV image. Returns [(label, score, [x1, y1, x2, y2]), ...] in frame pixels."""
        h, w = frame_bgr.shape[:2]
        S = self.size
        img = cv2.resize(frame_bgr, (S, S), interpolation=cv2.INTER_AREA if w > S else cv2.INTER_LINEAR)
        x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        scores, boxes = self.sess.run(None, {self.input_name: x})
        scores, boxes = scores[0], boxes[0]          # (Q, C), (Q, 4) cx,cy,w,h normalised
        cls = scores.argmax(1)
        sc = scores[np.arange(len(cls)), cls]
        keep = sc >= self.conf
        if not keep.any():
            return []
        cls, sc, b = cls[keep], sc[keep], boxes[keep]
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                         b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) * [w, h, w, h]
        xyxy = np.clip(xyxy, 0, [w, h, w, h])
        # light NMS (RT-DETR rarely needs it, but it is a cheap guard against duplicates)
        idx = cv2.dnn.NMSBoxesBatched(
            [[float(a), float(b_), float(c - a), float(d - b_)] for a, b_, c, d in xyxy],
            sc.tolist(), cls.tolist(), self.conf, 0.7)
        idx = np.array(idx).flatten() if len(idx) else []
        out = [(self.labels.get(int(cls[i]), str(cls[i])), float(sc[i]), [int(v) for v in xyxy[i]]) for i in idx]
        return sorted(out, key=lambda d: -d[1])


def draw(frame, dets):
    for name, score, (x1, y1, x2, y2) in dets:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
        t = f"{name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), (0, 200, 255), -1)
        cv2.putText(frame, t, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return frame


# ------------------------------------------------------------------ actions
class GpioOutput:
    """Drive a pin high while an object is detected. Without gpiozero it only prints (for laptop testing)."""

    def __init__(self, pin, hold_seconds):
        self.hold = hold_seconds
        self.until = 0.0
        self.on = False
        self.dev = None
        if pin is None:
            return
        try:
            from gpiozero import OutputDevice
            self.dev = OutputDevice(pin)
            print(f"[gpio] GPIO{pin} ready")
        except Exception as e:  # noqa: BLE001
            print(f"[gpio] GPIO{pin} unavailable ({e.__class__.__name__}) -> simulation mode (print only)")
            self.pin = pin

    def update(self, detected):
        now = time.time()
        if detected:
            self.until = now + self.hold
        want = now < self.until
        if want != self.on:
            self.on = want
            if self.dev:
                self.dev.on() if want else self.dev.off()
            elif hasattr(self, "pin"):
                print(f"[gpio-sim] GPIO{self.pin} -> {'ON' if want else 'OFF'}")

    def close(self):
        if self.dev:
            self.dev.off()
            self.dev.close()


class MqttOut:
    def __init__(self, host, port, topic):
        self.client = None
        if not host:
            return
        try:
            import paho.mqtt.client as mqtt
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            self.client.connect_async(host, port)
            self.client.loop_start()
            self.topic = topic
            print(f"[mqtt] {host}:{port} topic '{topic}'")
        except Exception as e:  # noqa: BLE001
            print(f"[mqtt] disabled ({e})")
            self.client = None

    def send(self, payload):
        if self.client:
            self.client.publish(self.topic, json.dumps(payload), qos=0)

    def close(self):
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()


# ------------------------------------------------------------------ main loop
def open_camera(src, width, height):
    cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
    if str(src).isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # always read the latest frame, no backlog
    return cap


def run(args):
    det = EdgeDetector(args.model, args.conf, args.threads)
    print(f"Model: {Path(args.model).name} ({det.size}px)  labels: {list(det.labels.values())}  conf: {args.conf}")
    targets = set(args.target) if args.target else None

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"Could not open image: {args.image}")
        det.detect(frame)  # warm-up
        t = time.time()
        dets = det.detect(frame)
        print(f"{len(dets)} objects in {(time.time() - t) * 1000:.0f} ms")
        for d in dets:
            print(f"  {d[0]:12s} {d[1]:.2f} {d[2]}")
        out = Path(args.image).with_name(Path(args.image).stem + "_edge.jpg")
        cv2.imwrite(str(out), draw(frame, dets))
        print(f"Saved: {out}")
        return

    gpio = GpioOutput(args.gpio_pin, args.hold)
    mqtt = MqttOut(args.mqtt_host, args.mqtt_port, args.mqtt_topic)
    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    cap = open_camera(args.camera, args.width, args.height)
    last_alert, n, t_win, fails = 0.0, 0, time.time(), 0
    print("Running... (press Ctrl+C to stop)")
    try:
        while not stop["flag"]:
            ok, frame = cap.read()
            if not ok:
                fails += 1
                if fails % 20 == 1:
                    print("[camera] no frame, reconnecting...")
                time.sleep(0.5)
                if fails % 10 == 0:
                    cap.release()
                    cap = open_camera(args.camera, args.width, args.height)
                continue
            fails = 0

            dets = det.detect(frame)
            hits = [d for d in dets if targets is None or d[0] in targets]
            gpio.update(bool(hits))

            now = time.time()
            if hits and now - last_alert >= args.cooldown:
                last_alert = now
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                summary = ", ".join(f"{d[0]} {d[1]:.2f}" for d in hits)
                print(f"[{ts}] DETECTED: {summary}")
                mqtt.send({"time": ts, "device": args.device_name,
                           "detections": [{"label": d[0], "score": round(d[1], 3), "box": d[2]} for d in hits]})
                if save_dir:
                    fn = save_dir / f"{datetime.now():%Y%m%d_%H%M%S}.jpg"
                    cv2.imwrite(str(fn), draw(frame.copy(), hits))

            if args.show:
                cv2.imshow("edge detect (q = quit)", draw(frame, dets))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            n += 1
            if now - t_win >= 10:
                print(f"[stats] {n / (now - t_win):.1f} FPS")
                n, t_win = 0, now
    finally:
        cap.release()
        gpio.close()
        mqtt.close()
        if args.show:
            cv2.destroyAllWindows()
        print("Stopped.")


def main():
    sys.stdout.reconfigure(line_buffering=True)  # flush logs immediately (needed for systemd/journalctl)
    default_model = next(iter(sorted(HERE.glob("model_384.onnx")) or sorted(HERE.glob("model_*.onnx"))), None)
    ap = argparse.ArgumentParser(description="Offline edge object detector")
    ap.add_argument("--model", default=str(default_model) if default_model else None)
    ap.add_argument("--camera", default="0", help="0/1 (USB webcam index), stream URL or video file")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--target", nargs="*", help="only act on these labels (default: all)")
    ap.add_argument("--cooldown", type=float, default=5.0, help="minimum seconds between alerts / snapshots")
    ap.add_argument("--gpio-pin", type=int, default=None, help="BCM pin number, e.g. 17")
    ap.add_argument("--hold", type=float, default=2.0, help="seconds the pin stays on after the object disappears")
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--mqtt-host", default=None)
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--mqtt-topic", default="objdet/detections")
    ap.add_argument("--device-name", default=os.uname().nodename if hasattr(os, "uname") else "device")
    ap.add_argument("--show", action="store_true", help="show a live preview window")
    ap.add_argument("--image", default=None, help="run on a single image and exit")
    args = ap.parse_args()
    if not args.model or not Path(args.model).exists():
        sys.exit("ONNX model not found. On the training machine run: python export_onnx.py, then copy the edge/ folder.")
    run(args)


if __name__ == "__main__":
    main()
