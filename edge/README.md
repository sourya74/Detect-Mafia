# Edge Deployment (Raspberry Pi / IoT)

Run your trained detector on a small device, fully offline. Copy this entire folder to the device. The device runs ONNX Runtime only, so it does not need PyTorch.

## How it works

```
Camera ──► edge_detect.py (ONNX model) ──► object detected?
                                              ├─ GPIO pin high (LED / buzzer / relay)
                                              ├─ console log
                                              ├─ annotated snapshot saved
                                              └─ MQTT message on the local network
```

## Hardware

| Part | Notes |
|---|---|
| Raspberry Pi 4 or 5 (4 GB is enough) | Use **64-bit Raspberry Pi OS** (Bookworm or newer) |
| Any USB webcam | ESP32-CAM or IP camera streams also work through `--camera <url>` |
| LED, buzzer or relay module (optional) | Connect to GPIO17 by default |

```
LED:    GPIO17 (pin 11) ──[330 Ω]──►|── GND (pin 9)
Relay / buzzer module:  IN → GPIO17   VCC → 5V (pin 2)   GND → GND
```

## Folder contents

| File | Purpose |
|---|---|
| `edge_detect.py` | The detector: camera loop, detection, GPIO / MQTT / snapshot actions |
| `model_384.onnx` | Exported model at 384 px (default) |
| `model_320.onnx` | Exported model at 320 px: faster, less precise boxes |
| `labels.json` | Class names |
| `requirements.txt` | Device dependencies (onnxruntime, opencv-python-headless, numpy, paho-mqtt) |
| `setup_pi.sh` | One-command install and auto-start service |

The `.onnx` files are created by `export_onnx.py` on the training machine (see [Updating the model](#updating-the-model)).

## Setup

1. Copy this folder to the Pi, for example `scp -r edge pi@<pi-ip>:~/objdet`.
2. On the Pi:
   ```bash
   cd ~/objdet
   bash setup_pi.sh
   ```
   The script installs dependencies, runs a quick check, and registers a `systemd` service that starts the detector on every boot and restarts it if it crashes. Internet is only needed for this step.

To use different detector options, pass them when you run the setup:
```bash
OBJDET_ARGS="--camera 0 --gpio-pin 27 --conf 0.6" bash setup_pi.sh
```

## Daily use

| Task | Command |
|---|---|
| Follow live logs | `journalctl -u objdet -f` |
| Stop / start | `sudo systemctl stop objdet` / `sudo systemctl start objdet` |
| Watch with a preview window | `sudo systemctl stop objdet`, then `.venv/bin/python edge_detect.py --show` |
| Test a single image | `.venv/bin/python edge_detect.py --image photo.jpg` |

## Options

| Option | Default | Description |
|---|---|---|
| `--model PATH` | `model_384.onnx` | ONNX model to load |
| `--camera SRC` | `0` | Webcam index, stream URL or video file |
| `--width`, `--height` | `640`, `480` | Requested webcam resolution |
| `--conf` | `0.5` | Minimum confidence |
| `--target LABEL ...` | all labels | Only trigger actions for these labels |
| `--gpio-pin N` | off | BCM pin to drive high while an object is detected |
| `--hold SEC` | `2` | Seconds the pin stays on after the object disappears |
| `--cooldown SEC` | `5` | Minimum seconds between alerts and snapshots |
| `--save-dir DIR` | off | Save annotated snapshots |
| `--mqtt-host HOST` | off | Publish detections as JSON to an MQTT broker |
| `--mqtt-port`, `--mqtt-topic` | `1883`, `objdet/detections` | MQTT settings |
| `--threads N` | all cores | ONNX Runtime threads |
| `--show` | off | Live preview window (needs a display) |
| `--image PATH` | | Run once on an image and exit |

MQTT payload example:
```json
{"time": "2026-12-26 08:28:41", "device": "raspberrypi",
 "detections": [{"label": "bottle", "score": 0.83, "box": [502, 200, 714, 507]}]}
```

Without `gpiozero`, such as on a laptop, the GPIO output runs in simulation mode and only prints state changes. That makes it possible to test the whole pipeline before deploying.

## Updating the model

After retraining on the training machine:
```powershell
.\.venv\Scripts\python export_onnx.py --size 384
```
Copy the new `edge/model_384.onnx` and `edge/labels.json` to the device, then run `sudo systemctl restart objdet`.

## Performance

These numbers were measured on a laptop CPU (Intel, ONNX Runtime) with the sample dataset:

| Model | Latency | Result on 9 test images |
|---|---|---|
| 640 px | ~250 ms (4 FPS) | 9/9 detected, mean box IoU 0.94 |
| 512 px | ~187 ms (5 FPS) | 9/9 detected, mean box IoU 0.91 |
| **384 px (default)** | **~110 ms (9 FPS)** | 9/9 detected, mean box IoU 0.81 |
| 320 px | ~85 ms (12 FPS) | 9/9 detected, mean box IoU 0.72 |

A Raspberry Pi will be slower. Expect roughly 2–3 FPS on a Pi 5 and about 1 FPS on a Pi 4 (estimates, not measured). The detector prints the actual frame rate every 10 seconds as a `[stats]` line in the log. Dynamic INT8 quantisation was tried and was slower on x86, so it is not used.
