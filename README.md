# Detect-Mafia

**Offline object detection you can train yourself.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-sourya74%2FDetect--Mafia-yellow)](https://huggingface.co/sourya74/Detect-Mafia)

Train a custom object detector on a handful of your own photos and run it **entirely offline**, on a laptop CPU or an IoT device such as a Raspberry Pi.

A browser-based tool covers the whole workflow. You capture or upload images, draw boxes, train with one click, and test on a live camera feed. The trained model can then be exported to ONNX and deployed to edge hardware that reacts to detections through GPIO or MQTT.

## Features

- **Offline by design.** After a one-time setup, nothing touches the network: no cloud APIs and no CDN assets.
- **Few-shot friendly.** Heavy data augmentation lets the model learn a new object from about 6–10 labelled images.
- **Complete workflow in the browser.** Label with a box-drawing canvas, capture from the webcam, train with live progress, and test on images or a live feed.
- **CPU only.** No GPU required for training, inference or deployment.
- **One-command setup.** `start.bat` installs everything and opens the UI.
- **Edge ready.** ONNX export, a standalone detector for Raspberry Pi with GPIO / MQTT / snapshot actions, and an auto-start service.

Built on [RT-DETRv2](https://huggingface.co/PekingU/rtdetr_v2_r18vd) (Apache-2.0), a real-time transformer-based detector, using Hugging Face Transformers.

## Screenshots

> The photos in these screenshots are stylised for privacy. The boxes and scores are real outputs of the trained model on the original photos.

**1. Label.** Upload or capture images, then draw a box around the object.

![Labelling an image in the browser UI](docs/images/label.jpg)

**2. Train.** One click, with live progress and a per-epoch log.

![Training in progress](docs/images/training.jpg)

**3. Test.** Run the trained model on an image...

![Detection result on an image](docs/images/test.jpg)

**...or on the live webcam feed.**

![Live detection on the webcam feed](docs/images/live.jpg)

## How training works

```mermaid
flowchart LR
    A[6–10 photos<br/>of your object] --> B[Draw boxes<br/>in the browser]
    B --> C[Augmentation<br/>4 random variants<br/>per image per epoch]
    C --> D[Fine-tune RT-DETRv2<br/>pre-trained on COCO]
    D --> E[models/custom]
    E --> F[Test in the UI<br/>image · camera · live]
    E --> G[export_onnx.py] --> H[Raspberry Pi<br/>GPIO · MQTT · snapshots]
```

**Starting from a pre-trained detector.** RT-DETRv2 already knows how to find objects in general from 80 COCO classes. Only its classification head is replaced with your labels, so a few examples are enough to adapt it.

**Augmentation turns a few photos into many.** Every epoch, each labelled image is randomly flipped, cropped, zoomed out, colour-shifted and rescaled. The boxes are transformed with it, so the model never sees exactly the same example twice:

![One labelled image and seven augmented training variants](docs/images/augmentation.jpg)

**Loss over a real run.** This run fine-tuned on 9 images of a single object on a laptop CPU. The loss falls from about 400 to about 6. Below about 10 the detections are already reliable on the training scenes:

![Training loss falling from 407 to 6 over 20 epochs](docs/images/training-loss.png)

## Quick start

**Windows:** double-click **`start.bat`**, or run:

```powershell
.\start.ps1
```

On the first run (5–10 minutes, internet required), the launcher installs Python dependencies into a local `.venv` and downloads the base model. Every run then starts the server and opens **http://127.0.0.1:5000**. After the first run, no internet connection is needed.

Then:

1. **Label.** Add or capture 6–10 images of your object and draw a box around it in each image.
2. **Train.** Click *Start training* (Fast mode, 20 epochs).
3. **Test.** Choose an image, capture a photo, or open *Live* to run detection on the webcam.

**Full installation and usage guide: [SETUP.md](SETUP.md)**

## Pre-trained demo model

A demo model trained with this toolkit (9 photos, one class: `bottle`) is published on Hugging Face at **[sourya74/Detect-Mafia](https://huggingface.co/sourya74/Detect-Mafia)**. It includes Transformers weights and ONNX exports. It is meant as an example; train your own model for your own objects.

## Deploy to a Raspberry Pi

```powershell
.\.venv\Scripts\python export_onnx.py --size 384     # on the training machine
```
```bash
bash setup_pi.sh                                     # on the Pi, inside the copied edge/ folder
```

The device then runs detection on every boot, using ONNX Runtime only (no PyTorch). It can drive a GPIO pin (LED, buzzer or relay), save snapshots and publish MQTT messages. See **[edge/README.md](edge/README.md)**.

## Project structure

```
├── start.bat / start.ps1    One-command setup and launch
├── SETUP.md                 Installation and user guide
├── requirements.txt         Pinned dependencies (training machine)
├── app.py                   Flask server: UI and REST API
├── static/index.html        Browser UI (no external assets)
├── train.py                 Fine-tuning with augmentation
├── detect.py                Command-line detection (image / video / webcam)
├── download_model.py        One-time base model download
├── export_onnx.py           ONNX export for edge devices
├── edge/                    Raspberry Pi deployment (detector, installer, guide)
├── docs/images/             Screenshots and figures used in the docs
├── models/                  Base and fine-tuned models   (generated, not in git)
└── data/                    Your images and annotations  (generated, not in git)
```

## How it works

- **Model.** RT-DETRv2 with a ResNet-18 backbone, pre-trained on COCO. It is an end-to-end transformer detector, so no anchor tuning is needed and NMS is rarely required.
- **Fine-tuning.** The classification head is re-initialised for your labels. Each epoch sees four augmented copies of every image: flip, box-preserving crop, zoom-out, colour jitter, greyscale and scale jitter. Training uses AdamW with warm-up and cosine decay. In Fast mode the input is 512 px and the backbone is frozen, which is about 2× faster on CPU.
- **Offline guarantee.** `HF_HUB_OFFLINE=1` and `local_files_only=True` mean models load only from `models/`.
- **Edge export.** The model is traced to ONNX (opset 17). Post-processing runs in NumPy and OpenCV, so the device needs only `onnxruntime`, `opencv-python-headless` and `numpy`.

### REST API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/images` | List images with their boxes, and all labels |
| POST | `/api/upload` | Upload images (`files` form field) |
| POST | `/api/annotations/<name>` | Save the boxes for an image |
| DELETE | `/api/images/<name>` | Delete an image and its boxes |
| POST | `/api/train` | Start training: `{"epochs": 20, "fast": true}` |
| POST | `/api/train/stop` | Stop training and keep the model trained so far |
| GET | `/api/train/status` | Progress, loss and log |
| POST | `/api/detect` | Detect objects (`file`, `model` = `custom` or `base`, `conf`) |

## Performance

These figures were measured on a laptop CPU (Intel, 8 threads) with a 9-image, single-class dataset.

| Runtime | Input | Latency | Detected | Mean box IoU vs labels |
|---|---|---|---|---|
| PyTorch (UI / API) | 640 px | ~550 ms | 9/9 | — |
| ONNX Runtime | 640 px | ~250 ms | 9/9 | 0.94 |
| ONNX Runtime | 512 px | ~187 ms | 9/9 | 0.91 |
| **ONNX Runtime (edge default)** | **384 px** | **~110 ms** | 9/9 | 0.81 |
| ONNX Runtime | 320 px | ~85 ms | 9/9 | 0.72 |

These numbers come from the training images, so they show deployment speed and the precision lost at smaller inputs, not generalisation. Raspberry Pi performance has not been measured; expect roughly 2–3 FPS on a Pi 5 at 384 px.

## Requirements

Windows 10/11, Python 3.10+ (installed automatically if missing), about 3 GB of disk space, and internet for the first run only. No GPU is required. For edge deployment: a Raspberry Pi 4 or 5 with 64-bit Raspberry Pi OS and a USB webcam.

## License

Detect-Mafia is released under the [Apache License 2.0](LICENSE). The base model, [PekingU/rtdetr_v2_r18vd](https://huggingface.co/PekingU/rtdetr_v2_r18vd), is also licensed under Apache-2.0.

## Acknowledgements

- [RT-DETRv2](https://github.com/lyuwenyu/RT-DETR) by Wenyu Lv et al.
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [ONNX Runtime](https://onnxruntime.ai/)
