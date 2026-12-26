# Detect-Mafia — Setup and User Guide

This guide covers installing Detect-Mafia on a Windows machine, using the app to label, train and test, the command-line tools, and troubleshooting. For deployment to a Raspberry Pi, see [edge/README.md](edge/README.md).

---

## Contents

1. [Requirements](#1-requirements)
2. [Installation](#2-installation)
3. [Launcher options](#3-launcher-options)
4. [Using the app](#4-using-the-app)
5. [Command-line tools](#5-command-line-tools)
6. [Deploying to a device](#6-deploying-to-a-device)
7. [Data management](#7-data-management)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Requirements

| | |
|---|---|
| OS | Windows 10 or 11 |
| Python | 3.10 or newer. If it is missing, the launcher tries to install it with `winget` |
| Disk | About 3 GB free |
| Internet | First run only, to install libraries and download the base model |
| Camera | Optional, for capturing photos and live testing |
| GPU | Not required |

---

## 2. Installation

Everything is automated by `start.ps1`. Use either option:

**Option A:** double-click **`start.bat`** in the project folder.

**Option B:** run from PowerShell:
```powershell
cd path\to\obj
.\start.ps1
```

The launcher is idempotent. Each step is skipped if it has already been done, so the same command is used for the first install and for every later launch.

| Step | What happens | First run | Later runs |
|---|---|---|---|
| 1. Python | Finds Python 3.10+ (or installs it with `winget`), creates a virtual environment in `.venv` | ~30 s | skipped |
| 2. Libraries | Installs PyTorch (CPU build) and the pinned packages in `requirements.txt` | 5–10 min | skipped |
| 3. Base model | Downloads RT-DETRv2 from Hugging Face into `models/rtdetr_v2_r18vd` (~80 MB) | ~1 min | skipped |
| 4. Port check | Reuses an already running server, or stops if the port is taken by another program | — | — |
| 5. Launch | Starts the server and opens **http://127.0.0.1:5000** in your default browser | ~15 s | ~15 s |

After the first run the machine can stay offline.

To stop the server, press **Ctrl+C** in the console window, or close it.

> **"running scripts is disabled on this system"**: Windows blocks unsigned PowerShell scripts by default. Use `start.bat`, which runs `start.ps1` with the execution policy bypassed for that one process only.

### Manual installation (optional)

If you prefer to set things up yourself:
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python download_model.py
.\.venv\Scripts\python app.py
```
Then open http://127.0.0.1:5000.

---

## 3. Launcher options

| Command | Effect |
|---|---|
| `.\start.ps1` | Set up if needed, start the server, open the browser |
| `.\start.ps1 -Port 5050` | Use a different port |
| `.\start.ps1 -NoBrowser` | Do not open the browser automatically |
| `.\start.ps1 -SetupOnly` | Install everything but do not start the server |
| `.\start.ps1 -Reinstall` | Reinstall all Python libraries (use this if an install was interrupted) |
| `.\start.ps1 -Lan` | Also serve on your local network and print the LAN address |

`start.bat` accepts the same options, for example `start.bat -Port 5050`.

---

## 4. Using the app

The UI has two tabs: **1 · Label** and **2 · Train & Test**. The typical workflow is: collect images, label them, train, then test.

### 4.1 Collect images (Label tab)

- **+ Add images**: choose image files, or drag and drop them onto the canvas.
- **📷 Capture from camera**: opens your webcam in a dialog.
  - Click the round shutter button or press **Space** to capture.
  - Each photo is uploaded straight into the image list, and thumbnails appear at the bottom of the dialog.
  - If you have more than one camera, choose it from the drop-down. The choice is remembered.
  - Click **Close** or press **Esc** when you are done.
- The first time you use the camera, the browser asks for permission. Click **Allow**.

**How many images?** Aim for **6–10 per object**, with different angles, distances, backgrounds and lighting. Variety matters more than quantity.

### 4.2 Label

1. Type a name in **Label for new boxes**, for example `bottle`. It stays set until you change it.
2. Select an image in the left sidebar.
3. Press the mouse button at one corner of the object, drag to the opposite corner and release. The box is drawn with its label and saved automatically.
4. Press **→** / **←** to go to the next or previous image, and repeat.

| Action | How |
|---|---|
| Select a box | Click it, or click its row in **Boxes in this image** |
| Delete a box | Select it and press **Delete**, or click ✕ in the list |
| Several objects in one image | Draw a box around each one |
| Several classes | Change the label before drawing; existing labels appear as clickable chips |
| Forgot to type a label | You will be prompted for one when you finish the box |
| Remove an image | **Delete this image** (also removes its boxes) |

![Label tab](docs/images/label.jpg)

Keep boxes **tight**: edge to edge, with no extra background. In the sidebar, a green "1 box" badge means the image is labelled and a red "unlabelled" badge means it still needs boxes.

### 4.3 Train (Train & Test tab)

1. Check the summary of labelled images, boxes and labels. Warnings appear if there are too few.
2. Set **Epochs**. 20 is a good default.
3. Leave **Fast mode** ticked unless you need the last bit of accuracy.
4. Click **Start training**. The progress bar and log update every epoch.
5. To finish early, click **Stop**. The model trained so far is still saved.

| Mode | Input size | What is trained | Relative speed |
|---|---|---|---|
| Fast (default) | 512 px | Encoder, decoder and head (backbone frozen) | ~2× |
| Full | 640 px | Whole model | 1× |

**How long?** In full mode, about 8 seconds per image per epoch on a typical laptop CPU. For example, 9 images × 20 epochs is about 25 minutes. Fast mode takes roughly half that.

**Reading the loss.** The loss starts in the hundreds and should fall steadily. Below about 10 the model usually works; 5–7 is good. When training ends, the log runs the model on each training image and prints what it found (for example `found: bottle 0.92`). A low loss only shows that the model fits the training images. Real performance has to be checked on new images.

Retraining replaces the previous custom model.

![Train & Test tab during training](docs/images/training.jpg)

### 4.4 Test

| Control | Use |
|---|---|
| **Choose image** | Run detection on an image file |
| **📷 Camera** | Capture one frame and run detection on it |
| **🎥 Live** | Continuous detection on the webcam feed, with boxes drawn over the video (~1.5–2 FPS on CPU). The dialog shows the current FPS, what is detected, and its own confidence slider |
| **Model** | *My model (custom)* for your classes, or *Original (80 COCO classes)* for the base model (person, car, phone, dog, …) |
| **Confidence** | Raise it (0.6–0.7) to suppress false positives; lower it (0.3) if nothing is detected |

In live mode, each frame takes about 0.6 s to process on CPU, so boxes trail fast movement by about half a second. Hold the object still for an accurate box.

Always test on **scenes the model has not seen**. If it fails in a particular setting, capture 3–4 more images there, label them and retrain.

---

## 5. Command-line tools

All tools run with the project's environment: `.\.venv\Scripts\python <script>`.

| Script | Purpose | Example |
|---|---|---|
| `detect.py` | Detect objects in an image, a video or the webcam | `.\.venv\Scripts\python detect.py --image photo.jpg` |
| | Use your trained model | `... detect.py --image photo.jpg --model models/custom` |
| | Video file | `... detect.py --video clip.mp4` |
| | Live webcam window (press `q` to quit) | `... detect.py --webcam` |
| | Confidence threshold | `... --conf 0.7` |
| `train.py` | Train without the UI, using `data/annotations.json` | `.\.venv\Scripts\python train.py --epochs 20` (add `--full` for full mode) |
| `export_onnx.py` | Export the trained model to ONNX for edge devices | `.\.venv\Scripts\python export_onnx.py --size 384` |
| `download_model.py` | Download or re-download the base model | `.\.venv\Scripts\python download_model.py` |
| `app.py` | Start the web server directly | `.\.venv\Scripts\python app.py` (set `OBJDET_PORT` / `OBJDET_HOST` to change the address) |

`detect.py --image` writes `<name>_detected.jpg` next to the input.

---

## 6. Deploying to a device

1. Export the model on the training machine:
   ```powershell
   .\.venv\Scripts\python export_onnx.py --size 384
   ```
   This writes `edge/model_384.onnx` and `edge/labels.json`. Use `--size 320` for more speed, or `--size 512` for more precise boxes.
2. Copy the `edge/` folder to a Raspberry Pi running 64-bit Raspberry Pi OS.
3. On the Pi:
   ```bash
   cd ~/objdet
   bash setup_pi.sh
   ```

The detector then starts on every boot. By default it drives GPIO17 high while an object is visible and saves annotated snapshots. Wiring, options (MQTT, IP cameras, target labels, cooldown) and maintenance commands are in **[edge/README.md](edge/README.md)**.

To test the edge detector on the laptop first:
```powershell
.\.venv\Scripts\python edge\edge_detect.py --show --gpio-pin 17
```
GPIO runs in simulation mode on a laptop and only prints ON/OFF.

---

## 7. Data management

| Location | Contents |
|---|---|
| `data/images/` | Uploaded and captured images |
| `data/annotations.json` | All boxes and labels |
| `models/custom/` | Your trained model |
| `models/rtdetr_v2_r18vd/` | Base model (re-downloadable) |

| Task | How |
|---|---|
| Back up | Copy `data/` and `models/custom/` |
| Start over | Stop the server, delete `data/` and `models/custom/`, run `start.bat` |
| Reset only the model | Delete `models/custom/`; images and labels are kept |
| Move to another PC | Copy the project folder **without `.venv`**, then run `start.bat`. Include `models/` to skip the download |

---

## 8. Troubleshooting

| Problem | Solution |
|---|---|
| `running scripts is disabled` | Use `start.bat` |
| "Python 3.10+ not found" | Install Python from [python.org](https://www.python.org/downloads/) with **"Add python.exe to PATH"** ticked, then rerun |
| Library installation fails | Check your internet connection, then run `.\start.ps1 -Reinstall` |
| "Port 5000 is used by another program" | `.\start.ps1 -Port 5050` |
| Browser does not open | Open http://127.0.0.1:5000 manually |
| Camera does not start | Allow access through the camera icon in the address bar; close other apps using the camera (Zoom, Teams, …); use Chrome or Edge |
| Camera unavailable when opened from a phone (`-Lan`) | Browsers allow camera access only on `localhost` or HTTPS. Uploading and testing still work |
| Training is slow | Keep Fast mode on and use 15–20 epochs |
| Model misses objects in new scenes | Add and label images from those scenes, then retrain |
| Model detects the wrong objects | Raise the confidence threshold; add images that contain the confusing objects together with the target, and box only the target |
| "The custom model has not been trained yet" | Train first, or choose *Original* in the Test tab |
| Something else | Check the console window running the server; errors are printed there |
