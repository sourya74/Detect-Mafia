#!/usr/bin/env bash
# One-time setup on a Raspberry Pi:   bash setup_pi.sh
# Requires Raspberry Pi OS 64-bit (Bookworm or newer). Internet is needed for this setup only;
# afterwards the device runs fully offline.
#
# Custom detector arguments:
#   OBJDET_ARGS="--camera 0 --gpio-pin 27 --conf 0.6" bash setup_pi.sh
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
USER_NAME="$(whoami)"

echo "== 1/4 System packages =="
sudo apt-get update
sudo apt-get install -y python3-venv python3-gpiozero python3-lgpio libgl1

echo "== 2/4 Python environment =="
# --system-site-packages lets the venv use the system GPIO libraries (gpiozero / lgpio)
python3 -m venv --system-site-packages "$DIR/.venv"
"$DIR/.venv/bin/pip" install --upgrade pip
"$DIR/.venv/bin/pip" install -r "$DIR/requirements.txt"

echo "== 3/4 Quick test =="
"$DIR/.venv/bin/python" -c "import onnxruntime, cv2; print('onnxruntime', onnxruntime.__version__, '| opencv', cv2.__version__)"

echo "== 4/4 Auto-start service =="
ARGS="${OBJDET_ARGS:---camera 0 --gpio-pin 17 --save-dir $DIR/captures --cooldown 5}"
sudo tee /etc/systemd/system/objdet.service > /dev/null <<EOF
[Unit]
Description=Offline object detector
After=multi-user.target

[Service]
User=$USER_NAME
SupplementaryGroups=video gpio
WorkingDirectory=$DIR
ExecStart=$DIR/.venv/bin/python $DIR/edge_detect.py $ARGS
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable objdet.service
sudo systemctl restart objdet.service

echo
echo "Done. The detector now starts automatically on every boot."
echo "  Follow logs:      journalctl -u objdet -f"
echo "  Stop:             sudo systemctl stop objdet"
echo "  Change settings:  OBJDET_ARGS=\"--camera 0 --gpio-pin 27 --conf 0.6\" bash setup_pi.sh"
