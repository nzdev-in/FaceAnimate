#!/usr/bin/env bash
# FaceMotion setup for macOS / Linux (CPU or Apple Silicon, free)
set -e
cd "$(dirname "$0")"

command -v git >/dev/null || { echo "[X] git not installed"; exit 1; }
command -v ffmpeg >/dev/null || { echo "[X] ffmpeg not installed (mac: brew install ffmpeg | ubuntu: sudo apt install ffmpeg)"; exit 1; }

PY=""
for c in python3.10 python3.9 python3.11 python3; do
  if command -v $c >/dev/null; then PY=$c; break; fi
done
[ -z "$PY" ] && { echo "[X] Python 3.10 not found"; exit 1; }
echo "Using $PY"

[ -d venv ] || $PY -m venv venv
source venv/bin/activate
pip install --upgrade pip

[ -d LivePortrait ] || git clone https://github.com/KwaiVGI/LivePortrait

if [[ "$(uname)" == "Darwin" ]]; then
  pip install torch torchvision torchaudio
  REQ=LivePortrait/requirements_macOS.txt
else
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
  REQ=LivePortrait/requirements_base.txt
fi
[ -f "$REQ" ] || REQ=LivePortrait/requirements.txt
pip install -r "$REQ"
pip install onnxruntime flask requests huggingface_hub

python download_weights.py
echo
echo "Setup complete. Start the app with:  ./run.sh"
