#!/usr/bin/env bash
set -e
echo "[1/4] Installing Raspberry Pi 4 system audio, I2C & OpenBLAS dependencies..."
sudo apt-get update -y
sudo apt-get install -y i2c-tools libportaudio2 libopenblas0-pthread python3-rpi.gpio curl git 2>/dev/null || true

echo "[2/4] Installing cloudflared for public HTTPS + GitHub Pages 24/7 sync..."
if ! command -v cloudflared >/dev/null 2>&1; then
  CF_ARCH=$([ "$(uname -m)" = "armv7l" ] && echo "armhf" || echo "arm64")
  sudo curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${CF_ARCH}" -o /usr/local/bin/cloudflared
  sudo chmod +x /usr/local/bin/cloudflared
fi

echo "[3/4] Creating/updating Python virtual environment..."
[ -d .venv ] || python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --upgrade pip -q
pip install -q -r requirements.txt

echo "[4/4] Setup complete! Copy .env.example to .env and run: bash run_pi.sh"
