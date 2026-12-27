#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export XDG_RUNTIME_DIR="/run/user/$(id -u)"

if [ -f .venv/bin/activate ]; then source .venv/bin/activate
elif [ -f venv/bin/activate ]; then source venv/bin/activate
fi

if command -v cloudflared >/dev/null 2>&1; then
  python3 cloud_sync.py &
  CLOUD_PID=$!
  trap "kill $CLOUD_PID 2>/dev/null || true" EXIT INT TERM
fi

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 app.py
