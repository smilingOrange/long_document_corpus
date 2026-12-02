#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/.cache/huggingface /workspace/.cache/torch /workspace/.cache/tmp /workspace/outputs

uvicorn server:app --host 0.0.0.0 --port 8000 &
SERVER_PID=$!

echo "[startup] Waiting for Vecalign + LaBSE H100 workers to initialize and warm up..."
until python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" >/dev/null 2>&1; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[error] FastAPI server exited unexpectedly during startup." >&2
    exit 1
  fi
  sleep 2
done

echo "[startup] Server healthy. Launching cloudflared tunnel..."
if [[ -n "${CLOUDFLARE_TUNNEL_TOKEN:-}" ]]; then
  cloudflared tunnel --no-autoupdate run --token "${CLOUDFLARE_TUNNEL_TOKEN}" &
else
  cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000 2>&1 | tee /workspace/cloudflared_vecalign.log &
fi
TUNNEL_PID=$!

trap 'kill -TERM "$TUNNEL_PID" "$SERVER_PID" 2>/dev/null || true' SIGINT SIGTERM
wait -n "$SERVER_PID" "$TUNNEL_PID"