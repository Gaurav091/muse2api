#!/usr/bin/env bash
# Stop the muse2api gateway and all associated Chromium browser processes cleanly.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"
cd "$ROOT"

# 1. Stop by recorded PID file if present
if [ -f data/gateway.pid ]; then
  PID=$(cat data/gateway.pid)
  if kill -0 "$PID" 2>/dev/null; then
    echo "Stopping muse2api gateway (PID $PID)..."
    kill -15 "$PID" 2>/dev/null || true
    sleep 0.5
    kill -9 "$PID" 2>/dev/null || true
  fi
  rm -f data/gateway.pid
fi

# 2. Kill any orphan muse2api Python processes
pkill -9 -f "python.*-m muse2api" 2>/dev/null || true
pkill -9 -f "auto_login.py" 2>/dev/null || true

# 3. Kill anything bound to gateway port 18610
lsof -ti :18610 2>/dev/null | xargs kill -9 2>/dev/null || true

# 4. Kill anything bound to browser CDP port 19210 and lingering browser renderers
lsof -tiTCP:19210 -sTCP:LISTEN 2>/dev/null | xargs kill -9 2>/dev/null || true
pkill -9 -f "remote-debugging-port=19210" 2>/dev/null || true
pkill -9 -f "Google Chrome.*browser-profile" 2>/dev/null || true
pkill -9 -f "Google Chrome Helper.*browser-profile" 2>/dev/null || true
for _i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
  if ! lsof -tiTCP:18610 -sTCP:LISTEN >/dev/null 2>&1 && ! lsof -tiTCP:19210 -sTCP:LISTEN >/dev/null 2>&1; then
    break
  fi
  lsof -tiTCP:18610 -sTCP:LISTEN 2>/dev/null | xargs kill -9 2>/dev/null || true
  lsof -tiTCP:19210 -sTCP:LISTEN 2>/dev/null | xargs kill -9 2>/dev/null || true
  sleep 0.3
done

# 5. Clear stale browser singleton locks
rm -f data/browser-profile/Singleton* 2>/dev/null || true

echo "Gateway stopped."
