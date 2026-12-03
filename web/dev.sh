#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${ROOT_DIR}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

echo "Starting QAM Web API (http://127.0.0.1:8000) & Frontend (http://localhost:5173)..."
"$PYTHON" -m uvicorn web.backend.app:app --host 127.0.0.1 --port 8000 &
API_PID=$!

(cd "${ROOT_DIR}/web/frontend" && npm run dev) &
WEB_PID=$!

cleanup() {
  kill "$API_PID" "$WEB_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait "$API_PID" "$WEB_PID"
