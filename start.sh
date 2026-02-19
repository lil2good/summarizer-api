#!/bin/bash
# Start the Smart Summarizer API
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PORT=${PORT:-4202}
export OLLAMA_URL=${OLLAMA_URL:-http://localhost:11434}
export OLLAMA_MODEL=${OLLAMA_MODEL:-qwen3:8b-q8_0}

# Kill any existing instance on the port
if lsof -ti:$PORT >/dev/null 2>&1; then
  echo "[summarizer] Stopping existing instance on port $PORT"
  kill $(lsof -ti:$PORT) 2>/dev/null || true
  sleep 1
fi

echo "[summarizer] Starting on port $PORT with model $OLLAMA_MODEL..."
exec node server.js
