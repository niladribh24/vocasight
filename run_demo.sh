#!/usr/bin/env bash
# Starts the backend and the frontend together (macOS / Linux). Ctrl+C stops both.
cd "$(dirname "$0")"
PY=.venv/bin/python; [ -x "$PY" ] || PY=python3
$PY -m uvicorn backend.main:app --port 8000 &
BACK=$!
trap "kill $BACK" EXIT
cd frontend && npm run dev
