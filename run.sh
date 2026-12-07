#!/bin/bash
# Serves API + built dashboard on http://127.0.0.1:8000 (dev UI with hot reload: cd frontend && npm run dev -> :5173)
cd "$(dirname "$0")"; exec uv run uvicorn server.app:app --host 127.0.0.1 --port 8000
