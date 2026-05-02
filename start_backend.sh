#!/usr/bin/env bash
set -e
python -m uvicorn backend.model_ws_server:app --host 0.0.0.0 --port 8000
