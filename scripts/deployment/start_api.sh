#!/bin/bash
set -e

cd /workspace/medical-triage-poc

source /workspace/venv-api/bin/activate

exec python -m uvicorn src.api.main:app \
    --host 0.0.0.0 \
    --port 8000
