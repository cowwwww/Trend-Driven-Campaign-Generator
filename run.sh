#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d .venv ]; then python3 -m venv .venv; fi
.venv/bin/python -m pip install -r requirements.txt
if [ -f .env.local ]; then set -a; source .env.local; set +a; fi
exec .venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port "${PORT:-8000}"
