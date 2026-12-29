#!/bin/sh
# Start the operator application. Double-click in Finder, or run: sh launch_app.command
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "First run: creating the Python environment (needs Python 3.12 and internet access once)."
  python3.12 -m venv .venv && .venv/bin/python -m pip install --quiet -r requirements.lock.txt || { echo "Setup failed."; exit 1; }
fi
PORT="${1:-8765}"
( sleep 2; [ -n "$NO_BROWSER" ] || open "http://127.0.0.1:$PORT" ) &
PYTHONPATH=src exec .venv/bin/python -m drone_nav.operator_app --port "$PORT"
