#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ -x ".venv/bin/python" ]; then
  workbench_python=".venv/bin/python"
elif command -v python3.13 >/dev/null 2>&1; then
  workbench_python="python3.13"
elif command -v python3.12 >/dev/null 2>&1; then
  workbench_python="python3.12"
elif command -v python3 >/dev/null 2>&1; then
  workbench_python="python3"
else
  workbench_python="python"
fi

echo "Starting the Kev 2048 workbench. Press Ctrl+C here to stop it."
exec "$workbench_python" "workbench/live.py" --port-file ".local/workbench-port" --open-browser "$@"
