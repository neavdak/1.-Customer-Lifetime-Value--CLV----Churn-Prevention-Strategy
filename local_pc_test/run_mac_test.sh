#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON_BIN=""
for candidate in /opt/homebrew/bin/python3.12 python3.12 python3.11 python3.10; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v "$candidate")"
    break
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "ERROR: Python 3.10, 3.11, or 3.12 is required for TensorFlow on macOS (found default python3: $(python3 --version 2>&1 || true))." >&2
  exit 1
fi

echo "=== [Local Mac Test] Using Python: $PYTHON_BIN ($("$PYTHON_BIN" --version)) ==="

if [ ! -d "$SCRIPT_DIR/.venv" ]; then
  "$PYTHON_BIN" -m venv "$SCRIPT_DIR/.venv"
fi
source "$SCRIPT_DIR/.venv/bin/activate"

pip install --upgrade pip
pip install -r "$SCRIPT_DIR/requirements_mac.txt"

python "$SCRIPT_DIR/run_local_test.py" "$@"

echo "=== [Local Mac Test] Done! Outputs saved under: $SCRIPT_DIR/outputs/ ==="
