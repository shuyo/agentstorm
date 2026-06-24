#!/usr/bin/env bash
set -euo pipefail

# === Edit these three for your project ===
INSTALL_CMD="[ -d .venv ] || uv venv .venv --python \"$HOME/.local/bin/python3.12.exe\"; uv pip install --python .venv/Scripts/python.exe -e \".[dev]\""
VERIFY_CMD="./.venv/Scripts/python.exe -m pytest -q"
START_CMD="./.venv/Scripts/python.exe -m uvicorn brainstorm.web.app:app --reload"
# =========================================

echo "==> Working directory: $(pwd)"

echo "==> Installing dependencies"
eval "${INSTALL_CMD}"

echo "==> Verifying baseline"
eval "${VERIFY_CMD}"

if [ "${RUN_START_COMMAND:-0}" = "1" ] && [ -n "${START_CMD}" ]; then
  echo "==> Starting"
  eval "${START_CMD}"
else
  echo "==> Start command (run manually): ${START_CMD:-<none>}"
fi
