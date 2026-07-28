#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export PYTHONPATH="$ROOT/src"
"$PYTHON_BIN" -m compileall -q "$ROOT/src" "$ROOT/tests" "$ROOT/scripts"
"$PYTHON_BIN" -m switchdoor_state_eval validate-protocol
"$PYTHON_BIN" -m unittest discover -s "$ROOT/tests" -v
