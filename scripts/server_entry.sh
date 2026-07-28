#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || $# -eq 0 ]]; then
  cat <<'EOF'
Usage:
  PYTHON_BIN=/absolute/path/to/python \
    ./scripts/server_entry.sh /absolute/path/to/config/server.local.json

The script verifies the checkout, validates or creates prepared data, then runs
the frozen model pipeline. It never installs dependencies.
EOF
  exit 0
fi

if [[ $# -ne 1 ]]; then
  echo "Expected exactly one server.local.json path." >&2
  exit 2
fi

: "${PYTHON_BIN:?Set PYTHON_BIN to the configured absolute Python path.}"
if [[ "$PYTHON_BIN" != /* ]]; then
  echo "PYTHON_BIN must be absolute." >&2
  exit 2
fi

SERVER_JSON="$1"
if [[ "$SERVER_JSON" != /* || ! -f "$SERVER_JSON" ]]; then
  echo "server.local.json must be an existing absolute file." >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src"

"$PYTHON_BIN" "$ROOT/scripts/verify_package.py" --require-clean
"$PYTHON_BIN" -m switchdoor_state_eval validate-protocol

ALLOW_DOWNLOAD="$("$PYTHON_BIN" -c \
  'import sys; from pathlib import Path; from switchdoor_state_eval.backend import load_server_config; print(str(load_server_config(Path(sys.argv[1]))["network"]["allow_download_during_preflight"]).lower())' \
  "$SERVER_JSON")"
if [[ "$ALLOW_DOWNLOAD" == "true" ]]; then
  "$PYTHON_BIN" -m switchdoor_state_eval cache-model --server "$SERVER_JSON"
  echo "Model snapshot cached. Set allow_download_during_preflight=false, then rerun this script." >&2
  exit 3
fi

PREPARED_ROOT="$("$PYTHON_BIN" -c \
  'import sys; from pathlib import Path; from switchdoor_state_eval.backend import load_server_config; print(load_server_config(Path(sys.argv[1]))["prepared_root"])' \
  "$SERVER_JSON")"

if [[ -e "$PREPARED_ROOT" ]]; then
  "$PYTHON_BIN" -m switchdoor_state_eval audit --prepared "$PREPARED_ROOT"
else
  "$PYTHON_BIN" -m switchdoor_state_eval prepare --output "$PREPARED_ROOT"
  "$PYTHON_BIN" -m switchdoor_state_eval audit --prepared "$PREPARED_ROOT"
fi

"$PYTHON_BIN" -m switchdoor_state_eval run-all --server "$SERVER_JSON"
