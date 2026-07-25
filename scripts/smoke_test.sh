#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: smoke_test.sh

Runs the dependency-free mock backend and strict parser smoke test. This is an
engineering wiring check only; it never loads Qwen and is not a result.
EOF
  exit 0
fi
if [[ "$#" -ne 0 ]]; then
  echo "ERROR: smoke_test.sh accepts no arguments; use --help" >&2
  exit 2
fi

PYTHONPATH="${EXPERIMENT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" \
  "${PYTHON_BIN}" -m switchdoor_mvp \
  --protocol "${EXPERIMENT_ROOT}/config/protocol.json" \
  mock-smoke
