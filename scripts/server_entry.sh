#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  server_entry.sh SERVER_CONFIG MODULE:FACTORY preparation [--adapter-source PATH ...] [--resume]
  server_entry.sh SERVER_CONFIG MODULE:FACTORY formal RELEASE_LOCK [--adapter-source PATH ...] [--resume]

Runs one strictly ordered phase through a stage adapter. The repository default
is switchdoor_mvp.reference_adapter:build_handlers. Pass every imported custom
adapter helper with --adapter-source. Missing handlers, stale signatures,
undeclared source files, or prior blocker reports fail closed.
EOF
  exit 0
fi
if [[ "$#" -lt 3 ]]; then
  echo "usage: $0 SERVER_CONFIG MODULE:FACTORY preparation [--resume]" >&2
  echo "   or: $0 SERVER_CONFIG MODULE:FACTORY formal RELEASE_LOCK [--resume]" >&2
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SERVER_CONFIG="$1"
STAGE_ADAPTER="$2"
PHASE="$3"
shift 3

if [[ "${PHASE}" == "preparation" ]]; then
  PYTHONPATH="${EXPERIMENT_ROOT}:${EXPERIMENT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" -m switchdoor_mvp \
    --protocol "${EXPERIMENT_ROOT}/config/protocol.json" \
    --server "${SERVER_CONFIG}" \
    run-phase \
    --phase preparation \
    --adapter "${STAGE_ADAPTER}" \
    --auto \
    "$@"
elif [[ "${PHASE}" == "formal" ]]; then
  if [[ "$#" -lt 1 ]]; then
    echo "formal phase requires RELEASE_LOCK" >&2
    exit 2
  fi
  RELEASE_LOCK="$1"
  shift
  PYTHONPATH="${EXPERIMENT_ROOT}:${EXPERIMENT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" -m switchdoor_mvp \
    --protocol "${EXPERIMENT_ROOT}/config/protocol.json" \
    --server "${SERVER_CONFIG}" \
    run-phase \
    --phase formal \
    --adapter "${STAGE_ADAPTER}" \
    --release-lock "${RELEASE_LOCK}" \
    --auto \
    "$@"
else
  echo "phase must be preparation or formal" >&2
  exit 2
fi
