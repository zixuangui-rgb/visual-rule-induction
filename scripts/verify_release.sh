#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: verify_release.sh SERVER_CONFIG PREPARED_RELEASE MODEL_LOCK_DIR G0_G4_REPORT RELEASE_LOCK --adapter-source PATH [--adapter-source PATH ...]

Re-audits the formal prepared release, verifies the protocol-bound in-repository
decision record and scientific source hashes,
independently recomputes G0-G4 including G3T from fixed evidence and raw predictions, and
writes a new immutable release lock/signature. Existing output is never
overwritten.
EOF
  exit 0
fi
if [[ "$#" -lt 7 ]]; then
  echo "ERROR: use --help; required inputs and at least one adapter source are required" >&2
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SERVER_CONFIG="$1"
PREPARED_RELEASE="$2"
MODEL_LOCK_DIR="$3"
GATES_REPORT="$4"
RELEASE_LOCK="$5"
shift 5
ADAPTER_ARGS=()
while [[ "$#" -gt 0 ]]; do
  if [[ "$1" != "--adapter-source" || "$#" -lt 2 ]]; then
    echo "ERROR: remaining arguments must be --adapter-source PATH pairs" >&2
    exit 2
  fi
  ADAPTER_ARGS+=("--adapter-source" "$2")
  shift 2
done

PYTHONPATH="${EXPERIMENT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" \
  "${PYTHON_BIN}" -m switchdoor_mvp \
  --protocol "${EXPERIMENT_ROOT}/config/protocol.json" \
  --server "${SERVER_CONFIG}" \
  freeze-release \
  --release "${PREPARED_RELEASE}" \
  --model-lock-dir "${MODEL_LOCK_DIR}" \
  --gates-report "${GATES_REPORT}" \
  --output "${RELEASE_LOCK}" \
  "${ADAPTER_ARGS[@]}"
