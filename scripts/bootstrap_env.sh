#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: bootstrap_env.sh --execute

Installs this local package without dependencies using PYTHON_BIN (default:
python3). It deliberately does not install Torch or CUDA-dependent packages.
No action is taken without the explicit --execute flag.
EOF
  exit 0
fi
if [[ "${1:-}" != "--execute" || "$#" -ne 1 ]]; then
  echo "ERROR: read --help, then pass exactly --execute" >&2
  exit 2
fi

# Torch is intentionally installed by the server operator because its wheel
# must match the server CUDA runtime.  This installs only the local package;
# use the server runbook to install compatible optional dependencies.
"${PYTHON_BIN}" -m pip install --no-deps --editable "${EXPERIMENT_ROOT}"
