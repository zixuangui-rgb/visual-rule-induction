#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || $# -eq 0 ]]; then
  cat <<'EOF'
Usage:
  PYTHON_BIN=/absolute/path/to/python ./scripts/bootstrap_env.sh --execute

Installs only this repository as an editable package with --no-deps.
It deliberately does not install Torch/CUDA/Transformers; the server operator
must select versions compatible with the actual CUDA stack.
EOF
  exit 0
fi

if [[ "$1" != "--execute" ]]; then
  echo "Refusing to install without exact --execute." >&2
  exit 2
fi

: "${PYTHON_BIN:?Set PYTHON_BIN to an absolute server Python path.}"
if [[ "$PYTHON_BIN" != /* ]]; then
  echo "PYTHON_BIN must be absolute." >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$PYTHON_BIN" -m pip install --no-deps --editable "$ROOT"
"$PYTHON_BIN" -c 'import switchdoor_state_eval; print(switchdoor_state_eval.__version__)'
