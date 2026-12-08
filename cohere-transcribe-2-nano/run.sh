#!/usr/bin/env bash
# Run in the uv project environment, or an explicitly selected interpreter.
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
if [ -n "${COHERE_PYTHON:-}" ]; then
  exec "${COHERE_PYTHON}" "${SCRIPT_DIR}/acl_cohere.py" "$@"
fi
exec uv run --project "${SCRIPT_DIR}" --locked python "${SCRIPT_DIR}/acl_cohere.py" "$@"
