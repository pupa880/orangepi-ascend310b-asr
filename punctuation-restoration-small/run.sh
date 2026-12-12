#!/usr/bin/env bash
# Run punctuation restoration in the uv project environment, or with an explicit interpreter.
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
if [ -n "${PUNC_PYTHON:-}" ]; then
  exec "${PUNC_PYTHON}" "${SCRIPT_DIR}/acl_punctuate.py" "$@"
fi
exec uv run --project "${SCRIPT_DIR}" --frozen python "${SCRIPT_DIR}/acl_punctuate.py" "$@"
