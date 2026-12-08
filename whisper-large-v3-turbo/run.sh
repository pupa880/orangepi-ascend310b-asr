#!/usr/bin/env bash
set -e
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /usr/local/Ascend/cann-8.5.0/set_env.sh
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec "$project_dir/venv/bin/python" "$project_dir/ascend_whisper.py" "$@"
