#!/usr/bin/env bash
# Nano has the same seven graph names as the shared compiler workflow.
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ONNX_DIR="${ONNX_DIR:-${SCRIPT_DIR}/onnx}"
export OM_DIR="${OM_DIR:-${SCRIPT_DIR}/om}"
export LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
# CANN defaults to eight Python workers, which can exhaust a desktop's RAM.
export TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-1}"
exec bash "${SCRIPT_DIR}/../cohere-transcribe-2/compile_om.sh" "$@"
