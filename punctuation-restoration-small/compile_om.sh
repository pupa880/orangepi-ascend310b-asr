#!/usr/bin/env bash
# Cross-compilation script for Horizon-Labs/punctuation-restoration-small (Ascend 310B1, CANN 8.5.0).
# Compiles static seq_len=512 ModernBERT backbone with --precision_mode=force_fp16 --disable_reuse_memory=1.
# Override CANN_ENV / CANN_PY311_DIR / SOC_VERSION / ONNX_DIR / OM_DIR via environment variables.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
if [ -n "${CANN_PY311_DIR:-}" ]; then
  export PATH="${CANN_PY311_DIR}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CANN_PY311_DIR}/lib:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="${CANN_PY311_DIR}/lib/python3.11/site-packages:${PYTHONPATH:-}"
fi

# Limit parallel TE compiler workers for safe desktop memory usage
export TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-1}"

if [ -f "${CANN_ENV}" ]; then
  # shellcheck disable=SC1090
  source "${CANN_ENV}"
fi
set -u

SOC_VERSION="${SOC_VERSION:-Ascend310B1}"
ONNX_DIR="${ONNX_DIR:-${SCRIPT_DIR}/onnx}"
OM_DIR="${OM_DIR:-${SCRIPT_DIR}/om}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
SEQ_LEN="${SEQ_LEN:-512}"
NAME="punc_s${SEQ_LEN}"
mkdir -p "${OM_DIR}" "${LOG_DIR}"

IN_ONNX="${ONNX_DIR}/${NAME}.onnx"
OUT_PREFIX="${OM_DIR}/${NAME}"
LOG_FILE="${LOG_DIR}/atc_${NAME}.log"

if [ ! -f "${IN_ONNX}" ]; then
  echo "ERROR: missing ${IN_ONNX}" >&2
  exit 1
fi

echo "=== Compiling ${NAME} for ${SOC_VERSION} (force_fp16, disable_reuse_memory=1, TE_PARALLEL_COMPILER=${TE_PARALLEL_COMPILER}) ==="
t0=$(date +%s)
set +e
atc \
  --framework=5 \
  --model="${IN_ONNX}" \
  --output="${OUT_PREFIX}" \
  --soc_version="${SOC_VERSION}" \
  --input_format=ND \
  --input_shape="inputs_embeds:1,${SEQ_LEN},384;attn_mask:1,1,1,${SEQ_LEN}" \
  --input_fp16_nodes="inputs_embeds;attn_mask" \
  --precision_mode=force_fp16 \
  --disable_reuse_memory=1 \
  --log=error > "${LOG_FILE}" 2>&1
rc=$?
set -e

if [ "$rc" -ne 0 ]; then
  if grep -q "ATC run success" "${LOG_FILE}" && [ -s "${OUT_PREFIX}.om" ]; then
    echo "Note: atc exited rc=${rc} during teardown after 'ATC run success'; verifying ${NAME}.om ..."
  else
    echo "ERROR: atc failed for ${NAME} (rc=${rc})" >&2
    tail -n 40 "${LOG_FILE}" >&2
    exit "$rc"
  fi
fi

t1=$(date +%s)
sz=$(du -h "${OUT_PREFIX}.om" | awk '{print $1}')

# Extract exact weight & workspace memory via atc --mode=1
INFO_JSON="${LOG_DIR}/info_${NAME}.json"
atc --mode=1 --om="${OUT_PREFIX}.om" --json="${INFO_JSON}" >/dev/null 2>&1
mem_line=$(python3 - "${INFO_JSON}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
found = {}
def scan(obj):
    if isinstance(obj, dict):
        if "key" in obj and "value" in obj and isinstance(obj["key"], str):
            k = obj["key"]
            if k in ("weight_size", "memory_size", "zero_copy_memory_size"):
                v = obj["value"]
                if isinstance(v, dict) and "i" in v:
                    found[k] = int(v["i"])
        for v in obj.values():
            scan(v)
    elif isinstance(obj, list):
        for x in obj:
            scan(x)
scan(d)
print(f"weight={found.get('weight_size',0)/1048576:.2f}MB work={found.get('memory_size',0)/1048576:.2f}MB")
PY
)
rm -f "${INFO_JSON}"
echo "DONE ${NAME}.om  disk=${sz}  ${mem_line}  time=$((t1 - t0))s"
ls -lh "${OUT_PREFIX}.om"
