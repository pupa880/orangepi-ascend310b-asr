#!/usr/bin/env bash
# Cross-compilation script for Cohere Transcribe 2 (Ascend 310B1, CANN 8.5.0).
# Always compiles with --precision_mode=force_fp16 --disable_reuse_memory=1 (100% deterministic on 310B1).
# Override CANN_ENV / SOC_VERSION / ONNX_DIR / OM_DIR via environment variables as needed.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
if [ -n "${CANN_PY311_DIR:-}" ]; then
  export PATH="${CANN_PY311_DIR}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CANN_PY311_DIR}/lib:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="${CANN_PY311_DIR}/lib/python3.11/site-packages:${PYTHONPATH:-}"
fi

# Source CANN env before set -u
if [ -f "${CANN_ENV}" ]; then
  # shellcheck disable=SC1090
  source "${CANN_ENV}"
fi
set -u

SOC_VERSION="${SOC_VERSION:-Ascend310B1}"
ONNX_DIR="${ONNX_DIR:-${SCRIPT_DIR}/onnx}"
OM_DIR="${OM_DIR:-${SCRIPT_DIR}/om}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
mkdir -p "${OM_DIR}" "${LOG_DIR}"

MODELS=("enc_p0" "enc_p1" "enc_p2" "enc_p3" "enc_p4" "enc_p5" "dec_step")
if [ "$#" -gt 0 ]; then
  MODELS=("$@")
fi

echo "=== Compiling ${#MODELS[@]} models for ${SOC_VERSION} (force_fp16, disable_reuse_memory=1) ==="
for name in "${MODELS[@]}"; do
  in_onnx="${ONNX_DIR}/${name}.onnx"
  out_prefix="${OM_DIR}/${name}"
  log_file="${LOG_DIR}/atc_${name}.log"
  if [ ! -f "${in_onnx}" ]; then
    echo "ERROR: missing ${in_onnx}" >&2
    exit 1
  fi
  t0=$(date +%s)
  echo "[$(date +%H:%M:%S)] Compiling ${name} ..."
  set +e
  atc \
    --framework=5 \
    --model="${in_onnx}" \
    --output="${out_prefix}" \
    --soc_version="${SOC_VERSION}" \
    --precision_mode=force_fp16 \
    --disable_reuse_memory=1 \
    --log=error > "${log_file}" 2>&1
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    if grep -q "ATC run success" "${log_file}" && [ -s "${out_prefix}.om" ]; then
      echo "[$(date +%H:%M:%S)] Note: atc exited rc=${rc} during process teardown AFTER 'ATC run success'; verifying ${name}.om ..."
    else
      echo "ERROR: atc failed for ${name} (rc=${rc})" >&2
      tail -n 30 "${log_file}" >&2
      exit "$rc"
    fi
  fi
  t1=$(date +%s)
  dt=$((t1 - t0))
  sz=$(du -h "${out_prefix}.om" | awk '{print $1}')

  # Extract exact weight & workspace memory via atc --mode=1 (also validates the .om!)
  info_json="${LOG_DIR}/info_${name}.json"
  atc --mode=1 --om="${out_prefix}.om" --json="${info_json}" >/dev/null 2>&1
  mem_line=$(python3 - "${info_json}" <<'PY'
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
print(f"weight={found.get('weight_size',0)/1048576:.1f}MB work={found.get('memory_size',0)/1048576:.1f}MB")
PY
)
  rm -f "${info_json}"
  echo "[$(date +%H:%M:%S)] DONE ${name}.om  disk=${sz}  ${mem_line}  time=${dt}s"
done

echo "=== All requested OM compilations finished ==="
ls -lh "${OM_DIR}"/*.om
