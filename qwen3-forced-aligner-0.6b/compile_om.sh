#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
if [[ -n "${CANN_PY311_DIR:-}" ]]; then
    export PATH="${CANN_PY311_DIR}/bin:$PATH"
    export LD_LIBRARY_PATH="${CANN_PY311_DIR}/lib:${LD_LIBRARY_PATH:-}"
    export PYTHONPATH="${CANN_PY311_DIR}/lib/python3.11/site-packages:${PYTHONPATH:-}"
fi
if [[ -f "${CANN_ENV}" ]]; then
    # shellcheck disable=SC1090
    source "${CANN_ENV}"
fi
set -u

SOC_VERSION="${SOC_VERSION:-Ascend310B1}"
ONNX_DIR="${ONNX_DIR:-${SCRIPT_DIR}/onnx}"
OM_DIR="${OM_DIR:-${SCRIPT_DIR}/om}"
mkdir -p "$OM_DIR"

compile_one() {
    local name="$1"
    local onnx_path="$2"
    local input_shape="$3"
    local fp16_inputs="$4"
    local out_type="$5"
    local reuse_flag="$6"

    local out_prefix="$OM_DIR/$name"
    local log_file="$OM_DIR/${name}.atc.log"
    echo "=== Compiling $name (disable_reuse_memory=$reuse_flag) ==="
    local t0=$(date +%s)
    local extra_args=()
    if [[ -n "$out_type" ]]; then
        extra_args+=(--output_type="$out_type")
    fi

    atc \
        --model="$onnx_path" \
        --framework=5 \
        --output="$out_prefix" \
        --soc_version="$SOC_VERSION" \
        --input_format=ND \
        --input_shape="$input_shape" \
        --input_fp16_nodes="$fp16_inputs" \
        --precision_mode=force_fp16 \
        --disable_reuse_memory="$reuse_flag" \
        --log=info \
        "${extra_args[@]}" > "$log_file" 2>&1

    local t1=$(date +%s)
    local om_size=$(du -h "${out_prefix}.om" | awk '{print $1}')
    local mem_line=$(grep -E "total_mem_size|workspace_size|weight_size|Memory size|mem_size" "$log_file" | grep -i -E "weight|workspace" | tail -n 5 || true)
    echo "DONE $name in $((t1 - t0))s | size=$om_size"
    if [[ -n "$mem_line" ]]; then
        echo "$mem_line"
    fi
}

MODE="${1:-all}"

if [[ "$MODE" == "audio" || "$MODE" == "all" ]]; then
    compile_one "audio_encoder_8s" \
        "$ONNX_DIR/audio_encoder_8s.onnx" \
        "mel_chunks:8,1,128,100;attn_mask:1,1,104,104" \
        "mel_chunks;attn_mask" \
        "FP16" \
        "1"
fi

if [[ "$MODE" == "text_s512" || "$MODE" == "all" ]]; then
    compile_one "text_aligner_s512" \
        "$ONNX_DIR/text_aligner_s512.onnx" \
        "inputs_embeds:1,512,1024" \
        "inputs_embeds" \
        "" \
        "1"
fi

if [[ "$MODE" == "text_s1024_full" || "$MODE" == "all" ]]; then
    compile_one "text_aligner_s1024" \
        "$ONNX_DIR/text_aligner_s1024.onnx" \
        "inputs_embeds:1,1024,1024" \
        "inputs_embeds" \
        "" \
        "1"
fi

if [[ "$MODE" == "text_s1024_split4" || "$MODE" == "all" ]]; then
    for i in 0 1 2 3; do
        in_name="hidden_in"
        out_t="FP16"
        if [[ "$i" == "0" ]]; then
            in_name="inputs_embeds"
        fi
        if [[ "$i" == "3" ]]; then
            out_t=""
        fi
        compile_one "text_aligner_s1024_p${i}of4" \
            "$ONNX_DIR/text_aligner_s1024_p${i}of4.onnx" \
            "${in_name}:1,1024,1024" \
            "$in_name" \
            "$out_t" \
            "1"
    done
fi
