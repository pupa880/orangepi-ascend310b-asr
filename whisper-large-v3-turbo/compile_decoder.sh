#!/usr/bin/env bash
set -e
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"
model_size="${MODEL_SIZE:-tiny}"
if [[ "${1:-}" == "--model" ]]; then model_size="$2"; shift 2; fi
precision_default=allow_fp32_to_fp16
reuse_default=0
if [[ "$model_size" == small || "$model_size" == large-v3-turbo ]]; then precision_default=force_fp16; reuse_default=1; fi
source "${CANN_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}"
source "${BUILD_VENV:-$project_dir/venv}/bin/activate"
python_base="$(python -c 'import sys; print(sys.base_prefix)')"
export PATH="$VIRTUAL_ENV/bin:$python_base/bin:$PATH"
export LD_LIBRARY_PATH="$python_base/lib:${LD_LIBRARY_PATH:-}"
export TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-2}"
export MAX_COMPILE_CORE_NUMBER="${MAX_COMPILE_CORE_NUMBER:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
mkdir -p logs/decoder
set -o pipefail
for graph in "${@:-cross_kv decoder_step_b1 decoder_step_b5}"; do
    # Split default graph list only; explicit arguments are individual names.
    for name in $graph; do
        io_flags=()
        if [[ "$model_size" == small || "$model_size" == large-v3-turbo ]]; then
            io_flags+=(--output_type=FP16)
            if [[ "$name" == decoder_step_* ]]; then
                cache_inputs="$(python -c "import json; c=json.load(open('models/${model_size}/decoder/config.json')); print(';'.join(f'past_key_values.{i}.{kind}.{part}' for i in range(c['layers']) for kind in ['decoder','encoder'] for part in ['key','value']))")"
                io_flags+=("--input_fp16_nodes=$cache_inputs")
            fi
        fi
        atc --model="models/$model_size/decoder/$name.onnx" --framework=5 \
            --output="models/$model_size/decoder/$name" --input_format=ND \
            --host_env_os=linux --host_env_cpu=aarch64 \
            --soc_version=Ascend310B1 --precision_mode="${PRECISION_MODE:-$precision_default}" \
            --disable_reuse_memory="${DISABLE_REUSE_MEMORY:-$reuse_default}" \
            "${io_flags[@]}" \
            --log=warning 2>&1 | tee "logs/decoder/compile-$name.log"
        if [[ -f "models/$model_size/decoder/${name}_linux_aarch64.om" ]]; then
            cp "models/$model_size/decoder/${name}_linux_aarch64.om" "models/$model_size/decoder/$name.om"
        fi
    done
done
