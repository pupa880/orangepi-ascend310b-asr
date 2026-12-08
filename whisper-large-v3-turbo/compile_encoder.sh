#!/usr/bin/env bash
set -e
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"
model_size="${1:-tiny}"
precision_default=allow_fp32_to_fp16
reuse_default=0
n_mels=80
if [[ "$model_size" == small || "$model_size" == large-v3-turbo ]]; then precision_default=force_fp16; reuse_default=1; fi
if [[ "$model_size" == large-v3-turbo ]]; then n_mels=128; fi
source "${CANN_ENV:-/usr/local/Ascend/cann-8.5.0/set_env.sh}"
source "${BUILD_VENV:-$project_dir/venv}/bin/activate"
python_base="$(python -c 'import sys; print(sys.base_prefix)')"
export PATH="$VIRTUAL_ENV/bin:$python_base/bin:$PATH"
export LD_LIBRARY_PATH="$python_base/lib:${LD_LIBRARY_PATH:-}"
export TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-2}"
export MAX_COMPILE_CORE_NUMBER="${MAX_COMPILE_CORE_NUMBER:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
mkdir -p logs
set -o pipefail
atc --model="models/$model_size/encoder.onnx" --framework=5 \
    --output="models/$model_size/encoder" --input_format=ND \
    --input_shape="input_features:1,${n_mels},3000" --soc_version=Ascend310B1 \
    --host_env_os=linux --host_env_cpu=aarch64 \
    --precision_mode="${PRECISION_MODE:-$precision_default}" \
    --disable_reuse_memory="${DISABLE_REUSE_MEMORY:-$reuse_default}" \
    --log=warning 2>&1 | tee "logs/compile-$model_size.log"
if [[ -f "models/$model_size/encoder_linux_aarch64.om" ]]; then
    cp "models/$model_size/encoder_linux_aarch64.om" "models/$model_size/encoder.om"
fi
