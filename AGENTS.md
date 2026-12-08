# Project workflow

- Use `uv` for Python environments and dependency management. The Nano runtime uses its own `pyproject.toml` and `uv.lock`; export dependencies belong in a separate Python 3.11+ environment.
- Keep board dependencies in virtual environments. CANN supplies `acl` through its environment script; do not install a substitute `acl` package from PyPI.
- Nano reuses the adjacent `cohere-transcribe-2/` operators and runtime. Preserve the original 2B layout as the default when no runtime metadata is present.
- Validate model changes against an independent FP32 reference and actual NPU inference before claiming a working port. Document sample counts, repeat counts and accuracy limitations precisely.
- Model weights, ONNX/OM files, compiler caches, logs, audio and scratch scripts must remain ignored. Put ad hoc scripts in `.work/`. Commit only reusable code, dependency metadata, documentation and compact validation results.
- Run memory-heavy work serially on a workstation. Do not overlap ATC compilation with FP32 or ONNX model validation. Keep total desktop memory use below 70%; monitor it and stop around 68% for headroom.
- Local compilation needs an enforced memory budget, `MemorySwapMax=0`, `TE_PARALLEL_COMPILER=1`, and reduced CPU quota or priority. A 6 GiB budget completed the Nano decoder; choose a limit based on available memory. Avoid a low `MemoryHigh` threshold that causes reclaim throttling.
- For documentation-only changes, use lightweight checks and reuse recorded hardware results. Do not repeat expensive model runs without an implementation change or unresolved failure.
