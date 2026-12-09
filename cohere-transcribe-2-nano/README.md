# Cohere Transcribe 2 Nano (456M) on Ascend 310B1

将 [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)（约 456M 参数，Apache 2.0）移植到 **Ascend 310B1（OrangePi AIpro 20T）** 的纯 `pyacl` 静态图推理与导出工程。

## 核心架构与特性

* **6 + 1 分段共享 Workspace 静态图**：
  * **Encoder**：24 层 FastConformer（`d=768`，8 头，固定 35s 窗口 `T_MEL=3504 -> T_ENC=438`），拆为 `enc_p0..enc_p5.om`（每段 4 层）；`enc_p2` / `enc_p4` 导出第 8 / 18 层特征（从 0 计数）供时间戳头使用，`enc_p5` 预计算全部 4 层 Decoder Cross-KV。
  * **Decoder**：4 层 GQA（`8Q/4KV`，`d=1024`，词表 `16384`），序列优先 `[512, 4, 4, 128]` 静态 KV-Cache，逐 token 在 NPU 上解码，通过 D2D 拷贝更新 KV。
  * **FP16 数值稳定**：复用 2B 版本的 Scaled-RMSNorm、BatchNorm 折叠、阶段间缓冲区复用与共享 Workspace。
* **原生 10ms / 80ms 词级时间戳**：纯 NumPy CTC + Boundary DP 对齐，板端无需 `torch` / `transformers` / `torchaudio`。
* **推理默认保护（复用 `../cohere-transcribe-2/acl_cohere.py`）**：默认启用官方 `dither=1e-5`（固定种子确定性抖动，消除纯数字静音退化幻觉）、峰值 `< 1e-6` 静音短路，以及高阈值自回归失控重复安全阀（连续锁定 `48–70+` token 或 `80` token 低多样性漂移时提前熔断，可用 `--no-repetition-guard` 关闭）。
* **支持 14 语种**：`zh`、`ja`、`en`、`ko`、`vi`、`ar`、`de`、`el`、`es`、`fr`、`it`、`nl`、`pl`、`pt`；支持自动语种检测、`verbatim` / `clean` 转写模式和长音频切块。
* **uv 管理板端依赖**：Python 3.10，版本记录在 `pyproject.toml` / `uv.lock`。导出环境另需 Python 3.11+。

源码版 Nano 复用相邻 `../cohere-transcribe-2/` 的算子和运行时，使用源码部署时须保留两个目录的相对位置；Hugging Face 预编译发布包已打包完整运行时，可独立使用。生成的 `runtime_config.json` 记录 Nano 图布局，必须与模型一起部署。同一实例的图共享 Workspace，需顺序执行。

## 310B1 真机实测数据（CANN 8.5.0）

* **NPU 内存**：权重 **849.91 MiB** + 共享 Workspace **736.40 MiB**，合计 **1586.30 MiB（约 1.55 GiB）**；另有输入输出缓冲区及 CPU 内存。
* **加载时间**：本次测得 **17.835s**，不计入下列转写耗时；连续处理文件时应复用引擎。
* **精度与确定性**：公开 FLEURS `en` / `ja` / `zh` 各一条样本，ONNX 和 NPU 均与独立官方 PyTorch FP32 基准逐 token 一致。英文重复两次的 token 和时间戳一致；日文、中文各运行一次，时间戳均非空、单调且位于音频范围内。
* **实测速度（含原生时间戳）**：
  * 10.02s 英文：**4.58x 实时**（2.187s，取第二次运行）
  * 10.02s 日文：**4.61x 实时**（2.171s）
  * 25.02s 中文：**5.06x 实时**（4.943s）
  * 5 分钟中文（`whisper-subtitle`，20s 切块）：**3.94x 实时**（推理 76.215s，加载与转写阶段合计 88.905s），输出 **98 条字幕 / 1345 个词级结果**，未调用翻译。该测试验证字幕流程可运行，未人工评估转录准确率。

验证环境为 CANN 8.5.0、HDK 25.2.0、Python 3.10.12、NumPy 1.26.4、tokenizers 0.22.2。`verify.py` 对照官方 FP32 基准时显式使用 `dither=0`；常规推理默认使用官方 `dither=1e-5` 与高阈值重复安全阀，在板端对同三条 FLEURS 样本也保持逐 token 一致，并在 16 组真实/合成重复与失控幻觉切片上验证了真实重复 0 误触发、失控循环拦截。尚未对照官方时间戳边界评估误差，也未进行全语种精度评估。实测摘要见 [validation.json](./validation.json)。

## 开箱即用（板端）

预编译模型：[**pupa-880/cohere-transcribe-2.0-nano-ascend310b1**](https://huggingface.co/pupa-880/cohere-transcribe-2.0-nano-ascend310b1)，验证目标为 **Ascend310B1 + CANN 8.5.0**。板端需安装 uv、Hugging Face CLI、CANN 和 FFmpeg。

1. 下载预编译 `.om`、运行必需资产和完整推理代码，无需下载上游原始权重或安装导出依赖：
   ```bash
   hf download pupa-880/cohere-transcribe-2.0-nano-ascend310b1 \
     --local-dir ./models/cohere-transcribe-2.0-nano
   ```
2. 安装板端依赖并运行：
   ```bash
   cd models/cohere-transcribe-2.0-nano
   uv sync --locked --python /usr/bin/python3.10
   bash run.sh /path/to/audio.wav --language zh --timestamps --json-out result.json
   # 也支持 --language ja / en，省略语言自动检测；--mode clean 清理口头语
   # --max-chunk-s 默认 20s、最大 35s；--timestamps --ctc-only 使用 80ms CTC 对齐
   ```
   发布包自带 `acl_cohere.py` 和 `cohere_preprocess.py`，不依赖相邻的 2B 目录。`run.sh` 自动加载 CANN 并使用 `uv run --locked`；可用 `CANN_ENV` 指定其他环境脚本，或用 `COHERE_PYTHON` 指定已有解释器。`uv.lock` 使用公开包镜像地址，包内 `SHA256SUMS` 可用于校验文件。
3. 连续处理多个文件时复用同一个引擎。加载 CANN 环境后，在发布包目录通过 `uv run --locked python` 调用：
   ```python
   from pathlib import Path
   from acl_cohere import CohereTranscribeAscend

   with CohereTranscribeAscend(str(Path.cwd())) as engine:
       for audio in ("first.wav", "second.wav"):
           print(engine.transcribe(audio, language="zh", timestamps=True)["text"])
   ```

## 从零复现（x86_64 导出 ONNX + ATC 交叉编译）

以下命令均在仓库根目录执行。固定上游 revision 为 `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`，Transformers 需包含 `cohere_asr_v2` 实现。

1. 创建导出环境并下载官方权重、分词资产及公开测试音频：
   ```bash
   uv venv --python 3.12 .venv-export
   source .venv-export/bin/activate
   uv pip install -r requirements-export.txt
   HF_HUB_DISABLE_XET=1 python cohere-transcribe-2-nano/download_model.py
   ```
2. 导出 7 段静态 ONNX、嵌入表和时间戳头；其余运行资产生成在 Nano 目录：
   ```bash
   python cohere-transcribe-2-nano/export_onnx.py
   ```
3. 顺序生成独立 FP32 基准并校验 ONNX：
   ```bash
   mkdir -p cohere-transcribe-2-nano/test_audio
   cp cohere-transcribe-2-nano/weights/cohere-transcribe-2.0-nano/tests/audio/*.wav \
     cohere-transcribe-2-nano/test_audio/
   python cohere-transcribe-2-nano/verify.py --write-reference
   python cohere-transcribe-2-nano/verify.py --backend onnx \
     --report cohere-transcribe-2-nano/logs/onnx.json
   ```
4. 使用 CANN 8.5.0 编译 `.om`，替换为编译机上的实际路径：
   ```bash
   CANN_ENV=/path/to/ascend-toolkit/set_env.sh \
   CANN_PY311_DIR=/path/to/cann-python311-env \
   SOC_VERSION=Ascend310B1 bash cohere-transcribe-2-nano/compile_om.sh
   ```
   默认使用 `force_fp16`、`--disable_reuse_memory=1`，并设置 `TE_PARALLEL_COMPILER=1`。`CANN_PY311_DIR` 用于需独立 Python 3.11 环境的 ATC，已有环境满足要求时可不设置；也可在依赖齐全的板端编译。支持指定模型名分段编译，如 `bash cohere-transcribe-2-nano/compile_om.sh dec_step`。

   本机编译应与模型验证串行执行，并按可用内存设置硬限。支持 systemd 用户 scope 的主机可将上述编译命令放在以下限制中；6 GiB 仅为示例，仍需监控整机占用：
   ```bash
   systemd-run --user --scope --quiet \
     -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=150% \
     env CANN_ENV=/path/to/ascend-toolkit/set_env.sh \
         CANN_PY311_DIR=/path/to/cann-python311-env \
     nice -n 10 bash cohere-transcribe-2-nano/compile_om.sh
   ```
5. 将 `verify.py`、`ref_pytorch.json` 和 `test_audio/` 复制到板端 Nano 目录，在该目录验证：
   ```bash
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run --locked python verify.py \
     --backend acl --quick --report logs/board.json
   ```
   `--quick` 对三种语言各运行一次，仅重复英文；去掉该参数可重复全部三种语言。默认只对照官方 FP32 文本和 token，检查时间戳有效性与重复一致性。若导出环境安装了匹配版本的 torchaudio，可在生成基准时添加 `--reference-timestamps`，再统计官方时间戳边界误差。

自编译部署统一放在仓库目录 `orangepi-ascend310b-asr/` 下，保留 Nano 与 `cohere-transcribe-2/` 的相对位置，并将 `.om` 及运行资产放在各自子目录中（均由根 `.gitignore` 忽略）。预编译仓库仅分发转换后的模型和运行资产；上游原始权重仍从 Cohere 官方仓库获取。

权重、编译产物、音频、生成的分词资产、虚拟环境、日志和 `.work/` 临时脚本均由仓库 `.gitignore` 排除。

## whisper-subtitle 调用

已有支持 Cohere 引擎的 `whisper-subtitle` 环境可通过 `--cohere-home` 指向 Nano，无需更换字幕切分流程。在该脚本可运行的 Python 环境中加载 CANN 后执行：

```bash
python subtitle.py /path/to/audio.wav --engine cohere2 \
  --cohere-home /path/to/orangepi-ascend310b-asr/cohere-transcribe-2-nano \
  --device ascend --language zh --aligner cohere --cohere-max-chunk-s 20 \
  --no-translate --dump-json -o outputs-nano
```

脚本旧版本的日志可能写死为 2B，实际加载的模型由 `--cohere-home` 决定；应同时核对该目录的 `runtime_config.json` 和运行时内存记录。
