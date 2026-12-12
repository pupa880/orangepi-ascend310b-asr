# OrangePi Ascend 310B ASR & Forced Alignment Suite

> [!WARNING]
> 本仓库完全由 Gemini 和 ChatGPT 相关模型生成，仅经过少量人工校对。已在香橙派 AIpro 板子上实际测试，所记录的测试流程运行无误；具体测试范围和已知限制请参见各模型目录的说明。

面向 **香橙派 AIpro 20T（Huawei Ascend 310B1）** 的五套纯 `pyacl` 静态图语音识别、词级时间戳对齐与标点恢复方案，各模型的实测结果与验证范围见对应目录：

1. **[`cohere-transcribe-2/`](./cohere-transcribe-2/)** — **`CohereLabs/cohere-transcribe-2.0` (2B)**：14 语种（中/日/英等）ASR，自带原生 10ms/80ms 词级时间戳，实测 **2.2x–2.6x 实时**、仅占 **5.31 GiB NPU 显存**。
2. **[`qwen3-forced-aligner-0.6b/`](./qwen3-forced-aligner-0.6b/)** — **`Qwen/Qwen3-ForcedAligner-0.6B`**：高精度多语种（中/日/英等）强制时间戳对齐模型，实测 **8.5x 实时（RTF 0.118）**、仅占 **2.94 GiB NPU 显存**，与本机 FP32 ONNX 边界 **100.00%（0.00 ms）完全一致**。
3. **[`whisper-large-v3-turbo/`](./whisper-large-v3-turbo/)** — **`Whisper-large-v3-turbo` (0.8B)**：兼容 `faster-whisper` 接口的昇腾 310B1 全 NPU（Encoder + Decoder + 静态 KV-Cache）适配层，实测 **1.7x 实时**。

4. **[`cohere-transcribe-2-nano/`](./cohere-transcribe-2-nano/)** — **`CohereLabs/cohere-transcribe-2.0-nano`（约 456M）**：多语种 ASR + 原生词级时间戳，短样本实测加载后 **4.58x–5.06x 实时**、5 分钟字幕转写 **3.94x 实时**，权重与共享 Workspace 合计约 **1.55 GiB**，使用 uv 管理板端环境。
5. **[`punctuation-restoration-small/`](./punctuation-restoration-small/)** — **`Horizon-Labs/punctuation-restoration-small`（140M，ModernBERT 主干 42M）**：88 语种标点恢复模型（可用于无标点长文本分割与 ASR 漏标点兜底），实测单 512-token 窗口 **~157 ms**、7.5 分钟（2091 词）字幕补标点仅 **0.34s**，仅占 **0.80 GiB NPU 显存**，与独立 PyTorch FP32 基准 **698/698（100%）逐 token 一致**。

> 所有预编译 `.om` 均针对 **`Ascend310B1` + `CANN 8.5.0`（HDK 25.2.0）** 验证；代码仓同时提供完整的 ONNX 导出与 ATC 编译脚本，其他昇腾型号（310B4 / 310P / 910B 等）需修改 `SOC_VERSION`、重新编译并验证。

---

## 模型对比与真机实测（OrangePi AIpro 20T / Ascend 310B1）

| 目录 | 上游模型 | 类型 | 参数量 | NPU 显存占用 | 实测速度 | 确定性 | 模型下载 / 部署说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| [`cohere-transcribe-2-nano`](./cohere-transcribe-2-nano/) | `CohereLabs/cohere-transcribe-2.0-nano` | 多语种 ASR + 原生词级时间戳 | 0.456B | **~1.55 GiB**（权重+Workspace） | **4.58x–5.06x 实时**；5 分钟字幕 **3.94x**（不含加载） | 英文双次一致 | [pupa-880/cohere-transcribe-2.0-nano-ascend310b1](https://huggingface.co/pupa-880/cohere-transcribe-2.0-nano-ascend310b1) |
| [`cohere-transcribe-2`](./cohere-transcribe-2/) | `CohereLabs/cohere-transcribe-2.0` | 多语种 ASR + 原生 10ms 时间戳 | 2.0B | **5.31 GiB** | **2.0x–2.6x 实时**（长音频 2.2x+） | 逐比特一致 | [pupa-880/cohere-transcribe-2.0-ascend310b1](https://huggingface.co/pupa-880/cohere-transcribe-2.0-ascend310b1) |
| [`qwen3-forced-aligner-0.6b`](./qwen3-forced-aligner-0.6b/) | `Qwen/Qwen3-ForcedAligner-0.6B` | 多语种词级强制对齐 | 0.6B | **2.94 GiB** | **8.5x 实时**（RTF `0.118`） | 逐比特一致 | [pupa-880/qwen3-forced-aligner-0.6b-ascend310b1](https://huggingface.co/pupa-880/qwen3-forced-aligner-0.6b-ascend310b1) |
| [`whisper-large-v3-turbo`](./whisper-large-v3-turbo/) | `openai/whisper-large-v3-turbo` | 多语种 ASR（`faster-whisper` 兼容） | 0.8B | ~11 GiB | **1.69x 实时**（`beam=1`） | 逐比特一致 | [pupa-880/whisper-large-v3-turbo-ascend310b1](https://huggingface.co/pupa-880/whisper-large-v3-turbo-ascend310b1) |
| [`punctuation-restoration-small`](./punctuation-restoration-small/) | `Horizon-Labs/punctuation-restoration-small` | 88 语种标点恢复 / 长文本切分 | 0.14B（主干 42M） | **0.80 GiB**（权重 81 MB） | **157 ms / 窗口**（2091 词 **0.34s**） | 3 次重复逐比特一致 | [pupa-880/punctuation-restoration-small-ascend310b1](https://huggingface.co/pupa-880/punctuation-restoration-small-ascend310b1) |

Nano 的中 / 日 / 英各一条样本均与独立 FP32 基准逐 token 一致；英文重复两次，日文和中文各运行一次。尚未对照官方时间戳边界评估误差。速度不含模型加载，连续处理文件时应复用引擎；详细口径见 [Nano README](./cohere-transcribe-2-nano/README.md)。

**`cohere-transcribe-2` 系列模型（包括 2B 和 Nano）**在长音频转录中可能出现解码循环或非空文本无法生成词级结果；下游外部 LLM 断句还可能导致字幕显示时间丢失。Silero VAD + Whisper 局部重识别可作为下游补救策略，但不代表该系列模型已消除漏字。具体复现与验证范围见 [Cohere 说明](./cohere-transcribe-2/README.md#漏字与字幕时间戳问题2026-12-11实测)和 [Whisper 说明](./whisper-large-v3-turbo/README.md#跨模型补漏的验证与限制)。[标点恢复模型](./punctuation-restoration-small/README.md)只补标点，不补识别漏字或修正时间轴。

### 实测环境

* **硬件**：OrangePi AIpro 20T（`Ascend 310B1`，23 GiB 统一内存）
* **软件**：CANN `8.5.0`、HDK `25.2.0`、Python `3.10`（板端）/ Python `3.11+`（x86_64 交叉编译导出机）

---

## 核心工程方案（昇腾 310B1 关键避坑）

1. **解决纯 FP16 的 `RMSNorm` / `LayerNorm` 溢出（`Scaled-RMSNorm` / `ScaledLayerNorm`）**
   * `Cohere Transcribe 2` 与 `Qwen3-ForcedAligner-0.6B` 深层残差激活峰值可达 `7000–8600`，`punctuation-restoration-small`（ModernBERT）第 11–21 层残差峰值也可达 `2427–3031`；在 Ascend 310B1 `force_fp16` 模式下，原生 `RMSNorm` / `LayerNorm` 计算平方项会瞬间超过 FP16 上限（`65504`）溢出为 `+inf`/`NaN`。
   * 本仓库在 ONNX 导出阶段将全部 `RMSNorm` / `LayerNorm` 替换为缩放不变的 **`Scaled-RMSNorm`** / **`ScaledLayerNorm`**（先按通道最大值归一化再求均值与方差/均方根），彻底消除 `inf/nan`，在纯 `force_fp16` 下实现与 PyTorch FP32 逐 token / 0ms 边界对齐。
2. **解决 CANN 310B1 内存复用非确定性 Bug（`--disable_reuse_memory=1` + 分段共享 Workspace）**
   * 在 Ascend 310B1（CANN 8.0 / 8.5 / 9.x 均复现）上，开启默认 `--disable_reuse_memory=0` 会导致深层 Transformer 静态图偶发内存踩踏与多次运行结果漂移。
   * 强制 `--disable_reuse_memory=1` 可获得 100% 逐比特确定性，但单图 Workspace 会膨胀至 6–8 GB。我们采用**按层切分多段 `.om` + `acl.mdl.load_from_file_with_mem` 共享同一块 Workspace 显存 + 阶段间零拷贝 Ping-Pong 显存绑定**，将 `Qwen3-ForcedAligner` 从 6.96 GB 压至 **2.94 GiB**，将 2B 参数的 `Cohere Transcribe 2` 压至 **5.31 GiB**。
3. **板端极简运行依赖**
   * `cohere-transcribe-2`、`cohere-transcribe-2-nano`、`qwen3-forced-aligner-0.6b` 与 `punctuation-restoration-small` 的板端推理均已剥离 `torch` / `transformers` / `torchaudio`，只需系统自带 `acl` + `numpy` + `tokenizers`（音频模型另需 `soundfile`，日语对齐另需 `janome`），内存占用极低（宿主 `VmRSS < 1 GB`）。

---

## 板端统一目录结构

在香橙派上可直接将全部五套模型的 `.om`、运行资产与虚拟环境统一收拢在仓库各自子目录中，无需分散存放；`.gitignore` 已忽略 `om/`、`*.om`、`models/`、`*.npy`、`*.npz`、`.venv/`、`venv/` 及各子目录的 `config.json` / `tokenizer.json` / `alignment_tokenizer/` / `runtime_config.json`：

```text
orangepi-ascend310b-asr/
├── cohere-transcribe-2/            # Cohere 2B 源码 + om/、alignment_head.npz、embed_tokens_fp16.npy 等
├── cohere-transcribe-2-nano/       # Cohere Nano 源码 + om/、.venv/、runtime_config.json（复用 ../cohere-transcribe-2/）
├── qwen3-forced-aligner-0.6b/      # Qwen3-ForcedAligner 源码 + om/、embed_tokens_fp16.npy、tokenizer.json 等
├── whisper-large-v3-turbo/         # Whisper-large-v3-turbo 源码 + models/、venv/
└── punctuation-restoration-small/  # 88 语种标点恢复源码 + om/、.venv/、embed_tokens_fp16.npy、tokenizer.json 等
```

> Cohere 2B 与 Nano 共用 `cohere-transcribe-2/acl_cohere.py`，默认启用官方 `dither=1e-5`、纯数字静音短路（峰值 `< 1e-6`）和高阈值失控重复安全阀（可通过 `--dither 0` / `--no-repetition-guard` 关闭）。

---

## 快速开始（开箱即用）

Nano 已提供 **Ascend310B1 + CANN 8.5.0** 预编译模型，发布包内含完整运行时。板端安装 uv、Hugging Face CLI、CANN 和 FFmpeg 后，可直接下载运行：

```bash
hf download pupa-880/cohere-transcribe-2.0-nano-ascend310b1 \
  --local-dir ./models/cohere-transcribe-2.0-nano
cd models/cohere-transcribe-2.0-nano
uv sync --locked --python /usr/bin/python3.10
bash run.sh /path/to/audio.wav --language zh --timestamps
```

模型来源、验证范围及从零导出编译方法见 [Nano README](./cohere-transcribe-2-nano/README.md)。

以下以已发布预编译模型的 Cohere 2B 为例：

### 1. 安装板端依赖

```bash
git clone https://github.com/pupa880/orangepi-ascend310b-asr.git
cd orangepi-ascend310b-asr
uv venv --python /usr/bin/python3.10 .venv
source .venv/bin/activate
uv pip install -r requirements-board.txt
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 2. 下载预编译 `.om` 模型（以 Cohere Transcribe 2 为例）

```bash
uv pip install huggingface_hub
hf download pupa-880/cohere-transcribe-2.0-ascend310b1 \
  --local-dir ./cohere-transcribe-2
```
运行推理（支持中/日/英等 14 语种，可选 `--timestamps` 输出 10ms 词级时间戳）：
```bash
python cohere-transcribe-2/acl_cohere.py sample.wav --language zh --timestamps
```

更多单模型用法、Qwen3 强制对齐、Whisper `faster-whisper` 兼容调用及**从零导出 ONNX + x86_64 CANN 8.5.0 交叉编译复现指南**，请查看对应子目录 README：
* [cohere-transcribe-2-nano/README.md](./cohere-transcribe-2-nano/README.md)
* [cohere-transcribe-2/README.md](./cohere-transcribe-2/README.md)
* [qwen3-forced-aligner-0.6b/README.md](./qwen3-forced-aligner-0.6b/README.md)
* [whisper-large-v3-turbo/README.md](./whisper-large-v3-turbo/README.md)
* [punctuation-restoration-small/README.md](./punctuation-restoration-small/README.md)

---

## 协议与致谢

* 本仓库代码采用 **Apache License 2.0** 开源（详见 [LICENSE](./LICENSE)）。
* 感谢上游开源模型团队：[Cohere Labs](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)（Apache 2.0）、[Alibaba Qwen](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)（Apache 2.0）、[Horizon Labs](https://huggingface.co/Horizon-Labs/punctuation-restoration-small)（Apache 2.0）、[OpenAI / SYSTRAN faster-whisper](https://github.com/SYSTRAN/faster-whisper)（MIT）。
* 友链：[linux.do](https://linux.do)
