# OrangePi Ascend 310B ASR & Forced Alignment Suite

面向 **香橙派 AIpro 20T（Huawei Ascend 310B1）** 的三套高精度、纯 `pyacl` 静态图语音识别与词级时间戳对齐方案，全部在真实 310B1 硬件上通过**双次运行逐比特确定性**与 **FP32 基准精度对齐**验证：

1. **[`cohere-transcribe-2/`](./cohere-transcribe-2/)** — **`CohereLabs/cohere-transcribe-2.0` (2B)**：最新 14 语种（中/日/英等）SOTA ASR，自带原生 10ms/80ms 词级时间戳，实测 **2.2x–2.6x 实时**、仅占 **5.31 GiB NPU 显存**。
2. **[`qwen3-forced-aligner-0.6b/`](./qwen3-forced-aligner-0.6b/)** — **`Qwen/Qwen3-ForcedAligner-0.6B`**：高精度多语种（中/日/英等）强制时间戳对齐模型，实测 **8.5x 实时（RTF 0.118）**、仅占 **2.94 GiB NPU 显存**，与本机 FP32 ONNX 边界 **100.00%（0.00 ms）完全一致**。
3. **[`whisper-large-v3-turbo/`](./whisper-large-v3-turbo/)** — **`Whisper-large-v3-turbo` (0.8B)**：兼容 `faster-whisper` 接口的昇腾 310B1 全 NPU（Encoder + Decoder + 静态 KV-Cache）适配层，实测 **1.7x 实时**。

> 所有预编译 `.om` 均针对 **`Ascend310B1` + `CANN 8.5.0`（HDK 25.2.0）** 验证；代码仓同时提供完整的 ONNX 导出与 ATC 编译脚本，其他昇腾型号（310B4 / 310P / 910B 等）修改 `SOC_VERSION` 重跑编译脚本即可迁移。

---

## 模型对比与真机实测（OrangePi AIpro 20T / Ascend 310B1）

| 目录 | 上游模型 | 类型 | 参数量 | NPU 显存占用 | 实测速度 | 确定性 | 预编译 `.om`（Hugging Face） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| [`cohere-transcribe-2`](./cohere-transcribe-2/) | `CohereLabs/cohere-transcribe-2.0` | 多语种 ASR + 原生 10ms 时间戳 | 2.0B | **5.31 GiB** | **2.0x–2.6x 实时**（长音频 2.2x+） | 逐比特一致 | [pupa-880/cohere-transcribe-2.0-ascend310b1](https://huggingface.co/pupa-880/cohere-transcribe-2.0-ascend310b1) |
| [`qwen3-forced-aligner-0.6b`](./qwen3-forced-aligner-0.6b/) | `Qwen/Qwen3-ForcedAligner-0.6B` | 多语种词级强制对齐 | 0.6B | **2.94 GiB** | **8.5x 实时**（RTF `0.118`） | 逐比特一致 | [pupa-880/qwen3-forced-aligner-0.6b-ascend310b1](https://huggingface.co/pupa-880/qwen3-forced-aligner-0.6b-ascend310b1) |
| [`whisper-large-v3-turbo`](./whisper-large-v3-turbo/) | `openai/whisper-large-v3-turbo` | 多语种 ASR（`faster-whisper` 兼容） | 0.8B | ~11 GiB | **1.69x 实时**（`beam=1`） | 逐比特一致 | [pupa-880/whisper-large-v3-turbo-ascend310b1](https://huggingface.co/pupa-880/whisper-large-v3-turbo-ascend310b1) |

### 实测环境
* **硬件**：OrangePi AIpro 20T（`Ascend 310B1`，23 GiB 统一内存）
* **软件**：CANN `8.5.0`、HDK `25.2.0`、Python `3.10`（板端）/ Python `3.11+`（x86_64 交叉编译导出机）

---

## 核心工程方案（昇腾 310B1 关键避坑）

1. **解决 BF16 权重转纯 FP16 的 `RMSNorm` 溢出（`Scaled-RMSNorm`）**
   * `Cohere Transcribe 2` 与 `Qwen3-ForcedAligner-0.6B` 官方权重均为 `bfloat16`，深层残差激活峰值可达 `7000–8600`；在 Ascend 310B1 `force_fp16` 模式下，原生 `RMSNorm` 计算 `x * x` 会瞬间超过 FP16 上限（`65504`）溢出为 `+inf`。
   * 本仓库在 ONNX 导出阶段将全部 `RMSNorm` 替换为缩放不变的 **`Scaled-RMSNorm`**（先按通道最大值归一化再求均方根），彻底消除 `inf/nan`，在纯 `force_fp16` 下实现与 PyTorch FP32 逐 token / 0ms 边界对齐。
2. **解决 CANN 310B1 内存复用非确定性 Bug（`--disable_reuse_memory=1` + 分段共享 Workspace）**
   * 在 Ascend 310B1（CANN 8.0 / 8.5 / 9.x 均复现）上，开启默认 `--disable_reuse_memory=0` 会导致深层 Transformer 静态图偶发内存踩踏与多次运行结果漂移。
   * 强制 `--disable_reuse_memory=1` 可获得 100% 逐比特确定性，但单图 Workspace 会膨胀至 6–8 GB。我们采用**按层切分多段 `.om` + `acl.mdl.load_from_file_with_mem` 共享同一块 Workspace 显存 + 阶段间零拷贝 Ping-Pong 显存绑定**，将 `Qwen3-ForcedAligner` 从 6.96 GB 压至 **2.94 GiB**，将 2B 参数的 `Cohere Transcribe 2` 压至 **5.31 GiB**。
3. **板端极简运行依赖**
   * `cohere-transcribe-2` 与 `qwen3-forced-aligner-0.6b` 的板端推理均已剥离 `torch` / `transformers` / `torchaudio`，只需系统自带 `acl` + `numpy` + `soundfile` + `tokenizers`（日语对齐另需 `janome`），内存占用极低（宿主 `VmRSS < 1 GB`）。

---

## 快速开始（开箱即用）

### 1. 安装板端依赖
```bash
git clone https://github.com/pupa880/orangepi-ascend310b-asr.git
cd orangepi-ascend310b-asr
pip install -r requirements-board.txt
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 2. 下载预编译 `.om` 模型（以 Cohere Transcribe 2 为例）
```bash
pip install huggingface_hub
huggingface-cli download pupa-880/cohere-transcribe-2.0-ascend310b1 \
  --local-dir ./cohere-transcribe-2
```
运行推理（支持中/日/英等 14 语种，可选 `--timestamps` 输出 10ms 词级时间戳）：
```bash
python cohere-transcribe-2/acl_cohere.py sample.wav --language zh --timestamps
```

更多单模型用法、Qwen3 强制对齐、Whisper `faster-whisper` 兼容调用及**从零导出 ONNX + x86_64 CANN 8.5.0 交叉编译复现指南**，请查看对应子目录 README：
* [cohere-transcribe-2/README.md](./cohere-transcribe-2/README.md)
* [qwen3-forced-aligner-0.6b/README.md](./qwen3-forced-aligner-0.6b/README.md)
* [whisper-large-v3-turbo/README.md](./whisper-large-v3-turbo/README.md)

---

## 协议与致谢
* 本仓库代码采用 **Apache License 2.0** 开源（详见 [LICENSE](./LICENSE)）。
* 感谢上游开源模型团队：[Cohere Labs](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)（Apache 2.0）、[Alibaba Qwen](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)（Apache 2.0）、[OpenAI / SYSTRAN faster-whisper](https://github.com/SYSTRAN/faster-whisper)（MIT）。
* 友链：[linux.do](https://linux.do)
