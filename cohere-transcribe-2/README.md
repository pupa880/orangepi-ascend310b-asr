# Cohere Transcribe 2 (2B) on Ascend 310B1

将 [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)（2B 参数，Apache 2.0）移植到 **Ascend 310B1（OrangePi AIpro 20T）** 的纯 `pyacl` 静态图推理与导出工程。

## 核心架构与特性
* **6 + 1 分段共享 Workspace 静态图**：
  * **Encoder**：48 层 FastConformer（`d=1280`, 8 头, `8x` Conv2D 下采样, 固定 35s 窗口 `T_MEL=3504 -> T_ENC=438`），拆为 `enc_p0..enc_p5.om`（每段 8 层），其中 `enc_p1`/`enc_p3` 旁路导出 `h_l8`/`h_l24` 供原生时间戳头，`enc_p5` 一次性预计算全部 8 层 Decoder Cross-KV。
  * **Decoder**：8 层 GQA（`8Q/4KV`, `d=1024`, 词表 `16384`, 单 `.om` 仅 `259 MB`），采用序列优先 `[512, 8, 4, 128]` 静态 KV-Cache，每步仅两次 **16 KB D2D `memcpy`** 原地更新，KV 全程驻留 NPU。
  * **FP16 数值稳定**：全部 `RMSNorm` 替换为 **`Scaled-RMSNorm`**，48 层 `BatchNorm1d` 在 FP64 下精确折叠进 `depthwise_conv`，彻底消除残差峰值 `8633` 带来的 FP16 溢出。
* **原生 10ms / 80ms 词级时间戳**：纯 NumPy Viterbi CTC + Boundary DP 对齐，零 `torch`/`torchaudio` 依赖，支持中日文标点无损附着。
* **推理默认保护（2B / Nano 共用）**：默认启用官方 `dither=1e-5`（固定种子确定性抖动，避免纯数字静音归一化退化，可用 `--dither 0` 关闭）、纯数字静音短路（峰值 `< 1e-6` 直接跳过编解码）以及高阈值失控重复安全阀（仅在连续重复 `8–24` 次 / `48–70+` token 或 `80` token 低多样性漂移时提前中止，避免误伤正常重复口语，可用 `--no-repetition-guard` 关闭）。
* **支持语言（14 语种）**：`zh`, `ja`, `en`, `ko`, `vi`, `ar`, `de`, `el`, `es`, `fr`, `it`, `nl`, `pl`, `pt`（支持 `language=None` 自动语种检测，以及 `--mode verbatim` / `--mode clean` 两种风格）。

## 310B1 真机实测数据（CANN 8.5.0）
* **显存占用**：总计 **`5432.75 MB`（5.31 GiB）**（7 个 `.om` 权重 `4072.3 MB` + 共享单一 Workspace `1360.4 MB`），宿主 `VmRSS` 峰值 `949.6 MB`。
* **精度与确定性**：官方 FLEURS `en` / `zh` 样本与 PyTorch FP32 **100% 逐 token 一致**，`ja` 100% 字符一致；双次运行逐比特确定（`--disable_reuse_memory=1`）。
* **实测速度（含原生 10ms 时间戳）**：
  * 10s 英文：`1.97x` 实时（`5.10s`，Decoder `53.7 ms/tok`）
  * 10s 日文：`2.08x` 实时（`4.82s`，Decoder `53.5 ms/tok`）
  * 25s 中文：`2.55x` 实时（`9.80s`，Decoder `54.6 ms/tok`）
  * 5 分钟中文实测视频：`2.21x` 实时（`136.0s` / `300.0s`）

## 开箱即用（板端）
1. 下载预编译模型（`Ascend310B1` + `CANN 8.5.0`）：
   ```bash
   huggingface-cli download pupa-880/cohere-transcribe-2.0-ascend310b1 --local-dir .
   ```
2. 执行推理：
   ```bash
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   python acl_cohere.py sample.wav --language zh --timestamps --mode verbatim --max-chunk-s 20
   # 也支持 --language ja / en 或不传 --language 自动检测；--max-chunk-s 默认 20s（<=35s），可显著提升长段中文标点稳定性
   # 默认 --dither 1e-5 并启用高阈值重复安全阀，可按需传 --dither 0 或 --no-repetition-guard
   ```

## 从零复现（x86_64 导出 ONNX + ATC 交叉编译）
1. 在 x86_64 主机下载官方权重并安装导出依赖：
   ```bash
   pip install -r ../requirements-export.txt
   huggingface-cli download CohereLabs/cohere-transcribe-2.0 --local-dir ./weights/cohere-transcribe-2.0
   ```
2. 导出 7 段静态 ONNX + `embed_tokens_fp16.npy` + `alignment_head.npz`：
   ```bash
   python export_onnx.py --model-dir ./weights/cohere-transcribe-2.0 --out-dir ./onnx
   ```
3. 本地 ONNX 校验 + Mock ACL 生命周期测试：
   ```bash
   python verify_local.py
   ```
4. 交叉编译 7 个 `.om`（如为其他昇腾芯片，可设 `SOC_VERSION=Ascend310B4` 等）：
   ```bash
   CANN_ENV=/path/to/ascend-toolkit/set_env.sh SOC_VERSION=Ascend310B1 bash compile_om.sh
   ```
   > 提示：若 x86_64 主机系统 Python 非 3.11，可额外设置 `CANN_PY311_DIR=/path/to/py311_venv` 供 ATC 内部使用。
