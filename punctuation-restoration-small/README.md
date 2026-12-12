# Punctuation Restoration Small (140M) on Ascend 310B1

将 [`Horizon-Labs/punctuation-restoration-small`](https://huggingface.co/Horizon-Labs/punctuation-restoration-small)（`ModernBertForTokenClassification`，基于 `jhu-clsp/mmBERT-small`，140M 参数，88 语种，Apache 2.0）移植到 **Ascend 310B1（OrangePi AIpro 20T）** 的纯 `pyacl` 静态图推理与导出工程，可用于无标点长文本恢复标点、ASR 字幕漏标点兜底补全与长文本切分。

## 核心架构与工程要点

* **CPU Embedding + NPU 静态主干（`seq_len=512`）**：
  * 上游总参数 140M 中，256k 词表 Embedding 占 **98.3M**（`256000 × 384`），22 层 ModernBERT 主干 + 分类头仅 **~42M**。
  * 导出阶段在 FP32 下预先对词表执行 `embeddings.norm`，存为 CPU `mmap` 只读的 `embed_tokens_fp16.npy`（`187.5 MB`）；NPU 侧仅承载 42M 静态主干 `punc_s512.om`（磁盘 `86 MB`，权重 `81.41 MB`），单窗口 H2D + D2H 拷贝不足 `400 KB`。
  * `full_attention`（每 3 层）与 `sliding_attention`（`local_attention=128`，即 `|i - j| <= 64`）均通过静态加法 mask（`0 / -10000`）在图内表达，无需外部传入 `512 × 512` mask。
* **FP16 数值稳定（`ScaledLayerNorm`）**：
  * ModernBERT-small 第 11–21 层残差流激活峰值达 **`2427–3031`**，在 `force_fp16` 下直接计算原生 `LayerNorm` 的方差（`3031^2 ≈ 9.19 × 10^6 > 65504`）会溢出为 `Inf/NaN`。
  * 全部 `LayerNorm` 替换为缩放不变的 **`ScaledLayerNorm`**（先按通道最大值缩放再求均值与方差），在纯 `force_fp16` 下实现零 `NaN` 且与独立 PyTorch FP32 基准 100% 逐 token 一致。
* **零重依赖板端运行时**：
  * [acl_punctuate.py](./acl_punctuate.py) 不依赖 `torch` / `transformers`，仅需系统 CANN `acl` + `numpy` + `tokenizers`（由 [pyproject.toml](./pyproject.toml) 与 [uv.lock](./uv.lock) 管理）。
  * 支持纯文本滑窗恢复（默认 `chunk_tokens=400, overlap_tokens=50`，自动映射中文/日文全角标点 `，。？：——`）以及面向 ASR 字幕流程的 `punctuate_words()`（按字符偏移把预测标点附着回词级时间戳列表，不改动任何时间戳）。

## 310B1 真机实测数据（CANN 8.5.0）

数据记录于 [validation.json](./validation.json)（上游锁定修订 `23399c0377ed6202a3b8a79265087db6f92bafc8`，硬件 OrangePi AIpro 20T / `Ascend310B1`，Python `3.10.12`）：

* **NPU 显存占用**：总计 **`820.97 MB`（0.80 GiB）**（权重 `81.41 MB` + `--disable_reuse_memory=1` Workspace `739.57 MB`），模型加载耗时 `4.81s`。
* **精度与确定性（6 样本 × 3 次重复，共 698 tokens）**：
  * 6 组样本（`zh_sub7` 58s 真实口播无标点段落、`zh_short`、`en`、`ja`、`mixed_zh_en`、431-token 双窗口 `zh_multi_window`）在 Ascend 310B1 上与独立未修改 PyTorch FP32 参考 [ref_pytorch.json](./ref_pytorch.json) 达到 **698/698（100.00%）逐 token 一致**，输出文本逐字一致。
  * 每组连续运行 **3 次**，结果 **100% 逐比特确定**。
* **推理速度（不含模型加载）**：
  * 单 512-token 窗口：**`156.6–158.1 ms`**（双窗口 431 token 为 `316.2 ms`）。
  * 真实 ASR 词级 JSON 端到端烟雾测试（7.5 分钟中文视频，2091 词，仅对无标点长段兜底补标点）：**`0.343s`**，标点词数由 `99` 恢复至 `138`。
* **已知限制**：
  * 遵循上游模型能力边界，仅预测 5 类标点（`.` `,` `?` `:` `-`，CJK 自动映射为 `。` `，` `？` `：` `——`），不恢复感叹号、引号或括号。
  * 当前板端校验覆盖 6 条代表性多语种样本（中/英/日/混排/双窗口）与 1 份真实中文 ASR 词级结果，未在板端重跑完整 88 语种 FLORES/FLEURS 评测集。

698/698 表示这 6 份样本的预测标签与上游独立 FP32 实现一致，不是人工标注标点准确率；每份重复 3 次也不等于 18 份独立样本。以上为已有板端记录，本次发布复用这些结果，不重复运行推理或基准测试。

## 能力边界：补标点不等于补漏字或强制对齐

本模型接收文本，不接收音频。`punctuate_words()` 按原词的字符偏移附着标点，保留条目数、`start` / `end` 及其他字段；它不会重新估计时间戳，也不会补回 ASR 未识别的字词。默认模式会重新恢复已有文本的标点；`--only-unpunctuated` 仅给满足长度阈值的无标点片段追加预测标点。

如果词级结果已有文字，但 LLM 断句把字幕压成 0 或 80 ms，应该修复字幕工具的时间映射；如果有音频对白而词级缺失，应做 VAD 缺口检测与局部 ASR 补识别。这两类问题及本次会话的处理范围见 [Cohere 漏字与时间戳说明](../cohere-transcribe-2/README.md#漏字与字幕时间戳问题2026-12-11实测)。标点恢复可以辅助后续规则断句，但不保证语义断句正确，也不能修复原本已经错位的词级时间。

## 下载预编译部署包

Hugging Face 发布地址：[pupa-880/punctuation-restoration-small-ascend310b1](https://huggingface.co/pupa-880/punctuation-restoration-small-ascend310b1)。目标为 **Ascend310B1 + CANN 8.5.0**；其他昇腾型号应重新编译并验证，不能直接套用该 `.om`。

```bash
# 已安装 HF CLI 时无需重复安装
uv tool install huggingface_hub
hf download pupa-880/punctuation-restoration-small-ascend310b1 \
  --local-dir ./models/punctuation-restoration-small
cd models/punctuation-restoration-small
sha256sum -c SHA256SUMS
uv sync --locked --python /usr/bin/python3.10
bash run.sh --text "今天天气很好我们去公园散步吧你觉得怎么样"
```

部署包包含 `om/punc_s512.om`、`embed_tokens_fp16.npy`、`tokenizer.json`、`runtime_config.json`、独立运行所需的代码和 uv 依赖、验证摘要、许可证/上游归属说明及 `SHA256SUMS`。运行不需要下载原始 PyTorch 权重或安装 `torch` / `transformers`；`acl` 由系统 CANN 环境提供，不能用 PyPI 同名包替代。CPU ONNX 验证需要另外导出 ONNX 并安装相应依赖。

上游固定修订为 `23399c0377ed6202a3b8a79265087db6f92bafc8`；发布的是转换后的部署资产，保留上游 Apache 2.0 许可证及 NOTICE。GitHub 只保存代码、依赖和紧凑验证记录，大型模型文件与缓存保持忽略。

## 板端运行

在板端安装 `uv` 与 CANN 后（需先将 `om/punc_s512.om`、`embed_tokens_fp16.npy`、`tokenizer.json`、`runtime_config.json` 放入本目录）：

```bash
cd punctuation-restoration-small
uv sync --frozen --python /usr/bin/python3.10

# 1. 纯文本加标点
bash run.sh --text "今天天气很好我们去公园散步吧你觉得怎么样"

# 2. 长文本文件加标点
bash run.sh --file input.txt --out output.txt

# 3. 给 ASR 词级 words.json 补标点（保留全部词级时间戳；--only-unpunctuated 仅修复无标点长段）
bash run.sh --words-json /path/to/audio.words.json --only-unpunctuated --out /path/to/restored.words.json
```

运行板端回归与测速：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
.venv/bin/python bench_board.py --backend acl --repeats 3
```

## 从零复现（x86_64 导出 ONNX + ATC 交叉编译）

1. 在独立 Python 3.11+ 导出环境安装仓库根目录 `requirements-export.txt` 的依赖，再下载固定修订权重（板端 Python 3.10 的 uv 环境只用于运行）：
   ```bash
   python download_model.py
   ```
2. 导出 `onnx/punc_s512.onnx`、`embed_tokens_fp16.npy`、`runtime_config.json`、`tokenizer.json` 并生成独立 FP32 参考 `ref_pytorch.json`：
   ```bash
   python export_onnx.py
   ```
3. 本地 ONNX 精度校验 + 词时间戳保留校验 + Mock `pyacl` 生命周期校验：
   ```bash
   python verify_local.py
   ```
4. 交叉编译 `om/punc_s512.om`（建议在工作站下限制内存与 `TE_PARALLEL_COMPILER=1`）：
   ```bash
   systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=700% \
     env CANN_ENV=/path/to/ascend-toolkit/set_env.sh \
         CANN_PY311_DIR=/path/to/py311 \
         TE_PARALLEL_COMPILER=1 \
         SOC_VERSION=Ascend310B1 \
     bash compile_om.sh
   ```
