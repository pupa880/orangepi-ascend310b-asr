# Whisper-large-v3-turbo on Ascend 310B1 (`faster-whisper` Compatible)

兼容 [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) API 的 **Ascend 310B1（OrangePi AIpro 20T）全 NPU 加速适配层**，支持 `tiny` / `small` / **`large-v3-turbo`**，将 Whisper Encoder、Cross-KV、Prompt 并行 Prefill、静态 KV-Cache Decoder 及 Beam Cache Reorder 全部卸载到 310B1 NPU 执行。

## 核心工程特性
* **零改动兼容 `faster-whisper` 接口**：`AscendWhisperModel` 继承自 `faster_whisper.WhisperModel`，保留 VAD、语言检测、Beam Search、词级时间戳（DTW）、`initial_prompt` 等完整能力。
* **全 NPU 静态图解码流水线**：
  * `encoder.om`（1.2 GB，`128×3000` Log-Mel 输入）
  * `decoder/cross_kv.om`（26 MB，每 30s 窗预计算 Cross-KV）
  * `decoder/prefill_b1_s256.om`（456 MB，长 prompt 并行预填充）
  * `decoder/decoder_step_b1.om` / `decoder_step_b5.om`（各 431 MB，NPU 原地静态 KV-Cache）
  * `decoder/cache_reorder_b5.om`（53 KB，Beam Search 原地重排）
* **310B1 关键修复**：
  * 全图强制 `--precision_mode=force_fp16 --disable_reuse_memory=1`，规避 CANN 8.5.0 内存复用非确定性 bug；
  * 修复长音频 3 分钟后 DTW 词级时间戳衰减丢词问题。

## 310B1 真机实测（`large-v3-turbo`, `beam_size=1`）
* **速度**：446.8s 中文音频总耗时 `265.0s`（**`1.69x` 实时**，Encoder `79.0s` / Decoder `136.7s` / CPU 词级对齐 `25.0s`）。
* **显存**：约 `11 GiB`（在 23 GiB 香橙派 AIpro 20T 上稳定运行）。

## 跨模型补漏的验证与限制

2026-12-11 在长音频字幕排查中，使用本目录的 Whisper large-v3-turbo 对 Cohere2 遗漏的局部语音补识别。Silero VAD v6 先比较语音区间与主模型词级覆盖，仅有缺口时才加载 Whisper；先释放 Cohere 会话，两个模型串行运行。完整问题分层、统计口径和修复结果见 [Cohere 漏字说明](../cohere-transcribe-2/README.md#漏字与字幕时间戳问题2026-12-11实测)。本目录 `transcribe_file.py` 负责转录，补漏调度与字幕合并需由下游自行实现。

### 局部识别设置与词级保留

- 集成默认使用 `language=ja`（随实际输入语言指定）、`beam_size=1`、`temperature=0`、`condition_on_previous_text=False`、`initial_prompt=None`、`word_timestamps=True`；外层已做 VAD，局部 Whisper 调用设 `vad_filter=False`。
- 窗口最多 12 秒，前后各 0.8 秒上下文；相邻缺口间隔不超过 2 秒时共享上下文。置信不足时最多重试三种上下文，避免连续对白被短 VAD 区间切碎后失去语境。
- 本次遇到过循环输出触发 `No position encodings are defined for positions >= 448`。外部补漏调用限制 `max_new_tokens=224`，并拒绝明显循环；这是调用层的限制与错误隔离，没有在本次修改 Whisper 适配层的位置编码实现或重新训练权重。
- 使用实际模型词级时间，只插入不覆盖主模型已有词的条目。句首低声词不能逐字按 VAD 边界裁掉；零时长子词只在邻近真实词级边界有锚点时合并，无可靠时间则拒绝。此策略不保证不同识别窗口的假设总能无损拼接。
- 不同上下文有文字分歧时写入 `*.fallback.json` 并标记复核；低置信、疑似无语音和重复输出保留拒绝理由。仅覆盖更多语音时间不足以证明候选更正确。

### 实测能解决什么，不能解决什么

独立 Whisper 与局部 Cohere 对照恢复过原块中缺失的句子；也完成过真实命令行 `Cohere 输出 0 词 → Whisper 补入 11 个词级条目 → 导出字幕` 的完整链路，续跑复用两阶段缓存。批量修复最终采用 230 个新增模型词级条目，原主模型条目逐字段保留；不是 Whisper 在全部候选上都识别正确。

Whisper 同样出现过近音字错误、无词级输出和重复循环。某些窗口在不同上下文中产生互相矛盾的文本，或只得到非词语音节；这些结果不能被强行写成对白。完整原片检测到的低声语音，在短切片里重新做 VAD 也可能消失，必要时应沿用完整原片的检测结果或带更多上下文复核。

若词级已有完整文字，只是 LLM 断句把字幕压成零时长或 80 ms，应该修复外部后处理的字符时间映射，不能指望换 ASR 模型解决。同理，[标点恢复模型](../punctuation-restoration-small/README.md)不识别音频、不补漏字，也不修正已有时间轴。

上述实测复用了已记录的板端结果，不等于本 Whisper 适配层已完成全语言、全长音频准确率评测。

## 开箱即用（板端）
1. 下载预编译模型（含 `large-v3-turbo` 全部 `.om` 与配套 CTranslate2 词表/配置）：
   ```bash
   huggingface-cli download pupa-880/whisper-large-v3-turbo-ascend310b1 --local-dir ./models
   ```
2. 运行转录：
   ```bash
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   python transcribe_file.py sample.wav --model large-v3-turbo --language zh --beam-size 1
   ```
   或直接通过脚本启动：
   ```bash
   ./run.sh sample.wav --model large-v3-turbo --language zh --beam-size 1
   ```

## 从零复现（导出 ONNX + 编译 `.om`）
```bash
pip install -r requirements-compile.txt
python download_models.py --model large-v3-turbo
python build_decoder.py --model large-v3-turbo
python build_prefill.py --model large-v3-turbo
python build_cache_reorder.py --model large-v3-turbo
bash compile_encoder.sh large-v3-turbo
bash compile_decoder.sh --model large-v3-turbo cross_kv decoder_step_b1 decoder_step_b5 prefill_b1_s256 cache_reorder_b5
```
