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
