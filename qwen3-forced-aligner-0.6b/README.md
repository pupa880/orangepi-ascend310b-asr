# Qwen3-ForcedAligner-0.6B on Ascend 310B1

将 [`Qwen/Qwen3-ForcedAligner-0.6B`](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)（Apache 2.0）移植到 **Ascend 310B1（OrangePi AIpro 20T）** 的纯 `pyacl` 词级强制时间戳对齐引擎。

## 核心架构与特性
* **8 秒静态音频编码窗（`audio_encoder_8s.om`）**：
  * 贴合官方 AuT 编码器的 8 秒块对角注意力结构（`[8, 1, 128, 100]` → `[104, 1024]`），Workspace 仅 `183.1 MB`，支持任意长度音频零误差切窗拼接。
* **4 段共享 Workspace 文本对齐器（`text_aligner_s1024_p0of4..p3of4.om`）**：
  * 28 层 Qwen3-0.6B 拆为 4 × 7 层静态图，通过 `acl.mdl.load_from_file_with_mem` 共享同一块 `1542.5 MB` Workspace，阶段间零拷贝 Ping-Pong 传输，显存从单图 `6.96 GB` 降至 **`2.94 GiB`**，且全程开启 `--disable_reuse_memory=1` 保证逐比特确定性。
* **FP16 溢出治理**：采用 **`Scaled-RMSNorm`** 消除深层残差（峰值 `7317`）引起的 FP16 溢出。
* **标点无损保留与多语种分词**：内置纯 NumPy Whisper 128-bin Mel 提取、中/日（`janome`）/英分词与标点无损附着、以及官方 LIS 单调时间修复（`fix_timestamp`）。

## 310B1 真机实测数据（CANN 8.5.0）
* **显存占用**：总计 **`3008.1 MB`（2.94 GiB）**（权重 `1465.6 MB` + 共享 Workspace `1542.5 MB`），宿主 `VmRSS` 峰值 `863.6 MB`，加载 `14.4s`。
* **对齐精度**：70 秒真实日语音频（82 词 / 164 边界）对比本机 FP32 ONNX：**`164/164（100.00%）` 0.00 ms 精确一致**，双次运行逐比特相同。
* **实测速度**：70.0s 音频总耗时 **`8.26s`**（`RTF = 0.118`，约 **8.5x 实时**；`audio_enc=1.25s`, `text_align=6.88s`）。

## 开箱即用（板端）
1. 下载预编译模型（`Ascend310B1` + `CANN 8.5.0`）：
   ```bash
   huggingface-cli download pupa-880/qwen3-forced-aligner-0.6b-ascend310b1 --local-dir .
   ```
2. 对单段文本强制对齐或重对齐已有 SRT：
   ```bash
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   python acl_aligner.py align sample.wav --text "今天天气很好，我们出去散步吧。" --language chinese
   python acl_aligner.py realign sample.wav input.srt --language japanese --out-json words.json
   ```
3. 运行板端基准测试：
   ```bash
   python bench_board.py --audio sample.wav --text "今天天气很好。" --language chinese
   ```

## 从零复现（x86_64 导出 ONNX + ATC 交叉编译）
```bash
pip install -r ../requirements-export.txt
huggingface-cli download Qwen/Qwen3-ForcedAligner-0.6B --local-dir ./weights/Qwen3-ForcedAligner-0.6B
python export_onnx.py --model-dir ./weights/Qwen3-ForcedAligner-0.6B --out-dir ./onnx
python test_aligner.py
CANN_ENV=/path/to/ascend-toolkit/set_env.sh SOC_VERSION=Ascend310B1 bash compile_om.sh audio
CANN_ENV=/path/to/ascend-toolkit/set_env.sh SOC_VERSION=Ascend310B1 bash compile_om.sh text_s1024_split4
```
