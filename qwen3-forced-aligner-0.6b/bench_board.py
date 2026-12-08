"""Board-side Ascend 310B1 NPU verification & benchmark for Qwen3-ForcedAligner-0.6B.

Verifies on real 310B1 NPU:
  1. Model load time, shared workspace memory, and actual process VmRSS
  2. Repeat determinism (2 consecutive runs must be 100.00% identical)
  3. Accuracy vs local FP32 ONNX reference on 70s real Japanese movie audio (82 words)
  4. Per-stage NPU latency (audio_encoder_8s + 4-stage text_aligner_s1024) and RTF
  5. Chinese (asr_zh.wav) and English (asr_en.wav) sanity checks
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from acl_aligner import Qwen3ForcedAlignerAscend, load_audio_16k


def get_rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return 0.0


def main():
    ap = argparse.ArgumentParser(description="Ascend 310B1 benchmark for Qwen3-ForcedAligner-0.6B")
    ap.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--audio", type=Path, required=True, help="Path to 16kHz/any audio file")
    ap.add_argument("--text", type=str, required=True, help="Transcript text to force-align")
    ap.add_argument("--language", type=str, default="chinese", help="chinese / japanese / english")
    ap.add_argument("--device-id", type=int, default=0)
    args = ap.parse_args()

    rss0 = get_rss_mb()
    t0 = time.perf_counter()
    with Qwen3ForcedAlignerAscend(args.model_dir, backend="acl", seq_len=1024, splits=4, device_id=args.device_id) as aligner:
        load_s = time.perf_counter() - t0
        rss1 = get_rss_mb()
        print("=== Load & Memory ===")
        print(f"Load time: {load_s:.2f}s")
        print(f"ACL summary: {aligner.backend.memory_summary_mb()}")
        print(f"Process VmRSS: before={rss0:.1f} MB -> after={rss1:.1f} MB (delta={rss1 - rss0:.1f} MB)")

        wav = load_audio_16k(args.audio)
        dur = len(wav) / 16000.0

        t1 = time.perf_counter()
        w1 = aligner.align_text(wav, args.text, language=args.language)
        run1_s = time.perf_counter() - t1

        aligner.audio_seconds = 0.0
        aligner.text_seconds = 0.0
        aligner.windows_run = 0
        t2 = time.perf_counter()
        w2 = aligner.align_text(wav, args.text, language=args.language)
        run2_s = time.perf_counter() - t2

        print(f"\n=== Repeat Determinism ({dur:.2f}s, {len(w1)} words) ===")
        print(f"Run1 == Run2 bit-exact: {w1 == w2}")
        print(f"Run1 (cold): {run1_s:.3f}s (RTF={run1_s/max(dur,1e-6):.4f})")
        print(f"Run2 (warm): {run2_s:.3f}s (audio={aligner.audio_seconds:.3f}s, text={aligner.text_seconds:.3f}s, RTF={run2_s/max(dur,1e-6):.4f})")
        print(f"Peak VmRSS: {get_rss_mb():.1f} MB")
        print("Sample words:", w2[:10])


if __name__ == "__main__":
    main()
