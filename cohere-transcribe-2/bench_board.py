"""OrangePi Ascend 310B1 verification & benchmark script for Cohere Transcribe 2 (2B).

Checks:
  1. Load time, NPU weights/workspace memory, host VmRSS before/after/peak.
  2. Repeat determinism (Run1 == Run2 bit-exact token IDs).
  3. Accuracy vs local FP32 PyTorch reference (EN, JA, ZH official test WAVs).
  4. Native 10ms/80ms timestamps monotonicity & timing overhead.
  5. Real-time factor (speed_x) and ms/token on 310B1 NPU 0.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acl_cohere import CohereTranscribeAscend


def get_rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-home", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--audio-dir", default=None, help="Directory containing en/ja/zh reference WAVs")
    ap.add_argument("--ref-json", default=None)
    ap.add_argument("--extra-audio", default=None, help="Optional extra long audio file to benchmark")
    ap.add_argument("--extra-lang", default="ja")
    ap.add_argument("--device-id", type=int, default=0)
    args = ap.parse_args()

    audio_dir = args.audio_dir or os.path.join(args.model_home, "test_audio")
    ref_json = args.ref_json or os.path.join(args.model_home, "ref_pytorch.json")
    refs = json.load(open(ref_json, encoding="utf-8"))

    rss0 = get_rss_mb()
    print(f"VmRSS before load: {rss0:.1f} MB")

    with CohereTranscribeAscend(
        args.model_home,
        backend="acl",
        device_id=args.device_id,
        load_alignment_head=True,
    ) as engine:
        rss_load = get_rss_mb()
        print(f"Loaded in {engine.load_seconds:.2f}s | VmRSS after load: {rss_load:.1f} MB")
        print(f"ACL Memory: {json.dumps(engine.backend.memory_stats, indent=2)}")

        # Warmup + cold/warm + repeat determinism on EN/JA/ZH
        for lang in ("en", "ja", "zh"):
            wav_path = os.path.join(audio_dir, refs[lang]["file"])
            r1 = engine.transcribe(wav_path, language=lang, transcript_mode="verbatim", timestamps=True, max_chunk_s=35.0, dither=0.0)
            r2 = engine.transcribe(wav_path, language=lang, transcript_mode="verbatim", timestamps=True, max_chunk_s=35.0, dither=0.0)
            bit_exact = (r1["chunks"][0]["token_ids"] == r2["chunks"][0]["token_ids"])
            ref_tok_exact = (r2["chunks"][0]["token_ids"] == refs[lang]["token_ids"])
            ref_txt_exact = (r2["text"] == refs[lang]["text"])
            words = r2["words"]
            mono = all(
                words[i]["start"] <= words[i]["end"]
                and (i == 0 or words[i - 1]["end"] <= words[i]["start"] + 1e-6)
                for i in range(len(words))
            )
            print(
                f"\n[{lang}] ({refs[lang]['duration_s']}s) "
                f"Run1==Run2={bit_exact} | vs_FP32_tok={ref_tok_exact} | vs_FP32_txt={ref_txt_exact}"
            )
            print(f"  Run1 (cold): {r1['stats']}")
            print(f"  Run2 (warm): {r2['stats']} | ms/tok={r2['chunks'][0]['stats']['ms_per_tok']}")
            print(f"  Words: {len(words)} (mono={mono}) | sample={words[:3]}")
            print(f"  NPU: {r2['text']}")
            if not ref_txt_exact:
                print(f"  REF: {refs[lang]['text']}")

        if args.extra_audio and os.path.exists(args.extra_audio):
            print(f"\n=== Extra audio benchmark: {args.extra_audio} (lang={args.extra_lang}) ===")
            rext = engine.transcribe(args.extra_audio, language=args.extra_lang, transcript_mode="verbatim", timestamps=True)
            print(f"  Stats: {rext['stats']}")
            print(f"  Words: {len(rext['words'])}")
            print(f"  Text preview: {rext['text'][:240]}...")

        print(f"\nPeak/final VmRSS: {get_rss_mb():.1f} MB")


if __name__ == "__main__":
    main()
