"""Create an upstream FP32 reference, or verify/benchmark Nano ONNX and ACL.

The reference and board runs use the same three FLEURS files and no dither.
Reports preserve measured differences rather than treating FP16 as FP32.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "cohere-transcribe-2"))
from acl_cohere import CohereTranscribeAscend, load_audio_16k_mono
from cohere_preprocess import build_static_encoder_inputs

SAMPLES = {
    "en": "en_us-1671__row_000110.wav",
    "ja": "ja_jp-1744__row_000641.wav",
    "zh": "cmn_hans_cn-1759__row_000709.wav",
}


def write_reference(args):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(args.weights)
    processor.feature_extractor.dither = 0.0
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.weights, dtype=torch.float32).eval()
    refs = {}
    for lang, name in SAMPLES.items():
        wav = load_audio_16k_mono(str(args.audio_dir / name))
        inputs = processor.apply_transcription_request(wav, language=lang, transcript_mode="verbatim")
        own = build_static_encoder_inputs(wav, dtype=np.float32)
        features = inputs["input_features"].numpy()
        if features.shape[-1] == 128:
            expected = features[0, :own.valid_mel_len]
        else:
            expected = features[0, :, :own.valid_mel_len].T
        # NumPy FFT/mel filters and Torch float32 differ slightly in rounding.
        np.testing.assert_allclose(own.mel_fp32_valid, expected, atol=5e-4, rtol=5e-4)
        t0 = time.time()
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=448, return_dict_in_generate=True,
                return_alignment_logits=args.reference_timestamps,
            )
        text = processor.decode(output.sequences, skip_special_tokens=True)[0]
        words = []
        if args.reference_timestamps:
            aligned = processor.align_word_timestamps(
                [text], output.alignment_logits, inputs["attention_mask"], language=lang,
                audio_chunk_index=inputs["audio_chunk_index"],
            )[0]
            words = [{"text": w["text"], "start": w["timestamp"][0], "end": w["timestamp"][1]} for w in aligned["chunks"]]
        refs[lang] = {
            "file": name, "duration_s": len(wav) / 16000,
            "preprocess_max_abs_error": float(np.max(np.abs(own.mel_fp32_valid - expected))),
            "text": text, "token_ids": output.sequences[0].tolist(),
            "words": words,
            "official_timestamp_reference": args.reference_timestamps,
        }
        print(f"FP32 [{lang}] {time.time()-t0:.2f}s: {text}", flush=True)
    args.reference.write_text(json.dumps(refs, ensure_ascii=False, indent=2) + "\n")


def verify(args):
    refs = json.loads(args.reference.read_text())
    report = {"backend": args.backend, "samples": {}}
    with CohereTranscribeAscend(str(args.model_home), backend=args.backend) as engine:
        report["load_s"] = engine.load_seconds
        report["memory"] = engine.backend.memory_stats
        for lang in SAMPLES:
            audio = str(args.audio_dir / refs[lang]["file"])
            runs = 1 if args.quick and lang != "en" else 2
            results = [
                engine.transcribe(audio, language=lang, timestamps=True, max_chunk_s=35, dither=0.0)
                for _ in range(runs)
            ]
            a, b = results[0], results[-1]
            tokens = lambda result: [c["token_ids"] for c in result["chunks"]]
            deterministic = (tokens(a) == tokens(b) and a["words"] == b["words"]) if runs == 2 else None
            text_match = b["text"] == refs[lang]["text"]
            token_match = b["chunks"][0]["token_ids"] == refs[lang]["token_ids"]
            words = b["words"]
            valid_times = bool(words) and all(
                0 <= w["start"] <= w["end"] <= b["stats"]["audio_s"] + 0.02
                and (i == 0 or words[i-1]["end"] <= w["start"] + 1e-6)
                for i, w in enumerate(words)
            )
            item = {
                "deterministic": deterministic, "fp32_text_exact": text_match,
                "runs": runs,
                "fp32_tokens_exact": token_match, "valid_timestamps": valid_times,
                "cold": a["stats"], "warm": b["stats"], "text": b["text"],
                "token_ids": b["chunks"][0]["token_ids"], "words": words,
                "ms_per_token": b["chunks"][0]["stats"]["ms_per_tok"],
            }
            if words and [w["text"] for w in words] == [w["text"] for w in refs[lang]["words"]]:
                errors = [abs(w[k] - r[k]) for w, r in zip(words, refs[lang]["words"]) for k in ("start", "end")]
                item["fp32_boundary_mean_ms"] = round(float(np.mean(errors)) * 1000, 3)
                item["fp32_boundary_max_ms"] = round(max(errors) * 1000, 3)
            report["samples"][lang] = item
            print(f"[{lang}] repeat={deterministic} fp32_text={text_match} fp32_tokens={token_match} timestamps={valid_times} {b['stats']}", flush=True)
            print(b["text"], flush=True)
        report["passed"] = all(
            s["deterministic"] is not False and s["valid_timestamps"] and s["fp32_text_exact"]
            for s in report["samples"].values()
        )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if not report["passed"]:
        raise SystemExit(f"Verification differences: inspect {args.report}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-home", type=Path, default=ROOT)
    ap.add_argument("--weights", type=Path, default=ROOT / "weights/cohere-transcribe-2.0-nano")
    ap.add_argument("--audio-dir", type=Path, default=ROOT / "test_audio")
    ap.add_argument("--reference", type=Path, default=ROOT / "ref_pytorch.json")
    ap.add_argument("--write-reference", action="store_true")
    ap.add_argument("--reference-timestamps", action="store_true", help="Also compute official timestamp references (requires matching torchaudio)")
    ap.add_argument("--backend", choices=["acl", "onnx"], default="acl")
    ap.add_argument("--quick", action="store_true", help="Run each language once; repeat only English for determinism")
    ap.add_argument("--report", type=Path, default=ROOT / "logs/verification.json")
    args = ap.parse_args()
    if args.write_reference:
        write_reference(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
