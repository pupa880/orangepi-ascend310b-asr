"""Run real Ascend/CPU comparisons and faster-whisper feature smoke checks."""

import gc
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from faster_whisper import BatchedInferencePipeline, WhisperModel
from faster_whisper.audio import decode_audio, pad_or_trim

from ascend_whisper import AscendWhisperModel


def transcribe(model, audio, **options):
    before = getattr(model, "npu_stats", {}).get("npu_calls", 0)
    start = time.perf_counter()
    segments, info = model.transcribe(audio, temperature=0, **options)
    segments = list(segments)
    elapsed = time.perf_counter() - start
    return {"elapsed_seconds": round(elapsed, 6), "language": info.language,
            "duration": info.duration, "text": "".join(s.text for s in segments),
            "segments": [asdict(s) for s in segments],
            "npu_calls": getattr(model, "npu_stats", {}).get("npu_calls", 0) - before}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--decoder", choices=["cpu", "npu"], default="cpu")
    parser.add_argument("--zh-audio", default=str(Path.home() / "models/asr_zh.wav"))
    parser.add_argument("--en-audio", default=str(Path.home() / "models/asr_en.wav"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    model_path = root / "models/ct2-tiny"
    zh = args.zh_audio
    en = args.en_audio
    en_short = decode_audio(en)[:12 * 16000]
    en_long = np.tile(decode_audio(en), 3)  # 45 s, exercises multiple 30 s windows
    reference = WhisperModel(str(model_path), device="cpu", compute_type="float32", cpu_threads=4)
    features = pad_or_trim(reference.feature_extractor(decode_audio(zh)))
    expected = np.array(reference.encode(features))
    del reference
    gc.collect()
    cpu = WhisperModel(str(model_path), device="cpu", compute_type="int8", cpu_threads=4)
    report = {"model": "tiny", "cpu_threads": 4, "decoder_compute_type": "int8", "checks": {}}
    with AscendWhisperModel(str(model_path), encoder_model_path=root / "models/tiny/encoder.om",
                           decoder_model_dir=root / "models/tiny/decoder" if args.decoder == "npu" else None,
                           cpu_threads=4, local_files_only=True) as npu:
        observed = np.array(npu.encode(features))
        relative_l2 = float(np.linalg.norm(observed - expected) / np.linalg.norm(expected))
        cosine = float(np.dot(observed.ravel(), expected.ravel()) /
                       (np.linalg.norm(observed) * np.linalg.norm(expected)))
        report["encoder_comparison"] = {"shape": list(observed.shape), "relative_l2": relative_l2,
                                         "cosine_similarity": cosine,
                                         "max_abs_error": float(np.abs(observed - expected).max())}
        assert observed.shape == expected.shape and relative_l2 < 0.05 and cosine > 0.99
        print("ENCODER_COMPARISON", json.dumps(report["encoder_comparison"]), flush=True)
        for name, audio, options in [
            ("zh", zh, {"language": "zh", "beam_size": 5}),
            ("en", en_short, {"language": "en", "beam_size": 5}),
        ]:
            baseline = transcribe(cpu, audio, **options)
            hybrid = transcribe(npu, audio, **options)
            hybrid["baseline_cpu"] = baseline
            hybrid["same_text_as_cpu"] = hybrid["text"] == baseline["text"]
            assert hybrid["text"].strip() and hybrid["npu_calls"] > 0
            report["checks"][name] = hybrid
            print(name, json.dumps(hybrid, ensure_ascii=False), flush=True)
        for name, audio, options in [
            ("auto_language", zh, {"beam_size": 1}),
            ("word_timestamps", zh, {"language": "zh", "word_timestamps": True, "beam_size": 1}),
            ("vad", zh, {"language": "zh", "vad_filter": True, "beam_size": 1}),
            ("translation", zh, {"language": "zh", "task": "translate", "beam_size": 1}),
            ("long_audio", en_long, {"language": "en", "beam_size": 1}),
        ]:
            result = transcribe(npu, audio, **options)
            assert result["text"].strip() and result["npu_calls"] > 0
            assert all(np.isfinite(s["start"]) and 0 <= s["start"] <= s["end"] for s in result["segments"])
            if name == "word_timestamps":
                assert any(s["words"] for s in result["segments"])
            if name == "auto_language":
                assert result["language"] == "zh"
            if name == "long_audio":
                assert result["duration"] > 30 and result["npu_calls"] >= 2
            report["checks"][name] = result
            print(name, json.dumps(result, ensure_ascii=False), flush=True)
        batch = BatchedInferencePipeline(model=npu)
        batch_features = npu.encode(np.stack([features, features]))
        assert batch_features.shape[0] == 2
        before = npu.npu_stats["npu_calls"]
        start = time.perf_counter()
        segments, _ = batch.transcribe(en_short, language="en", batch_size=2, beam_size=1)
        segments = list(segments)
        report["checks"]["batch"] = {"elapsed_seconds": time.perf_counter() - start,
                                          "segments": [asdict(s) for s in segments],
                                          "npu_calls": npu.npu_stats["npu_calls"] - before}
        assert segments and npu.npu_stats["npu_calls"] > before
        silence = transcribe(npu, np.zeros(3 * 16000, dtype=np.float32), vad_filter=True, language="zh")
        assert silence["segments"] == []
        report["checks"]["silence_vad"] = silence
        report["npu_stats"] = npu.npu_stats
    target = "logs/decoder/functional-validation.json" if args.decoder == "npu" else "logs/validation.json"
    (root / target).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VALIDATION_OK", flush=True)


if __name__ == "__main__":
    main()
