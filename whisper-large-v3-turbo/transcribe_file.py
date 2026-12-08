"""Transcribe a complete file and export readable and word-level subtitles."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from ascend_whisper import AscendWhisperModel, _timestamp


def subtitle(cues):
    return "".join(f"{index}\n{_timestamp(start, ',')} --> {_timestamp(end, ',')}\n{text}\n\n"
                   for index, (start, end, text) in enumerate(cues, 1))


def wrap(text, limit=20):
    if len(text) <= limit:
        return text
    midpoint = min(limit, len(text)//2)
    candidates = [i+1 for i, char in enumerate(text[:limit]) if char in "，、；,; "]
    split = min(candidates, key=lambda x: abs(x-midpoint)) if candidates else midpoint
    return text[:split].strip() + "\n" + text[split:].strip()


def readable_cues(words):
    cues, group = [], []
    for word in words:
        if group and (word["start"] - group[-1]["end"] > 0.8 or
                      len("".join(x["word"] for x in group)) + len(word["word"]) > 32 or
                      word["end"] - group[0]["start"] > 5.5):
            text = "".join(x["word"] for x in group).strip()
            if text:
                cues.append((group[0]["start"], group[-1]["end"], wrap(text)))
            group = []
        group.append(word)
        if word["word"].rstrip().endswith(("。", "！", "？", "!", "?")):
            text = "".join(x["word"] for x in group).strip()
            if text:
                cues.append((group[0]["start"], group[-1]["end"], wrap(text)))
            group = []
    if group:
        text = "".join(x["word"] for x in group).strip()
        if text:
            cues.append((group[0]["start"], group[-1]["end"], wrap(text)))
    return cues


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio")
    parser.add_argument("--model", choices=["tiny", "small"], default="small")
    parser.add_argument("--decoder", choices=["npu", "cpu"], default="npu")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--language", default="zh")
    parser.add_argument("--output-stem", type=Path, required=True)
    parser.add_argument("--initial-prompt", default="以下是普通话的简体中文字幕。")
    args = parser.parse_args()
    stem = args.output_stem
    stem.parent.mkdir(parents=True, exist_ok=True)
    with AscendWhisperModel(str(root / f"models/ct2-{args.model}"),
                           encoder_model_path=root / f"models/{args.model}/encoder.om",
                           decoder_model_dir=root / f"models/{args.model}/decoder" if args.decoder == "npu" else None,
                           cpu_threads=4, local_files_only=True) as model:
        start = time.perf_counter()
        segments, info = model.transcribe(args.audio, language=args.language,
                                         beam_size=args.beam_size, word_timestamps=True,
                                         vad_filter=True, initial_prompt=args.initial_prompt)
        records, words = [], []
        partial = Path(str(stem) + ".partial.jsonl")
        with partial.open("w", encoding="utf-8") as stream:
            for segment in segments:
                record = asdict(segment)
                records.append(record)
                words.extend(record["words"] or [])
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                print(f"[{segment.start:.2f} --> {segment.end:.2f}] {segment.text}", flush=True)
        report = {"model": args.model, "language": info.language,
                  "duration": info.duration, "duration_after_vad": info.duration_after_vad,
                  "beam_size": args.beam_size, "elapsed_seconds": time.perf_counter()-start,
                  **model.npu_stats, "segments": records, "words": words}
    Path(str(stem) + ".json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(str(stem) + ".words.json").write_text(json.dumps(words, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(str(stem) + ".txt").write_text("\n".join(x["text"].strip() for x in records) + "\n", encoding="utf-8")
    cues = readable_cues(words)
    Path(str(stem) + ".srt").write_text(subtitle(cues), encoding="utf-8")
    word_cues = [(w["start"], w["end"], w["word"].strip()) for w in words
                if w["word"].strip() and w["end"] > w["start"]]
    Path(str(stem) + ".words.srt").write_text(subtitle(word_cues), encoding="utf-8")
    if records and not words:
        raise RuntimeError("Word timestamp output is empty")
    assert all(0 <= w["start"] <= w["end"] <= info.duration + 0.5 for w in words)
    print(json.dumps({k: v for k, v in report.items() if k not in {"segments", "words"}}, ensure_ascii=False), flush=True)
    print(f"Wrote {len(cues)} subtitle cues and {len(words)} word timestamps", flush=True)


if __name__ == "__main__":
    main()
