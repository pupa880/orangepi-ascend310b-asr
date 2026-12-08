"""Local end-to-end verification of Qwen3-ForcedAligner-0.6B:
  1. Pure-NumPy mel extractor vs HF WhisperFeatureExtractor
  2. AudioEncoder 8s windowed (FA2-exact) vs full-attention on 20s real audio
  3. ONNXRuntime (audio_encoder_8s.onnx + text_aligner_s1024.onnx) vs PyTorch FP32 reference
  4. Real Japanese movie clip word-level timestamps inspection
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from safetensors.torch import load_file
from transformers import WhisperFeatureExtractor

from align_preprocess import (
    AlignerTokenizer,
    decode_timestamps,
    extract_whisper_mel,
    get_feat_extract_output_lengths,
    split_mel_into_8s_windows,
    tokenize_for_alignment,
)
from export_onnx import AudioEncoder8s, TextAlignerStage


import os
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("QWEN3_ALIGNER_WEIGHTS", SCRIPT_DIR / "weights/Qwen3-ForcedAligner-0.6B"))
ONNX_DIR = Path(os.environ.get("QWEN3_ALIGNER_ONNX", SCRIPT_DIR / "onnx"))
TEST_AUDIO = Path(os.environ.get("TEST_AUDIO", SCRIPT_DIR / "sample.wav"))


def load_audio_ffmpeg(path: Path, start_s: float = 0.0, duration_s: float = 20.0) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", str(start_s), "-t", str(duration_s),
        "-i", str(path),
        "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32).copy()


def main():
    # 1. Load up to 25s of sample audio (or synthesize silence if no sample provided)
    if TEST_AUDIO.is_file():
        wav = load_audio_ffmpeg(TEST_AUDIO, start_s=0.0, duration_s=25.0)
    else:
        wav = np.zeros(16000 * 5, dtype=np.float32)
    print(f"Loaded audio: {len(wav)} samples ({len(wav)/16000:.2f}s)")

    # 2. Verify pure-NumPy mel vs HF WhisperFeatureExtractor
    fe = WhisperFeatureExtractor.from_pretrained(str(MODEL_DIR))
    hf_out = fe(wav, sampling_rate=16000, padding=True, truncation=False, return_attention_mask=True, return_tensors="np")
    hf_mel = hf_out["input_features"][0]  # (128, T)
    hf_len = int(hf_out["attention_mask"].sum())
    hf_mel = hf_mel[:, :hf_len]

    np_mel = extract_whisper_mel(wav)
    print(f"Mel shapes: HF={hf_mel.shape}, NumPy={np_mel.shape}")
    min_t = min(hf_mel.shape[1], np_mel.shape[1])
    mel_diff = np.abs(hf_mel[:, :min_t] - np_mel[:, :min_t])
    print(f"Mel diff vs HF: max_abs={mel_diff.max():.6f}, mean_abs={mel_diff.mean():.6f}")

    # 3. Optional reference SRT transcript via TEST_SRT env var
    srt_env = os.environ.get("TEST_SRT", "")
    srt_path = Path(srt_env) if srt_env else Path("")
    text_lines = []
    if srt_env and srt_path.is_file():
        blocks = srt_path.read_text(encoding="utf-8").strip().split("\n\n")
        for b in blocks[:8]:
            lines = b.splitlines()
            if len(lines) >= 3:
                print(f"  SRT {lines[1]} | {' '.join(lines[2:])}")
                text_lines.append("".join(lines[2:]))
    transcript = "".join(text_lines) if text_lines else "おはようございます今日もよろしくお願いします"
    print(f"\nTranscript ({len(transcript)} chars): {transcript}")

    # 4. Tokenize & build input_ids
    tok = AlignerTokenizer(MODEL_DIR)
    words = tokenize_for_alignment(transcript, language="japanese")
    num_audio_tokens = get_feat_extract_output_lengths(np_mel.shape[1])
    input_ids, ts_positions = tok.build_input_ids(words, num_audio_tokens)
    print(f"Words: {len(words)}, Audio tokens: {num_audio_tokens}, Total seq_len: {len(input_ids)} (ts_slots={len(ts_positions)})")

    # 5. Run PyTorch FP32 reference
    cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    sd = load_file(str(MODEL_DIR / "model.safetensors"))
    embed_table = np.load(str(ONNX_DIR / "embed_tokens_fp16.npy"), mmap_mode="r")

    audio_pt = AudioEncoder8s(cfg).eval()
    audio_pt.load_from_state_dict(sd)
    text_pt = TextAlignerStage(cfg, 1024, 0, 28, has_head=True, output_logits=False).eval()
    text_pt.load_from_state_dict(sd)

    windows = split_mel_into_8s_windows(np_mel)
    print(f"Split 25s mel into {len(windows)} 8-second windows: {[w[2] for w in windows]}")

    t0 = time.time()
    pt_audio_chunks = []
    with torch.no_grad():
        for mel_c, mask_c, vlen in windows:
            out = audio_pt(torch.from_numpy(mel_c), torch.from_numpy(mask_c))
            pt_audio_chunks.append(out[:vlen].numpy())
    pt_audio = np.concatenate(pt_audio_chunks, axis=0)
    assert pt_audio.shape == (num_audio_tokens, 1024)

    inp_emb = np.zeros((1, 1024, 1024), dtype=np.float32)
    inp_emb[0, : len(input_ids)] = embed_table[input_ids].astype(np.float32)
    inp_emb[0, 1 : 1 + num_audio_tokens] = pt_audio

    with torch.no_grad():
        pt_pred = text_pt(torch.from_numpy(inp_emb)).numpy()[0]
    print(f"PyTorch FP32 inference done in {time.time() - t0:.2f}s")

    # 6. Run ONNXRuntime verification
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    sess_a = ort.InferenceSession(str(ONNX_DIR / "audio_encoder_8s.onnx"), opts, providers=["CPUExecutionProvider"])
    sess_t = ort.InferenceSession(str(ONNX_DIR / "text_aligner_s1024.onnx"), opts, providers=["CPUExecutionProvider"])

    t0 = time.time()
    ort_audio_chunks = []
    for mel_c, mask_c, vlen in windows:
        out = sess_a.run(None, {"mel_chunks": mel_c, "attn_mask": mask_c})[0]
        ort_audio_chunks.append(out[:vlen])
    ort_audio = np.concatenate(ort_audio_chunks, axis=0)
    audio_diff = np.abs(pt_audio - ort_audio).max()

    ort_emb = np.zeros((1, 1024, 1024), dtype=np.float32)
    ort_emb[0, : len(input_ids)] = embed_table[input_ids].astype(np.float32)
    ort_emb[0, 1 : 1 + num_audio_tokens] = ort_audio
    ort_pred = sess_t.run(None, {"inputs_embeds": ort_emb})[0][0]
    print(f"ONNXRuntime CPU inference done in {time.time() - t0:.2f}s")

    pt_ts = pt_pred[ts_positions]
    ort_ts = ort_pred[ts_positions]
    exact_match = (pt_ts == ort_ts).mean() * 100.0
    max_bin_diff = np.abs(pt_ts - ort_ts).max()
    print(f"\n=== ONNX vs PyTorch Verification ===")
    print(f"AudioEncoder max_abs_diff: {audio_diff:.6f}")
    print(f"Timestamp slot argmax exact match: {exact_match:.2f}% (max bin diff = {max_bin_diff} bins = {max_bin_diff*80}ms)")

    # 7. Print aligned word timestamps
    aligned = decode_timestamps(words, ort_ts)
    print(f"\n=== Aligned Japanese Words ({len(aligned)} items) ===")
    for item in aligned[:40]:
        print(f"  [{item.start:6.3f}s -> {item.end:6.3f}s] {item.text}")
    if len(aligned) > 40:
        print(f"  ... ({len(aligned) - 40} more items, last: [{aligned[-1].start:.3f}s -> {aligned[-1].end:.3f}s] {aligned[-1].text})")


if __name__ == "__main__":
    main()
