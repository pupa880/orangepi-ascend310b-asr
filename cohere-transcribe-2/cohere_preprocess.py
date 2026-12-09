"""Pure-NumPy preprocessing, chunking, tokenization, and native CTC+Boundary alignment
for CohereLabs/cohere-transcribe-2.0 (zero torch/transformers/torchaudio dependency at runtime).
"""

from __future__ import annotations

import json
import math
import os
import unicodedata
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from tokenizers import Tokenizer, pre_tokenizers


# Model constants (matching CohereLabs/cohere-transcribe-2.0)
SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 128
PREEMPHASIS = 0.97
NORM_EPS = 1e-5
DEFAULT_DITHER = 1e-5
LOG_ZERO_GUARD = float(2**-24)
MAX_AUDIO_CLIP_S = 35.0
OVERLAP_CHUNK_S = 5.0
MIN_ENERGY_WINDOW_SAMPLES = 1600
SUBSAMPLING_FACTOR = 8

# Static Ascend 310B1 graph dimensions
# 35.0s = 560000 samples -> 3500 mel frames; 3504 = 8 * 438 is exact multiple of 8
T_MEL = 3504
T_SUB1 = 1752
T_SUB2 = 876
T_ENC = 438
MAX_DEC_LEN = 512

LANGUAGES = {
    "ar", "de", "el", "en", "es", "fr", "it",
    "ja", "ko", "nl", "pl", "pt", "vi", "zh",
}
NO_SPACE_LANGS = {"ja", "zh"}
TRANSCRIPT_MODES = {"verbatim", "clean"}


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray | float:
    """Slaney mel scale matching transformers.audio_utils.hertz_to_mel(..., mel_scale='slaney')."""
    min_log_hz = 1000.0
    min_log_mel = 15.0  # 1000 / (200/3)
    logstep = 27.0 / np.log(6.4)
    freq_arr = np.asarray(freq, dtype=np.float64)
    mels = 3.0 * freq_arr / 200.0
    high = freq_arr >= min_log_hz
    mels = np.where(high, min_log_mel + np.log(np.maximum(freq_arr, 1e-12) / min_log_hz) * logstep, mels)
    return float(mels) if np.ndim(freq) == 0 else mels


def _mel_to_hz_slaney(mels: np.ndarray | float) -> np.ndarray | float:
    """Inverse Slaney mel scale matching transformers.audio_utils.mel_to_hertz(..., mel_scale='slaney')."""
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    mel_arr = np.asarray(mels, dtype=np.float64)
    freqs = 200.0 * mel_arr / 3.0
    high = mel_arr >= min_log_mel
    freqs = np.where(high, min_log_hz * np.exp(logstep * (mel_arr - min_log_mel)), freqs)
    return float(freqs) if np.ndim(mels) == 0 else freqs


def build_slaney_mel_filters(
    num_frequency_bins: int = N_FFT // 2 + 1,
    num_mel_filters: int = N_MELS,
    min_frequency: float = 0.0,
    max_frequency: float = SAMPLE_RATE / 2.0,
    sampling_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Exact match to transformers.audio_utils.mel_filter_bank(..., norm='slaney', mel_scale='slaney').

    Returns array of shape [num_mel_filters, num_frequency_bins], float32.
    """
    mel_min = _hz_to_mel_slaney(min_frequency)
    mel_max = _hz_to_mel_slaney(max_frequency)
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2, dtype=np.float64)
    filter_freqs = _mel_to_hz_slaney(mel_freqs)
    fft_freqs = np.linspace(0.0, sampling_rate / 2.0, num_frequency_bins, dtype=np.float64)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))

    # Slaney area normalization
    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    fb *= enorm[None, :]
    return np.ascontiguousarray(fb.T.astype(np.float32))


_MEL_FILTERS_CACHE: np.ndarray | None = None
_HANN_WINDOW_CACHE: np.ndarray | None = None


def _get_mel_filters() -> np.ndarray:
    global _MEL_FILTERS_CACHE
    if _MEL_FILTERS_CACHE is None:
        _MEL_FILTERS_CACHE = build_slaney_mel_filters()
    return _MEL_FILTERS_CACHE


def _get_hann_window() -> np.ndarray:
    """Match torch.hann_window(400, periodic=False) centered in n_fft=512."""
    global _HANN_WINDOW_CACHE
    if _HANN_WINDOW_CACHE is None:
        n = np.arange(WIN_LENGTH, dtype=np.float64)
        w = 0.5 * (1.0 - np.cos(2.0 * np.pi * n / (WIN_LENGTH - 1)))
        padded = np.zeros(N_FFT, dtype=np.float32)
        pad_left = (N_FFT - WIN_LENGTH) // 2
        padded[pad_left : pad_left + WIN_LENGTH] = w.astype(np.float32)
        _HANN_WINDOW_CACHE = padded
    return _HANN_WINDOW_CACHE


def split_audio_chunks_energy(
    waveform: np.ndarray,
    sampling_rate: int = SAMPLE_RATE,
    max_audio_clip_s: float = MAX_AUDIO_CLIP_S,
    overlap_chunk_second: float = OVERLAP_CHUNK_S,
    min_energy_window_samples: int = MIN_ENERGY_WINDOW_SAMPLES,
) -> list[tuple[np.ndarray, float]]:
    """Split waveform > (max_audio_clip_s - overlap_chunk_second) at quietest energy points.

    Matches CohereAsrFeatureExtractor._split_audio_chunks_energy exactly.
    Returns list of (chunk_waveform_fp32, start_time_seconds).
    """
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    total_samples = wav.shape[0]
    fast_path_samples = max(0, int(round((max_audio_clip_s - overlap_chunk_second) * sampling_rate)))
    chunk_size = max(1, int(round(max_audio_clip_s * sampling_rate)))
    boundary_context = max(1, int(round(overlap_chunk_second * sampling_rate)))

    if total_samples <= fast_path_samples or total_samples <= chunk_size:
        return [(wav, 0.0)]

    chunks: list[tuple[np.ndarray, float]] = []
    idx = 0
    while idx < total_samples:
        if idx + chunk_size >= total_samples:
            chunks.append((wav[idx:total_samples], idx / sampling_rate))
            break

        search_start = max(idx, idx + chunk_size - boundary_context)
        search_end = min(idx + chunk_size, total_samples)
        if search_end <= search_start:
            split_point = idx + chunk_size
        else:
            segment = wav[search_start:search_end]
            if segment.shape[0] <= min_energy_window_samples:
                split_point = (search_start + search_end) // 2
            else:
                min_energy = float("inf")
                quietest_idx = search_start
                upper = segment.shape[0] - min_energy_window_samples
                for i in range(0, upper, min_energy_window_samples):
                    w = segment[i : i + min_energy_window_samples]
                    energy = float(np.sqrt(np.mean(w * w)))
                    if energy < min_energy:
                        min_energy = energy
                        quietest_idx = search_start + i
                split_point = quietest_idx

        split_point = max(idx + 1, min(split_point, total_samples))
        chunks.append((wav[idx:split_point], idx / sampling_rate))
        idx = split_point

    return [(c, t) for c, t in chunks if c.shape[0] > 0]


def extract_log_mel(waveform: np.ndarray, dither: float = 0.0) -> tuple[np.ndarray, int]:
    """Extract normalized 128-bin log-mel spectrogram matching CohereAsrFeatureExtractor.

    Args:
        waveform: 1-D float32 array at 16 kHz (<= 35s).
        dither: optional deterministic dither std (default 0.0; official uses 1e-5).

    Returns:
        (mel_features [T, 128] float32, valid_mel_frames int).
        Note: T = floor(len(waveform) / 160) + 1 (torch.stft center=True),
        while valid_mel_frames = len(waveform) // 160 (official attention_mask).
    """
    wav = np.asarray(waveform, dtype=np.float32).copy()
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    n_samples = wav.shape[0]
    if n_samples == 0:
        raise ValueError("Empty waveform")

    if dither > 0.0:
        rng = np.random.default_rng(n_samples)
        wav = wav + (dither * rng.standard_normal(n_samples)).astype(np.float32)

    # Preemphasis
    if PREEMPHASIS is not None and PREEMPHASIS != 0.0:
        wav_pre = np.empty_like(wav)
        wav_pre[0] = wav[0]
        wav_pre[1:] = wav[1:] - PREEMPHASIS * wav[:-1]
        wav = wav_pre

    # STFT matching torch.stft(..., n_fft=512, hop_length=160, win_length=400, center=True, pad_mode='constant')
    pad_amount = N_FFT // 2
    wav_padded = np.pad(wav, (pad_amount, pad_amount), mode="constant", constant_values=0.0)
    num_stft_frames = 1 + (wav_padded.shape[0] - N_FFT) // HOP_LENGTH
    stride = wav_padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        wav_padded,
        shape=(num_stft_frames, N_FFT),
        strides=(HOP_LENGTH * stride, stride),
    )
    window = _get_hann_window()
    spec = np.fft.rfft(frames * window[None, :], n=N_FFT, axis=-1)
    power = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)  # [T, 257]

    mel_filters = _get_mel_filters()  # [128, 257]
    mel_spec = power @ mel_filters.T  # [T, 128]
    mel_spec = np.log(mel_spec + LOG_ZERO_GUARD).astype(np.float32)

    # Valid frame count (matches CohereAsrFeatureExtractor line 352)
    valid_frames = int((n_samples + N_FFT // 2 * 2 - N_FFT) // HOP_LENGTH)
    valid_frames = max(1, min(valid_frames, num_stft_frames))

    # Zero-mean unit-variance normalization over valid frames only
    valid_mel = mel_spec[:valid_frames]
    # Long, quiet bands magnify float32 accumulation error after normalization.
    # Accumulate statistics in float64, then return the usual float32 features.
    mean = valid_mel.mean(axis=0, keepdims=True, dtype=np.float64)
    if valid_frames > 1:
        var = ((valid_mel.astype(np.float64) - mean) ** 2).sum(axis=0, keepdims=True) / float(valid_frames - 1)
    else:
        var = np.zeros_like(mean)
    std = np.sqrt(var)
    mel_norm = (mel_spec - mean) / (std + NORM_EPS)
    mel_norm[valid_frames:] = 0.0
    return np.ascontiguousarray(mel_norm, dtype=np.float32), valid_frames


def subsampling_output_length(mel_len: int) -> tuple[int, int, int]:
    """Return valid lengths after Conv2D layers 1, 2, 3 (kernel=3, stride=2, pad=1)."""
    l1 = (mel_len + 2 - 3) // 2 + 1
    l2 = (l1 + 2 - 3) // 2 + 1
    l3 = (l2 + 2 - 3) // 2 + 1
    return l1, l2, l3


@dataclass
class StaticEncoderInputs:
    mel_padded: np.ndarray        # [1, T_MEL, 128] fp16
    sub_mask1: np.ndarray         # [1, 1, T_SUB1, 1] fp16 (0/1)
    sub_mask2: np.ndarray         # [1, 1, T_SUB2, 1] fp16 (0/1)
    sub_mask3: np.ndarray         # [1, 1, T_ENC, 1] fp16 (0/1)
    enc_attn_mask: np.ndarray     # [1, 1, T_ENC, T_ENC] fp16 (0 / -10000)
    enc_conv_mask: np.ndarray     # [1, 1, T_ENC] fp16 (0/1)
    cross_attn_mask: np.ndarray   # [1, 1, 1, T_ENC] fp16 (0 / -10000)
    valid_mel_len: int
    valid_enc_len: int
    mel_fp32_valid: np.ndarray    # [valid_mel_len, 128] fp32 (for optional 10ms boundary head)


def build_static_encoder_inputs(
    waveform: np.ndarray,
    dither: float = 0.0,
    dtype=np.float16,
    neg_inf: float = -10000.0,
) -> StaticEncoderInputs:
    """Build all static-shape tensors for a single <=35s audio chunk."""
    mel_norm, valid_mel = extract_log_mel(waveform, dither=dither)
    if valid_mel > T_MEL:
        valid_mel = T_MEL
    mel_pad = np.zeros((1, T_MEL, N_MELS), dtype=np.float32)
    mel_pad[0, :valid_mel, :] = mel_norm[:valid_mel]

    l1, l2, l3 = subsampling_output_length(valid_mel)
    l1 = min(l1, T_SUB1)
    l2 = min(l2, T_SUB2)
    l3 = min(l3, T_ENC)

    sub_mask1 = np.zeros((1, 1, T_SUB1, 1), dtype=dtype)
    sub_mask1[0, 0, :l1, 0] = 1.0
    sub_mask2 = np.zeros((1, 1, T_SUB2, 1), dtype=dtype)
    sub_mask2[0, 0, :l2, 0] = 1.0
    sub_mask3 = np.zeros((1, 1, T_ENC, 1), dtype=dtype)
    sub_mask3[0, 0, :l3, 0] = 1.0

    # Bidirectional attention mask: key positions >= l3 are masked with neg_inf
    enc_attn_mask = np.full((1, 1, T_ENC, T_ENC), neg_inf, dtype=dtype)
    enc_attn_mask[0, 0, :, :l3] = 0.0

    enc_conv_mask = np.zeros((1, 1, T_ENC), dtype=dtype)
    enc_conv_mask[0, 0, :l3] = 1.0

    cross_attn_mask = np.full((1, 1, 1, T_ENC), neg_inf, dtype=dtype)
    cross_attn_mask[0, 0, 0, :l3] = 0.0

    return StaticEncoderInputs(
        mel_padded=np.ascontiguousarray(mel_pad.astype(dtype)),
        sub_mask1=np.ascontiguousarray(sub_mask1),
        sub_mask2=np.ascontiguousarray(sub_mask2),
        sub_mask3=np.ascontiguousarray(sub_mask3),
        enc_attn_mask=np.ascontiguousarray(enc_attn_mask),
        enc_conv_mask=np.ascontiguousarray(enc_conv_mask),
        cross_attn_mask=np.ascontiguousarray(cross_attn_mask),
        valid_mel_len=valid_mel,
        valid_enc_len=l3,
        mel_fp32_valid=np.ascontiguousarray(mel_norm[:valid_mel], dtype=np.float32),
    )


def build_decoder_rope_tables(
    max_len: int = MAX_DEC_LEN,
    head_dim: int = 128,
    rope_theta: float = 10000.0,
    dtype=np.float16,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute decoder RoPE cos/sin tables of shape [max_len, 1, 1, head_dim]."""
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    pos = np.arange(max_len, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = np.cos(emb).astype(dtype).reshape(max_len, 1, 1, head_dim)
    sin = np.sin(emb).astype(dtype).reshape(max_len, 1, 1, head_dim)
    return np.ascontiguousarray(cos), np.ascontiguousarray(sin)


def is_cjk_or_kana_char(char: str) -> bool:
    cp = ord(char)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
        or (0x3040 <= cp <= 0x30FF)
        or (0x31F0 <= cp <= 0x31FF)
        or (0xFF66 <= cp <= 0xFF9F)
    )


def is_cjk_or_kana_script(text: str) -> bool:
    letters = [c for c in text if unicodedata.category(c).startswith("L")]
    return 2 * sum(is_cjk_or_kana_char(c) for c in letters) > len(letters)


class CohereTokenizer:
    """Lightweight standalone wrapper around tokenizer.json (+ optional alignment_tokenizer)."""

    def __init__(self, model_dir: str):
        tok_path = os.path.join(model_dir, "tokenizer.json")
        if not os.path.exists(tok_path):
            raise FileNotFoundError(f"Missing tokenizer.json in {model_dir}")
        self.tok = Tokenizer.from_file(tok_path)

        cfg_path = os.path.join(model_dir, "config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.pad_token_id: int = int(cfg.get("pad_token_id", 2))
        self.eos_token_id: int = int(cfg.get("eos_token_id", 3))
        self.bos_token_id: int = int(cfg.get("bos_token_id", 4))
        self.decoder_start_token_id: int = int(cfg.get("decoder_start_token_id", 13764))
        self.word_start_token: str = "▁"

        align_tok_path = os.path.join(model_dir, "alignment_tokenizer", "tokenizer.json")
        self.align_tok: Tokenizer | None = (
            Tokenizer.from_file(align_tok_path) if os.path.exists(align_tok_path) else None
        )
        self.ctc_blank_id: int | None = (
            self.align_tok.token_to_id(self.word_start_token) if self.align_tok is not None else None
        )

    def token_to_id(self, token: str) -> int:
        tid = self.tok.token_to_id(token)
        if tid is None:
            raise ValueError(f"Unknown token: {token!r}")
        return int(tid)

    def build_prompt_ids(
        self,
        language: str | None = None,
        transcript_mode: str = "verbatim",
    ) -> list[int]:
        """Build the exact 6-token decoder prompt matching CohereAsrV2Processor."""
        if transcript_mode not in TRANSCRIPT_MODES:
            raise ValueError(f"Unsupported transcript_mode={transcript_mode!r}; expected one of {TRANSCRIPT_MODES}")
        if language is not None and language not in LANGUAGES:
            raise ValueError(f"Unsupported language={language!r}; expected None or one of {sorted(LANGUAGES)}")
        lang_tag = f"<|{language}|>" if language is not None else "<|unklang|>"
        tokens = [
            "▁",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            f"<|{transcript_mode}|>",
            lang_tag,
        ]
        return [self.token_to_id(t) for t in tokens]

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        ids = [int(x) for x in token_ids]
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens).strip()

    def split_words_for_alignment(self, text: str, language: str | None) -> list[str]:
        no_space = language in NO_SPACE_LANGS or (language is None and is_cjk_or_kana_script(text))
        if no_space:
            enc = self.tok.encode(text, add_special_tokens=False)
            out: list[str] = []
            byte_group: list[int] = []

            def flush_bytes():
                if byte_group:
                    decoded = self.tok.decode(byte_group, skip_special_tokens=False)
                    if decoded:
                        out.extend(list(decoded))
                    byte_group.clear()

            for piece, tid in zip(enc.tokens, enc.ids):
                if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                    byte_group.append(tid)
                else:
                    flush_bytes()
                    s = self.tok.decode([tid], skip_special_tokens=False)
                    if s:
                        out.append(s)
            flush_bytes()
            return out
        splitter = pre_tokenizers.Metaspace(replacement=self.word_start_token, prepend_scheme="never", split=True)
        norm_text = self.tok.normalizer.normalize_str(text) if self.tok.normalizer is not None else text
        pieces = [w for w, _ in splitter.pre_tokenize_str(norm_text)]
        return [p.replace(self.word_start_token, " ").strip() or p for p in pieces]

    def map_to_ctc_labels(self, text: str, language: str | None) -> list[tuple[str, list[int]]]:
        if self.align_tok is None or self.ctc_blank_id is None:
            raise RuntimeError("alignment_tokenizer/tokenizer.json not loaded")
        words = []
        for word in self.split_words_for_alignment(text, language):
            norm = unicodedata.normalize("NFKC", word).casefold()
            ids = self.align_tok.encode(norm, add_special_tokens=False).ids
            labels = [i for i in ids if i != self.ctc_blank_id]
            words.append((word, labels))
        return words


# ---------------------------------------------------------------------------
# Pure-NumPy CTC Viterbi Forced Alignment + 10ms Word Boundary DP Refinement
# ---------------------------------------------------------------------------

def ctc_forced_align_numpy(
    log_probs: np.ndarray,
    targets: list[int],
    blank_id: int,
) -> list[tuple[int, int]]:
    """Exact Viterbi CTC forced alignment in pure NumPy (replaces torchaudio.functional.forced_align).

    Args:
        log_probs: [T, V] float32 log-probabilities.
        targets: list of U target label IDs (none equal to blank_id).
        blank_id: blank token ID.

    Returns:
        List of U (start_frame, end_frame_exclusive) spans for each target token.
    """
    T = log_probs.shape[0]
    U = len(targets)
    if U == 0:
        return []
    S = 2 * U + 1  # [blank, y0, blank, y1, ..., y_{U-1}, blank]
    ext = np.empty(S, dtype=np.int32)
    ext[0::2] = blank_id
    ext[1::2] = np.asarray(targets, dtype=np.int32)

    # Pre-gather emission log-probs for only the S states: [T, S]
    emit = log_probs[:, ext].astype(np.float64)

    neg_inf = -1e30
    dp = np.full(S, neg_inf, dtype=np.float64)
    back = np.zeros((T, S), dtype=np.int32)

    dp[0] = emit[0, 0]
    if S > 1:
        dp[1] = emit[0, 1]

    # Precompute whether skipping s-2 -> s is allowed (for odd s >= 3 when ext[s] != ext[s-2])
    can_skip = np.zeros(S, dtype=bool)
    for s in range(2, S):
        if ext[s] != blank_id and ext[s] != ext[s - 2]:
            can_skip[s] = True

    idx = np.arange(S, dtype=np.int32)
    prev1_idx = np.maximum(idx - 1, 0)
    prev2_idx = np.maximum(idx - 2, 0)

    for t in range(1, T):
        stay = dp
        step1 = np.empty(S, dtype=np.float64)
        step1[0] = neg_inf
        step1[1:] = dp[:-1]

        step2 = np.full(S, neg_inf, dtype=np.float64)
        step2[2:] = np.where(can_skip[2:], dp[:-2], neg_inf)

        # Pick best among (stay, step1, step2)
        best = stay.copy()
        src = idx.copy()

        m1 = step1 > best
        best = np.where(m1, step1, best)
        src = np.where(m1, prev1_idx, src)

        m2 = step2 > best
        best = np.where(m2, step2, best)
        src = np.where(m2, prev2_idx, src)

        dp = best + emit[t]
        back[t] = src

    # Backtrack from best of last two states (final label or final blank)
    cur = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    path = np.empty(T, dtype=np.int32)
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = int(back[t, cur])

    # Extract spans for odd states 2*u + 1
    spans: list[tuple[int, int]] = []
    for u in range(U):
        state = 2 * u + 1
        frames = np.flatnonzero(path == state)
        if frames.size == 0:
            # Should not happen if T >= U + repeats, fallback
            prev_end = spans[-1][1] if spans else 0
            spans.append((prev_end, min(prev_end + 1, T)))
        else:
            spans.append((int(frames[0]), int(frames[-1]) + 1))
    return spans


def place_word_boundaries_dp(
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    anchors: list[tuple[float, float]],
    window: float = 48.0,
    penalty: float = 0.05,
    min_duration: int = 6,
) -> list[tuple[int, int]] | None:
    """Exact port of CohereAsrV2Processor._place_word_boundaries."""
    if not anchors:
        return []
    num_positions = len(start_scores)
    unreachable = -1e18
    previous_start = previous_values = previous_best = previous_best_index = None
    backpointers = []
    for boundary in range(2 * len(anchors)):
        anchor = anchors[boundary // 2][boundary % 2]
        low = int(max(0, math.floor(anchor - window)))
        high = int(min(num_positions - 1, math.ceil(anchor + window)))
        if low > high:
            return None
        positions = np.arange(low, high + 1)
        scores = (start_scores if boundary % 2 == 0 else end_scores)[low : high + 1] - penalty * np.abs(
            positions - anchor
        )
        if previous_values is None:
            values = scores
            backpointers.append(None)
        else:
            gap = min_duration if boundary % 2 == 1 else 0
            latest = np.minimum(positions - gap, previous_start + len(previous_values) - 1) - previous_start
            reachable = latest >= 0
            latest = np.clip(latest, 0, None)
            best = np.where(reachable, previous_best[latest], unreachable)
            values = np.where(best > unreachable / 2, scores + best, unreachable)
            backpointers.append((previous_start, np.where(reachable, previous_best_index[latest], 0)))
        if values.max() < unreachable / 2:
            return None
        previous_start, previous_values = low, values
        previous_best = np.maximum.accumulate(values)
        indices = np.arange(len(values))
        previous_best_index = np.maximum.accumulate(np.where(values >= previous_best, indices, 0))

    position = previous_start + int(np.argmax(previous_values))
    path = [position]
    window_start = previous_start
    for boundary in range(2 * len(anchors) - 1, 0, -1):
        start, index = backpointers[boundary]
        position = start + int(index[position - window_start])
        window_start = start
        path.append(position)
    path.reverse()
    return [(path[2 * word], path[2 * word + 1]) for word in range(len(anchors))]


def _conv1d_numpy(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None, dilation: int = 1, padding: int = 0) -> np.ndarray:
    """Simple exact 1D convolution in NumPy for small boundary head tensors [C_in, T]."""
    c_out, c_in, k = weight.shape
    T = x.shape[1]
    if padding > 0:
        x_pad = np.pad(x, ((0, 0), (padding, padding)), mode="constant")
    else:
        x_pad = x
    if k == 1:
        out = weight[:, :, 0] @ x_pad
    else:
        # Build im2col [c_in * k, T]
        cols = np.empty((c_in * k, T), dtype=np.float32)
        for j in range(k):
            offset = j * dilation
            cols[j * c_in : (j + 1) * c_in, :] = x_pad[:, offset : offset + T]
        w_mat = weight.transpose(0, 2, 1).reshape(c_out, c_in * k)
        out = w_mat @ cols
    if bias is not None:
        out = out + bias[:, None]
    return out


class NativeAlignmentHeadNumPy:
    """CPU FP32 runner for Cohere's native word_timestamp_head (80ms) + word_boundary_head (10ms)."""

    def __init__(self, weights_npz_path: str):
        data = np.load(weights_npz_path)
        self.w = {k: data[k].astype(np.float32) for k in data.files}

    def compute_word_timestamp_logits(self, h_l8: np.ndarray) -> np.ndarray:
        """h_l8: [valid_enc_len, 1280] -> [valid_enc_len, 14965] fp32."""
        w = self.w["ctc_weight"]  # [14965, 1280]
        b = self.w["ctc_bias"]    # [14965]
        return (h_l8.astype(np.float32) @ w.T) + b[None, :]

    def compute_word_boundary_logits(self, h_l24: np.ndarray, mel_valid: np.ndarray) -> np.ndarray:
        """h_l24: [valid_enc_len, 1280], mel_valid: [valid_mel_len, 128] -> [valid_mel_len, 2] fp32."""
        valid_mel_len = mel_valid.shape[0]
        # Projector
        enc_proj = (h_l24.astype(np.float32) @ self.w["proj_enc_w"].T) + self.w["proj_enc_b"][None, :]  # [T_enc, 256]
        sub_emb = self.w["proj_sub_emb"]  # [8, 256]
        expanded = (enc_proj[:, None, :] + sub_emb[None, :, :]).reshape(-1, enc_proj.shape[-1])
        if expanded.shape[0] < valid_mel_len:
            expanded = np.pad(expanded, ((0, valid_mel_len - expanded.shape[0]), (0, 0)))
        expanded = expanded[:valid_mel_len].T  # [256, T_mel]

        mel_proj = _conv1d_numpy(
            mel_valid.astype(np.float32).T,
            self.w["proj_mel_w"],
            self.w["proj_mel_b"],
            dilation=1,
            padding=2,
        )
        x = expanded + mel_proj  # [256, T_mel]

        # 4 dilated blocks with GroupNorm(num_groups=1) over valid frames
        dilations = (1, 2, 4, 8)
        for i, dil in enumerate(dilations):
            res = x
            # GroupNorm(1, 256) over all valid (C, T) elements
            mean = x.mean()
            var = ((x - mean) ** 2).mean()
            xn = (x - mean) / np.sqrt(var + 1e-5)
            xn = xn * self.w[f"blk{i}_gn_w"][:, None] + self.w[f"blk{i}_gn_b"][:, None]
            h = _conv1d_numpy(xn, self.w[f"blk{i}_conv_w"], self.w[f"blk{i}_conv_b"], dilation=dil, padding=dil * 2)
            # SiLU
            h = h / (1.0 + np.exp(-np.clip(h, -40.0, 40.0)))
            h = _conv1d_numpy(h, self.w[f"blk{i}_pw_w"], self.w[f"blk{i}_pw_b"], dilation=1, padding=0)
            x = res + h

        logits = _conv1d_numpy(x, self.w["cls_w"], self.w["cls_b"], dilation=1, padding=0)  # [2, T_mel]
        return logits.T  # [T_mel, 2]

    def align_chunk(
        self,
        text: str,
        language: str | None,
        tokenizer: CohereTokenizer,
        h_l8: np.ndarray,
        valid_mel_len: int,
        h_l24: np.ndarray | None = None,
        mel_valid: np.ndarray | None = None,
        use_boundary_head: bool = True,
        time_offset: float = 0.0,
    ) -> list[dict]:
        """Return list of {'text': str, 'start': float, 'end': float} for one chunk."""
        if not text.strip():
            return []
        words = tokenizer.map_to_ctc_labels(text, language)
        labels = [lab for _, wl in words for lab in wl]
        if not labels:
            return []
        repeats = sum(a == b for a, b in zip(labels, labels[1:]))
        num_frames = h_l8.shape[0]
        split = next((p for p in (1, 2) if num_frames * p >= len(labels) + repeats), None)
        if split is None:
            return []

        ctc_logits = self.compute_word_timestamp_logits(h_l8)  # [T_enc, V]
        # log_softmax
        m = ctc_logits.max(axis=-1, keepdims=True)
        log_probs = ctc_logits - m - np.log(np.exp(ctc_logits - m).sum(axis=-1, keepdims=True))
        if split > 1:
            log_probs = np.repeat(log_probs, split, axis=0)

        spans = ctc_forced_align_numpy(log_probs, labels, tokenizer.ctc_blank_id)
        step = SUBSAMPLING_FACTOR // split
        label_spans = iter([(s * step, e * step) for s, e in spans])

        no_space = language in NO_SPACE_LANGS or (
            language is None and is_cjk_or_kana_script(text)
        )
        opening_punct = set("「『（《【〈(“‘\"'([{")

        # Losslessly attach punctuation-only tokens (wl == []) to neighboring timed words
        word_spans: list[list] = []  # [[text, start_frame, end_frame], ...]
        pending_prefix = ""
        for word, wl in words:
            ws = [next(label_spans) for _ in wl]
            if ws:
                tok_text = pending_prefix + word
                pending_prefix = ""
                if not no_space and word_spans and not tok_text.startswith(" "):
                    tok_text = " " + tok_text
                word_spans.append([tok_text, ws[0][0], ws[-1][1]])
            else:
                if not word:
                    continue
                if word_spans and word[0] not in opening_punct:
                    word_spans[-1][0] += word
                else:
                    pending_prefix += word
        if pending_prefix:
            if word_spans:
                word_spans[-1][0] += pending_prefix
            else:
                word_spans.append([pending_prefix, 0, valid_mel_len])

        hop_dur = HOP_LENGTH / SAMPLE_RATE  # 0.01s
        if use_boundary_head and h_l24 is not None and mel_valid is not None:
            b_logits = self.compute_word_boundary_logits(h_l24, mel_valid)  # [T_mel, 2]
            # log_sigmoid(x) = -log(1 + exp(-x)) = -softplus(-x)
            neg = -b_logits.astype(np.float64)
            log_sig = -np.where(neg > 20.0, neg, np.log1p(np.exp(np.clip(neg, -60.0, 20.0))))
            log_sig = np.concatenate([log_sig, log_sig[-1:]], axis=0)
            placed = place_word_boundaries_dp(
                log_sig[:, 0],
                log_sig[:, 1],
                [(float(s), float(e)) for _, s, e in word_spans],
            )
            if placed is not None:
                return [
                    {
                        "text": w,
                        "start": round(time_offset + s * hop_dur, 2),
                        "end": round(time_offset + e * hop_dur, 2),
                    }
                    for (w, _, _), (s, e) in zip(word_spans, placed)
                ]

        return [
            {
                "text": w,
                "start": round(time_offset + s * hop_dur, 2),
                "end": round(time_offset + min(e, valid_mel_len) * hop_dur, 2),
            }
            for w, s, e in word_spans
        ]
