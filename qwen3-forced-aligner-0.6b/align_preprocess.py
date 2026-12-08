"""Pure NumPy/SciPy preprocessing & postprocessing for Qwen3-ForcedAligner-0.6B.

Zero PyTorch dependency — runs identically on x86_64 host and Ascend 310B1 board.
Matches official qwen_asr (WhisperFeatureExtractor + Qwen3ForceAlignProcessor).
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Whisper-compatible 128-bin log-mel spectrogram (Slaney mel scale)
# ---------------------------------------------------------------------------

def _hertz_to_mel_slaney(freq: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    mels = 3.0 * freq / 200.0
    if isinstance(freq, np.ndarray):
        log_region = freq >= min_log_hertz
        mels = np.where(log_region, min_log_mel + np.log(np.maximum(freq, min_log_hertz) / min_log_hertz) * logstep, mels)
    elif freq >= min_log_hertz:
        mels = min_log_mel + math.log(freq / min_log_hertz) * logstep
    return mels


def _mel_to_hertz_slaney(mels: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freq = 200.0 * mels / 3.0
    log_region = mels >= min_log_mel
    return np.where(log_region, min_log_hertz * np.exp(logstep * (mels - min_log_mel)), freq)


def build_whisper_mel_filters(
    sr: int = 16000,
    n_fft: int = 400,
    n_mels: int = 128,
) -> np.ndarray:
    """Exact match to transformers.audio_utils.mel_filter_bank (slaney norm & scale).

    Returns shape (n_fft // 2 + 1, n_mels) float32.
    """
    num_frequency_bins = 1 + n_fft // 2
    fft_freqs = np.linspace(0.0, sr / 2.0, num_frequency_bins, dtype=np.float64)

    mel_min = float(_hertz_to_mel_slaney(np.array(0.0)))
    mel_max = float(_hertz_to_mel_slaney(np.array(sr / 2.0)))
    mel_freqs = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    filter_freqs = _mel_to_hertz_slaney(mel_freqs)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))

    # Slaney area normalization
    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    fb *= np.expand_dims(enorm, 0)
    return fb.astype(np.float32)


_MEL_FILTERS_CACHE: Optional[np.ndarray] = None


def extract_whisper_mel(
    audio: np.ndarray,
    sr: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 128,
) -> np.ndarray:
    """Extract log-mel spectrogram matching HF WhisperFeatureExtractor(padding=True, truncation=False).

    Args:
        audio: 1D float32 mono waveform at 16 kHz in [-1, 1].

    Returns:
        mel: float32 array of shape (128, T), where T = len(audio) // hop_length.
    """
    global _MEL_FILTERS_CACHE
    if _MEL_FILTERS_CACHE is None:
        _MEL_FILTERS_CACHE = build_whisper_mel_filters(sr=sr, n_fft=n_fft, n_mels=n_mels)

    wav = np.asarray(audio, dtype=np.float32)
    if wav.ndim != 1:
        wav = wav.reshape(-1)
    if wav.size == 0:
        return np.zeros((n_mels, 0), dtype=np.float32)

    # Reflect-pad by n_fft // 2 on both sides (matches torch.stft center=True, pad_mode='reflect')
    pad = n_fft // 2
    if wav.size <= pad:
        wav_padded = np.pad(wav, (pad, pad), mode="constant")
    else:
        wav_padded = np.pad(wav, (pad, pad), mode="reflect")

    # Periodic Hann window matching torch.hann_window(n_fft)
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)).astype(np.float32)

    # Frame & rfft -> drop last frame (stft[..., :-1]) matching WhisperFeatureExtractor
    num_frames = 1 + (wav_padded.size - n_fft) // hop_length
    strides = (wav_padded.strides[0] * hop_length, wav_padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(wav_padded, shape=(num_frames, n_fft), strides=strides)
    # Drop final frame to match torch.stft(...)[..., :-1]
    frames = frames[:-1]
    spec = np.fft.rfft(frames * window[None, :], n=n_fft, axis=-1)
    magnitudes = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)  # (T, 201)

    mel_spec = _MEL_FILTERS_CACHE.T @ magnitudes.T  # (128, T)
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.astype(np.float32)


def get_feat_extract_output_lengths(input_len: int) -> int:
    """Exact match to Qwen3ASRProcessor._get_feat_extract_output_lengths."""
    leave = input_len % 100
    feat = (leave - 1) // 2 + 1
    out = ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (input_len // 100) * 13
    return int(out)


def split_mel_into_8s_windows(
    mel: np.ndarray,
    mask_value: float = -10000.0,
) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    """Split (128, T) mel spectrogram into fixed 8-second windows for audio_encoder_8s.om.

    Each window returns:
        mel_chunks: float32 (8, 1, 128, 100)
        attn_mask:  float32 (1, 1, 104, 104)  (0.0 for valid keys, mask_value for padded keys)
        valid_tokens: int in [1, 104] (number of valid output audio tokens to slice)
    """
    assert mel.ndim == 2 and mel.shape[0] == 128
    T = mel.shape[1]
    windows: List[Tuple[np.ndarray, np.ndarray, int]] = []
    pos = 0
    while pos < T:
        win_mel = mel[:, pos : min(pos + 800, T)]
        win_len = win_mel.shape[1]
        valid_tokens = get_feat_extract_output_lengths(win_len)

        mel_chunks = np.zeros((8, 1, 128, 100), dtype=np.float32)
        c_pos = 0
        chunk_idx = 0
        while c_pos < win_len:
            seg = win_mel[:, c_pos : min(c_pos + 100, win_len)]
            mel_chunks[chunk_idx, 0, :, : seg.shape[1]] = seg
            c_pos += 100
            chunk_idx += 1

        attn_mask = np.full((1, 1, 104, 104), mask_value, dtype=np.float32)
        attn_mask[:, :, :valid_tokens, :valid_tokens] = 0.0
        # Keep diagonal of padded rows 0 so softmax never sees all -inf
        for k in range(valid_tokens, 104):
            attn_mask[0, 0, k, k] = 0.0

        windows.append((mel_chunks, attn_mask, valid_tokens))
        pos += 800

    return windows


# ---------------------------------------------------------------------------
# 2. Text tokenization & timestamp slot construction (ZH / JA / EN / mixed)
# ---------------------------------------------------------------------------

def is_kept_char(ch: str) -> bool:
    if ch == "'":
        return True
    cat = unicodedata.category(ch)
    return cat.startswith("L") or cat.startswith("N")


def clean_token(token: str) -> str:
    return "".join(ch for ch in token if is_kept_char(ch))


def is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
    )


def _char_script_ja(ch: str) -> str:
    code = ord(ch)
    if is_cjk_char(ch):
        return "kanji"
    if 0x3040 <= code <= 0x309F:
        return "hiragana"
    if 0x30A0 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF or code == 0x30FC:
        return "katakana"
    if ch.isascii() and (ch.isalnum() or ch == "'"):
        return "latin"
    return "other"


def tokenize_japanese_fallback(text: str) -> List[str]:
    """Lightweight pure-Python Japanese unit splitter when nagisa/fugashi is unavailable.

    Splits on punctuation/spaces and script transitions (kanji / katakana / hiragana / latin),
    splitting long hiragana runs into ~2-char chunks if very long. Qwen3-ForcedAligner supports
    arbitrary word/morpheme/char alignment units.
    """
    tokens: List[str] = []
    buf: List[str] = []
    cur_script: Optional[str] = None

    def flush():
        nonlocal buf, cur_script
        if buf:
            tok = clean_token("".join(buf))
            if tok:
                tokens.append(tok)
            buf = []
        cur_script = None

    for ch in text:
        if not is_kept_char(ch):
            flush()
            continue
        sc = _char_script_ja(ch)
        if sc == "kanji":
            # Each kanji or kanji run: keep consecutive kanji together up to 2 chars or split?
            # Keeping kanji runs together matches common Japanese words (e.g. 学校, 東京)
            if cur_script != "kanji":
                flush()
            buf.append(ch)
            cur_script = "kanji"
        elif sc in ("katakana", "latin"):
            if cur_script != sc:
                flush()
            buf.append(ch)
            cur_script = sc
        elif sc == "hiragana":
            # Okurigana or particles: split transition from non-hiragana
            if cur_script != "hiragana":
                flush()
            buf.append(ch)
            cur_script = "hiragana"
        else:
            flush()
            buf.append(ch)
            flush()

    flush()
    return tokens


_JA_TOKENIZER = None


def tokenize_japanese(text: str) -> List[str]:
    """Use nagisa if installed (exact official behavior), else janome (pure Python), else fallback."""
    global _JA_TOKENIZER
    if _JA_TOKENIZER is None:
        try:
            import nagisa  # type: ignore
            _JA_TOKENIZER = ("nagisa", nagisa)
        except Exception:
            try:
                from janome.tokenizer import Tokenizer as JanomeTokenizer  # type: ignore
                _JA_TOKENIZER = ("janome", JanomeTokenizer(wakati=True))
            except Exception:
                _JA_TOKENIZER = ("fallback", None)

    kind, mod = _JA_TOKENIZER
    if kind == "nagisa":
        words = mod.tagging(text).words
        return [c for w in words if (c := clean_token(w))]
    if kind == "janome":
        words = list(mod.tokenize(text))
        return [c for w in words if (c := clean_token(w))]
    return tokenize_japanese_fallback(text)


def tokenize_with_punctuation(text: str, language: str = "japanese") -> Tuple[List[str], List[str]]:
    """Tokenize text for forced alignment while preserving original punctuation/whitespace.

    Returns:
        align_words: cleaned words fed to Qwen3-ForcedAligner (no punctuation)
        surface_words: same length as align_words, with original punctuation & spacing
                       re-attached so downstream subtitle segmentation (whisper-subtitle)
                       keeps sentence boundaries intact.
    """
    align_words = tokenize_for_alignment(text, language=language)
    if not align_words:
        return [], []

    # Greedily match each cleaned word back into the original text in order,
    # attaching any interstitial punctuation/spaces to the preceding word (or first word if leading).
    surface_words: List[str] = []
    pos = 0
    n = len(text)
    leading = ""

    for idx, w in enumerate(align_words):
        # Find where the characters of w appear sequentially in text[pos:]
        start_match = None
        cur = pos
        for ch in w:
            found = text.find(ch, cur)
            if found == -1:
                break
            if start_match is None:
                start_match = found
            cur = found + 1

        if start_match is None:
            # Fallback if character wasn't found verbatim
            surface_words.append(w)
            continue

        gap = text[pos:start_match]
        matched = text[start_match:cur]
        pos = cur

        if idx == 0:
            leading = gap
            surface_words.append(leading + matched)
        else:
            # Attach punctuation belonging to previous word onto previous surface word,
            # and spaces/opening quotes onto the current word.
            m = re.match(r"^([。、，．.!?,;:！？…」』）\)\]\"]+)(.*)$", gap, flags=re.DOTALL)
            if m:
                surface_words[-1] += m.group(1)
                surface_words.append(m.group(2) + matched)
            else:
                surface_words.append(gap + matched)

    # Attach any trailing punctuation after the last word
    if pos < n and surface_words:
        surface_words[-1] += text[pos:]

    return align_words, surface_words


def split_segment_with_chinese(seg: str) -> List[str]:
    tokens: List[str] = []
    buf: List[str] = []
    for ch in seg:
        if is_cjk_char(ch):
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


def tokenize_space_lang(text: str) -> List[str]:
    tokens: List[str] = []
    for seg in text.split():
        cleaned = clean_token(seg)
        if cleaned:
            tokens.extend(split_segment_with_chinese(cleaned))
    return tokens


def tokenize_for_alignment(text: str, language: str = "japanese") -> List[str]:
    lang = language.lower()
    if lang in ("ja", "japanese"):
        return tokenize_japanese(text)
    return tokenize_space_lang(text)


# ---------------------------------------------------------------------------
# 3. Official LIS monotonicity repair & timestamp decoding
# ---------------------------------------------------------------------------

def fix_timestamp(data: Sequence[int]) -> List[int]:
    """Exact port of Qwen3ForceAlignProcessor.fix_timestamp."""
    arr = [int(x) for x in data]
    n = len(arr)
    if n == 0:
        return []

    dp = [1] * n
    parent = [-1] * n
    for i in range(1, n):
        for j in range(i):
            if arr[j] <= arr[i] and dp[j] + 1 > dp[i]:
                dp[i] = dp[j] + 1
                parent[i] = j

    max_length = max(dp)
    max_idx = dp.index(max_length)
    lis_indices: List[int] = []
    idx = max_idx
    while idx != -1:
        lis_indices.append(idx)
        idx = parent[idx]
    lis_indices.reverse()

    is_normal = [False] * n
    for idx in lis_indices:
        is_normal[idx] = True

    result = list(arr)
    i = 0
    while i < n:
        if not is_normal[i]:
            j = i
            while j < n and not is_normal[j]:
                j += 1
            anomaly_count = j - i
            left_val = None
            for k in range(i - 1, -1, -1):
                if is_normal[k]:
                    left_val = result[k]
                    break
            right_val = None
            for k in range(j, n):
                if is_normal[k]:
                    right_val = result[k]
                    break

            if anomaly_count <= 2:
                for k in range(i, j):
                    if left_val is None:
                        result[k] = right_val
                    elif right_val is None:
                        result[k] = left_val
                    else:
                        result[k] = left_val if (k - (i - 1)) <= (j - k) else right_val
            else:
                if left_val is not None and right_val is not None:
                    step = (right_val - left_val) / (anomaly_count + 1)
                    for k in range(i, j):
                        result[k] = left_val + step * (k - i + 1)
                elif left_val is not None:
                    for k in range(i, j):
                        result[k] = left_val
                elif right_val is not None:
                    for k in range(i, j):
                        result[k] = right_val
            i = j
        else:
            i += 1

    return [int(res) for res in result]


@dataclass(frozen=True)
class AlignedWord:
    text: str
    start: float
    end: float


def decode_timestamps(
    word_list: Sequence[str],
    timestamp_class_ids: Sequence[int],
    segment_time_ms: float = 80.0,
    time_offset: float = 0.0,
) -> List[AlignedWord]:
    """Convert raw predicted class IDs (2 per word) to monotonic AlignedWord list."""
    assert len(timestamp_class_ids) == len(word_list) * 2, (
        f"Expected {len(word_list) * 2} timestamp predictions, got {len(timestamp_class_ids)}"
    )
    ts_ms = [int(round(int(c) * segment_time_ms)) for c in timestamp_class_ids]
    fixed = fix_timestamp(ts_ms)
    out: List[AlignedWord] = []
    for i, w in enumerate(word_list):
        s = round(fixed[i * 2] / 1000.0 + time_offset, 3)
        e = round(fixed[i * 2 + 1] / 1000.0 + time_offset, 3)
        out.append(AlignedWord(text=w, start=s, end=e))
    return out


# ---------------------------------------------------------------------------
# 4. Lightweight BPE tokenizer wrapper (no transformers required on board)
# ---------------------------------------------------------------------------

class AlignerTokenizer:
    """Fast tokenizers-based wrapper for Qwen3-ForcedAligner-0.6B."""

    AUDIO_START_ID = 151669
    AUDIO_END_ID = 151670
    AUDIO_PAD_ID = 151676
    TIMESTAMP_ID = 151705

    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.timestamp_token_id = int(cfg.get("timestamp_token_id", self.TIMESTAMP_ID))
        self.timestamp_segment_time = float(cfg.get("timestamp_segment_time", 80))
        tcfg = cfg.get("thinker_config", {})
        self.audio_start_id = int(tcfg.get("audio_start_token_id", self.AUDIO_START_ID))
        self.audio_end_id = int(tcfg.get("audio_end_token_id", self.AUDIO_END_ID))
        self.audio_pad_id = int(tcfg.get("audio_token_id", self.AUDIO_PAD_ID))

        # Prefer fast HF tokenizer.json if present, else construct ByteLevel BPE from vocab.json + merges.txt
        tok_json = model_dir / "tokenizer.json"
        if tok_json.exists():
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_file(str(tok_json))
            self._mode = "tokenizers"
        else:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
            self._mode = "transformers"

    def encode_plain(self, text: str) -> List[int]:
        if self._mode == "tokenizers":
            return self._tok.encode(text, add_special_tokens=False).ids
        return self._tok.encode(text, add_special_tokens=False)

    def build_input_ids(
        self,
        word_list: Sequence[str],
        num_audio_tokens: int,
    ) -> Tuple[np.ndarray, List[int]]:
        """Build 1D int64 input_ids and list of indices where timestamp slots appear.

        Exact match to:
          <|audio_start|> + <|audio_pad|>*N + <|audio_end|> + w0 <ts><ts> w1 <ts><ts> ...
        """
        ids: List[int] = [self.audio_start_id]
        ids.extend([self.audio_pad_id] * num_audio_tokens)
        ids.append(self.audio_end_id)

        ts_positions: List[int] = []
        for w in word_list:
            w_ids = self.encode_plain(w)
            ids.extend(w_ids)
            ts_positions.append(len(ids))
            ids.append(self.timestamp_token_id)
            ts_positions.append(len(ids))
            ids.append(self.timestamp_token_id)

        return np.array(ids, dtype=np.int64), ts_positions


# ---------------------------------------------------------------------------
# 5. Long-audio segment packing & SRT utilities
# ---------------------------------------------------------------------------

@dataclass
class AlignmentWindow:
    start_s: float
    end_s: float
    align_words: List[str]
    surface_words: List[str]


def _estimate_words_tokens(tokenizer: AlignerTokenizer, words: Sequence[str]) -> int:
    total = 0
    for w in words:
        total += len(tokenizer.encode_plain(w)) + 2
    return total


def pack_segments_for_alignment(
    segments: Sequence[Dict],
    tokenizer: AlignerTokenizer,
    audio_duration: float,
    language: str = "japanese",
    max_seq_len: int = 1024,
    max_window_sec: float = 35.0,
    max_gap_sec: float = 4.0,
    pad_sec: float = 0.35,
) -> List[AlignmentWindow]:
    """Greedily pack consecutive ASR segments into static-budget alignment windows.

    Each returned window is guaranteed to fit within `max_seq_len` (audio + text + ts slots).
    Long silence gaps (> max_gap_sec) start a fresh window to save audio tokens.
    """
    # Prepare per-segment tokenized items
    prepared: List[Tuple[float, float, List[str], List[str], int]] = []
    for seg in segments:
        s = max(0.0, float(seg["start"]))
        e = min(audio_duration, float(seg["end"]))
        if e <= s:
            e = min(audio_duration, s + 0.5)
        txt = str(seg.get("text", "")).strip()
        if not txt:
            continue
        aw, sw = tokenize_with_punctuation(txt, language=language)
        if not aw:
            continue
        t_cost = _estimate_words_tokens(tokenizer, aw)
        prepared.append((s, e, aw, sw, t_cost))

    if not prepared:
        return []

    def _window_total_tokens(s: float, e: float, text_toks: int) -> int:
        s_pad = max(0.0, s - pad_sec)
        e_pad = min(audio_duration, e + pad_sec)
        mel_frames = max(1, int(math.ceil((e_pad - s_pad) * 100.0)) + 2)
        return 2 + get_feat_extract_output_lengths(mel_frames) + text_toks

    def _split_oversized(s: float, e: float, aw: List[str], sw: List[str]) -> List[AlignmentWindow]:
        # Split into K proportional sub-windows until each fits max_seq_len and max_window_sec
        n_words = len(aw)
        k = 2
        while True:
            dur = (e - s) / k
            chunk_w = max(1, math.ceil(n_words / k))
            ok = dur <= max_window_sec
            if ok:
                for i in range(0, n_words, chunk_w):
                    sub_aw = aw[i : i + chunk_w]
                    tc = _estimate_words_tokens(tokenizer, sub_aw)
                    if _window_total_tokens(0.0, dur, tc) > max_seq_len - 8:
                        ok = False
                        break
            if ok or k >= n_words:
                break
            k += 1

        out: List[AlignmentWindow] = []
        chunk_w = max(1, math.ceil(n_words / k))
        for idx, i in enumerate(range(0, n_words, chunk_w)):
            sub_aw = aw[i : i + chunk_w]
            sub_sw = sw[i : i + chunk_w]
            frac0 = i / n_words
            frac1 = min(1.0, (i + len(sub_aw)) / n_words)
            ws = max(0.0, s + (e - s) * frac0 - pad_sec)
            we = min(audio_duration, s + (e - s) * frac1 + pad_sec)
            out.append(AlignmentWindow(ws, we, sub_aw, sub_sw))
        return out

    windows: List[AlignmentWindow] = []
    cur_s, cur_e, cur_aw, cur_sw, cur_tc = prepared[0]

    def flush_cur():
        nonlocal cur_s, cur_e, cur_aw, cur_sw, cur_tc
        if not cur_aw:
            return
        if (cur_e - cur_s) > max_window_sec or _window_total_tokens(cur_s, cur_e, cur_tc) > max_seq_len - 8:
            windows.extend(_split_oversized(cur_s, cur_e, cur_aw, cur_sw))
        else:
            ws = max(0.0, cur_s - pad_sec)
            we = min(audio_duration, cur_e + pad_sec)
            windows.append(AlignmentWindow(ws, we, list(cur_aw), list(cur_sw)))

    for s, e, aw, sw, tc in prepared[1:]:
        gap = s - cur_e
        new_e = max(cur_e, e)
        new_tc = cur_tc + tc
        fits = (
            gap <= max_gap_sec
            and (new_e - cur_s) <= max_window_sec
            and _window_total_tokens(cur_s, new_e, new_tc) <= max_seq_len - 8
        )
        if fits:
            cur_e = new_e
            cur_aw = cur_aw + aw
            cur_sw = cur_sw + sw
            cur_tc = new_tc
        else:
            flush_cur()
            cur_s, cur_e, cur_aw, cur_sw, cur_tc = s, e, aw, sw, tc

    flush_cur()
    return windows


def _parse_srt_time(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])


def parse_srt(path: str | Path) -> List[Dict]:
    """Parse an SRT file into [{start, end, text}, ...]."""
    raw = Path(path).read_text(encoding="utf-8").strip()
    if not raw:
        return []
    out: List[Dict] = []
    for block in re.split(r"\r?\n\r?\n+", raw):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 3:
            continue
        if "-->" not in lines[1]:
            continue
        t0, t1 = lines[1].split("-->", 1)
        out.append({
            "start": _parse_srt_time(t0),
            "end": _parse_srt_time(t1),
            "text": " ".join(lines[2:]),
        })
    return out
