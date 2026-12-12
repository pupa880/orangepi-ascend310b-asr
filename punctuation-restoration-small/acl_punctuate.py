"""Horizon-Labs/punctuation-restoration-small inference runner for Ascend 310B1 (pyacl) and ONNX Runtime.

Key 310B1 design features:
  - 22-layer ModernBERT-small (42M backbone, static seq_len=512) compiled with ScaledLayerNorm
    for FP16 numerical safety (eliminating overflow from 2200-3031 residual peaks in layers 11..21).
  - Pre-LayerNormed 256k token embedding table stored as mmap'd FP16 numpy on CPU (~187.5 MB),
    keeping NPU footprint minimal (~85 MB weights) with < 400 KB H2D/D2H per 512-token window.
  - Zero PyTorch / transformers dependency on board (pure numpy + tokenizers + pyacl/onnxruntime).
  - Supports both plain-text punctuation restoration (matching upstream punctuate.py) and
    timestamp-preserving word-list punctuation for ASR subtitle pipelines.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Any

import numpy as np
from tokenizers import Tokenizer

# Script-specific punctuation mapping matching upstream Horizon-Labs/punctuation-restoration-small punctuate.py
FULLWIDTH = {".": "。", ",": "，", "?": "？", ":": "：", "-": "——"}
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
SCRIPT_MARKS = [
    (re.compile(r"[\u0900-\u09ff]"), {".": "।"}),
    (re.compile(r"[\u0600-\u06ff\u0750-\u077f]"), {",": "،", "?": "؟"}),
    (re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]"), {"?": ";"}),
    (re.compile(r"[\u1200-\u137f]"), {".": "።", ",": "፣"}),
]
MARKS_RE = re.compile(r"[.,;:!?。，、；：！？؟،¿¡…।॥۔።፣፧]")
SPLIT_PUNCT_SET = set(".,!?;，。！？；、")


def mark_for(lab: str, prev_char: str) -> str:
    if CJK_RE.match(prev_char):
        return FULLWIDTH[lab]
    for rx, mapping in SCRIPT_MARKS:
        if rx.match(prev_char):
            return mapping.get(lab, " -" if lab == "-" else lab)
    return " -" if lab == "-" else lab


def strip_marks(text: str) -> str:
    """Remove punctuation marks except ., : surrounded by digits (e.g. 3.14, 1,000, 10:30)."""
    return MARKS_RE.sub(
        lambda m: m.group()
        if (
            m.group() in ".,:"
            and 0 < m.start() < len(text) - 1
            and text[m.start() - 1].isdigit()
            and text[m.start() + 1].isdigit()
        )
        else "",
        text,
    )


def _check_ret(ret: int, msg: str) -> None:
    if ret != 0:
        raise RuntimeError(f"ACL error {ret} in {msg}")


def _load_runtime_config(model_home: str) -> dict[str, Any]:
    path = os.path.join(model_home, "runtime_config.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {
        "model_id": "Horizon-Labs/punctuation-restoration-small",
        "seq_len": 512,
        "chunk_tokens": 400,
        "overlap_tokens": 50,
        "hidden_size": 384,
        "num_labels": 6,
        "cls_token_id": 2,
        "sep_token_id": 1,
        "pad_token_id": 0,
        "id2label": {"0": "0", "1": ".", "2": ",", "3": "?", "4": "-", "5": ":"},
        "mask_neg_inf": -10000.0,
    }


# ---------------------------------------------------------------------------
# Pure pyacl backend (Ascend 310B1)
# ---------------------------------------------------------------------------

class _AclBackend:
    """Manages ACL context, single static .om model, and preallocated device IO buffers."""

    ACL_MEMCPY_H2D = 1
    ACL_MEMCPY_D2H = 2

    def __init__(self, om_path: str, seq_len: int, num_labels: int, device_id: int = 0, acl_module=None):
        if acl_module is None:
            import acl as acl_module
        self.acl = acl_module
        self.device_id = device_id
        self.om_path = om_path
        self._closed = False
        self._owned_ptrs: list[int] = []
        self._data_bufs: list[Any] = []
        self._in_ds = None
        self._out_ds = None
        self.desc = None
        self.model_id = None
        self.weight_ptr = 0
        self.work_ptr = 0
        self.context = None

        if not os.path.exists(om_path):
            raise FileNotFoundError(f"Missing compiled OM model: {om_path}")

        ret = self.acl.init()
        if ret not in (0, 100002):
            _check_ret(ret, "acl.init")
        self._did_init = ret == 0
        _check_ret(self.acl.rt.set_device(device_id), f"set_device({device_id})")
        self.context, ret = self.acl.rt.create_context(device_id)
        _check_ret(ret, "create_context")

        work_size, weight_size, ret = self.acl.mdl.query_size(om_path)
        _check_ret(ret, f"query_size({om_path})")
        self.work_size = int(work_size)
        self.weight_size = int(weight_size)
        self.work_ptr = self._malloc(self.work_size, "workspace")
        self.weight_ptr = self._malloc(self.weight_size, "weights")

        self.model_id, ret = self.acl.mdl.load_from_file_with_mem(
            om_path, self.work_ptr, self.work_size, self.weight_ptr, self.weight_size
        )
        _check_ret(ret, f"load_from_file_with_mem({om_path})")

        self.desc = self.acl.mdl.create_desc()
        _check_ret(self.acl.mdl.get_desc(self.desc, self.model_id), "get_desc")
        n_in = self.acl.mdl.get_num_inputs(self.desc)
        n_out = self.acl.mdl.get_num_outputs(self.desc)
        assert n_in == 2, f"Expected 2 inputs (inputs_embeds, attn_mask), got {n_in}"
        assert n_out == 1, f"Expected 1 output (logits), got {n_out}"

        self.in_sizes = [int(self.acl.mdl.get_input_size_by_index(self.desc, i)) for i in range(n_in)]
        self.out_sizes = [int(self.acl.mdl.get_output_size_by_index(self.desc, i)) for i in range(n_out)]

        # Detect input/output dtype from ACL descriptor (0=FP32, 1=FP16)
        in_dt_code = 1
        out_dt_code = 0
        if hasattr(self.acl.mdl, "get_input_data_type"):
            in_dt_code = int(self.acl.mdl.get_input_data_type(self.desc, 0))
        if hasattr(self.acl.mdl, "get_output_data_type"):
            out_dt_code = int(self.acl.mdl.get_output_data_type(self.desc, 0))
        self.in_dtype = np.float32 if in_dt_code == 0 else np.float16
        self.out_dtype = np.float32 if out_dt_code == 0 else np.float16

        self.buf_embeds = self._malloc(self.in_sizes[0], "inputs_embeds")
        self.buf_mask = self._malloc(self.in_sizes[1], "attn_mask")
        self.buf_logits = self._malloc(self.out_sizes[0], "logits")

        self._in_ds = self.acl.mdl.create_dataset()
        for ptr, sz in zip((self.buf_embeds, self.buf_mask), self.in_sizes):
            db = self.acl.create_data_buffer(ptr, sz)
            _, ret = self.acl.mdl.add_dataset_buffer(self._in_ds, db)
            _check_ret(ret, "add_dataset_buffer(in)")
            self._data_bufs.append(db)

        self._out_ds = self.acl.mdl.create_dataset()
        db = self.acl.create_data_buffer(self.buf_logits, self.out_sizes[0])
        _, ret = self.acl.mdl.add_dataset_buffer(self._out_ds, db)
        _check_ret(ret, "add_dataset_buffer(out)")
        self._data_bufs.append(db)

        self._host_logits = np.empty((1, seq_len, num_labels), dtype=self.out_dtype)
        self.memory_stats = {
            "weights_mb": round(self.weight_size / 1048576.0, 2),
            "workspace_mb": round(self.work_size / 1048576.0, 2),
            "total_npu_mb": round((self.weight_size + self.work_size) / 1048576.0, 2),
        }

    def _malloc(self, size: int, name: str) -> int:
        ptr, ret = self.acl.rt.malloc(size, 0)
        _check_ret(ret, f"malloc({name}, {size})")
        self._owned_ptrs.append(ptr)
        return ptr

    def _h2d(self, dst_ptr: int, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr)
        ret = self.acl.rt.memcpy(dst_ptr, arr.nbytes, arr.ctypes.data, arr.nbytes, self.ACL_MEMCPY_H2D)
        _check_ret(ret, "memcpy H2D")

    def _d2h(self, dst_arr: np.ndarray, src_ptr: int) -> None:
        ret = self.acl.rt.memcpy(dst_arr.ctypes.data, dst_arr.nbytes, src_ptr, dst_arr.nbytes, self.ACL_MEMCPY_D2H)
        _check_ret(ret, "memcpy D2H")

    def run(self, inputs_embeds: np.ndarray, attn_mask: np.ndarray) -> np.ndarray:
        self._h2d(self.buf_embeds, inputs_embeds.astype(self.in_dtype, copy=False))
        self._h2d(self.buf_mask, attn_mask.astype(self.in_dtype, copy=False))
        ret = self.acl.mdl.execute(self.model_id, self._in_ds, self._out_ds)
        _check_ret(ret, "execute(punc)")
        self._d2h(self._host_logits, self.buf_logits)
        return self._host_logits[0].astype(np.float32, copy=True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.model_id is not None:
                self.acl.mdl.unload(self.model_id)
                self.model_id = None
        finally:
            if self._in_ds is not None:
                self.acl.mdl.destroy_dataset(self._in_ds)
                self._in_ds = None
            if self._out_ds is not None:
                self.acl.mdl.destroy_dataset(self._out_ds)
                self._out_ds = None
            for db in self._data_bufs:
                self.acl.destroy_data_buffer(db)
            self._data_bufs.clear()
            if self.desc is not None:
                self.acl.mdl.destroy_desc(self.desc)
                self.desc = None
            for ptr in reversed(self._owned_ptrs):
                self.acl.rt.free(ptr)
            self._owned_ptrs.clear()
            if self.context is not None:
                self.acl.rt.destroy_context(self.context)
                self.context = None
            self.acl.rt.reset_device(self.device_id)
            if self._did_init:
                self.acl.finalize()


# ---------------------------------------------------------------------------
# Local ONNX Runtime backend (CPU verification)
# ---------------------------------------------------------------------------

class _OnnxBackend:
    """Runs the exact same static ONNX graph on CPU via onnxruntime."""

    def __init__(self, onnx_path: str, num_threads: int = 4):
        import onnxruntime as ort

        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"Missing ONNX model: {onnx_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_dtype = np.float32
        self.memory_stats = {"backend": "onnxruntime-cpu"}

    def run(self, inputs_embeds: np.ndarray, attn_mask: np.ndarray) -> np.ndarray:
        (logits,) = self.session.run(
            None,
            {
                "inputs_embeds": np.ascontiguousarray(inputs_embeds, dtype=np.float32),
                "attn_mask": np.ascontiguousarray(attn_mask, dtype=np.float32),
            },
        )
        return logits[0].astype(np.float32, copy=False)

    def close(self) -> None:
        self.session = None


# ---------------------------------------------------------------------------
# High-level Punctuator API
# ---------------------------------------------------------------------------

class PunctuatorAscend:
    """Multilingual punctuation restoration engine (88 languages) for Ascend 310B1 / ONNX."""

    def __init__(
        self,
        model_home: str,
        backend: str = "acl",
        device_id: int = 0,
        acl_module=None,
        num_threads: int = 4,
    ):
        self.model_home = model_home
        self.backend_name = backend
        self.cfg = _load_runtime_config(model_home)
        self.seq_len: int = int(self.cfg["seq_len"])
        self.chunk_tokens: int = int(self.cfg["chunk_tokens"])
        self.overlap_tokens: int = int(self.cfg["overlap_tokens"])
        self.hidden_size: int = int(self.cfg["hidden_size"])
        self.num_labels: int = int(self.cfg["num_labels"])
        self.cls_token_id: int = int(self.cfg["cls_token_id"])
        self.sep_token_id: int = int(self.cfg["sep_token_id"])
        self.pad_token_id: int = int(self.cfg["pad_token_id"])
        self.mask_neg_inf: float = float(self.cfg.get("mask_neg_inf", -10000.0))
        self.id2label: dict[int, str] = {int(k): v for k, v in self.cfg["id2label"].items()}

        tok_path = os.path.join(model_home, "tokenizer.json")
        if not os.path.exists(tok_path):
            raise FileNotFoundError(f"Missing tokenizer.json in {model_home}")
        self.tokenizer = Tokenizer.from_file(tok_path)

        emb_path = os.path.join(model_home, "embed_tokens_fp16.npy")
        if not os.path.exists(emb_path):
            raise FileNotFoundError(f"Missing embed_tokens_fp16.npy in {model_home}")
        self.embed_table = np.load(emb_path, mmap_mode="r")  # [256000, 384] fp16

        t0 = time.perf_counter()
        if backend == "acl":
            om_path = os.path.join(model_home, "om", f"punc_s{self.seq_len}.om")
            self.backend = _AclBackend(
                om_path,
                seq_len=self.seq_len,
                num_labels=self.num_labels,
                device_id=device_id,
                acl_module=acl_module,
            )
        elif backend == "onnx":
            onnx_path = os.path.join(model_home, "onnx", f"punc_s{self.seq_len}.onnx")
            self.backend = _OnnxBackend(onnx_path, num_threads=num_threads)
        else:
            raise ValueError(f"Unknown backend: {backend!r}")
        self.load_seconds = round(time.perf_counter() - t0, 3)

        # Reusable host input buffers
        self._dtype = self.backend.in_dtype
        self._pad_embed = np.array(self.embed_table[self.pad_token_id], dtype=self._dtype)

    def _run_window(self, token_ids: list[int]) -> np.ndarray:
        """Run one window of <= (seq_len - 2) content tokens; returns logits [len(token_ids), 6]."""
        window_ids = [self.cls_token_id] + token_ids + [self.sep_token_id]
        valid_len = len(window_ids)
        if valid_len > self.seq_len:
            raise ValueError(f"Window length {valid_len} exceeds static seq_len={self.seq_len}")

        embeds = np.empty((1, self.seq_len, self.hidden_size), dtype=self._dtype)
        embeds[0, :valid_len] = self.embed_table[window_ids]
        if valid_len < self.seq_len:
            embeds[0, valid_len:] = self._pad_embed

        attn_mask = np.full((1, 1, 1, self.seq_len), self.mask_neg_inf, dtype=self._dtype)
        attn_mask[0, 0, 0, :valid_len] = 0.0

        logits = self.backend.run(embeds, attn_mask)  # [seq_len, 6]
        return logits[1 : valid_len - 1]

    def predict(
        self,
        text: str,
        *,
        strip_existing: bool = True,
        chunk_tokens: int | None = None,
        overlap_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Predict per-token punctuation labels and restore punctuated text."""
        t0 = time.perf_counter()
        cleaned = re.sub(r"\s+", " ", strip_marks(text) if strip_existing else text).strip()
        if not cleaned:
            return {
                "text": "",
                "clean_input": "",
                "token_label_ids": [],
                "char_labels": {},
                "stats": {"n_tokens": 0, "n_windows": 0, "elapsed_s": 0.0, "ms_per_window": 0.0},
            }

        chunk_sz = min(chunk_tokens or self.chunk_tokens, self.seq_len - 2)
        overlap = min(overlap_tokens if overlap_tokens is not None else self.overlap_tokens, chunk_sz // 2)

        enc = self.tokenizer.encode(cleaned, add_special_tokens=False)
        ids = enc.ids
        offs = enc.offsets

        token_label_ids: list[int] = []
        char_labels: dict[int, str] = {}
        n_windows = 0
        start = 0
        while start < len(ids):
            end = min(len(ids), start + chunk_sz)
            logits = self._run_window(ids[start:end])
            preds = logits.argmax(axis=-1).tolist()
            keep_to = end if end == len(ids) else end - overlap
            for k in range(start, keep_to):
                lid = int(preds[k - start])
                token_label_ids.append(lid)
                s, e = offs[k]
                if e > s:
                    char_labels[e] = self.id2label[lid]
            n_windows += 1
            if end == len(ids):
                break
            start = keep_to

        out_parts: list[str] = []
        prev = 0
        for e in sorted(char_labels):
            lab = char_labels[e]
            if lab == "0" or not (e == len(cleaned) or cleaned[e] == " " or CJK_RE.match(cleaned[e - 1])):
                continue
            out_parts.append(cleaned[prev:e] + mark_for(lab, cleaned[e - 1]))
            prev = e
        restored = "".join(out_parts) + cleaned[prev:]

        elapsed = time.perf_counter() - t0
        return {
            "text": restored,
            "clean_input": cleaned,
            "token_label_ids": token_label_ids,
            "char_labels": char_labels,
            "stats": {
                "n_tokens": len(ids),
                "n_windows": n_windows,
                "elapsed_s": round(elapsed, 4),
                "ms_per_window": round(1000.0 * elapsed / max(1, n_windows), 2),
            },
        }

    def punctuate(self, text: str, *, strip_existing: bool = True) -> str:
        return self.predict(text, strip_existing=strip_existing)["text"]

    def punctuate_words(
        self,
        words: list[dict[str, Any]],
        *,
        only_unpunctuated: bool = False,
        min_unpunctuated_chars: int = 40,
    ) -> list[dict[str, Any]]:
        """Restore punctuation onto ASR word-timestamp dicts [{start, end, text}, ...] without altering timestamps.

        When `only_unpunctuated=True`, existing punctuation is kept and predicted marks are only
        added inside contiguous unpunctuated spans of length >= `min_unpunctuated_chars`.
        """
        if not words:
            return []

        # Build flat clean string and record each word's [start_char, end_char) span
        pieces: list[str] = []
        spans: list[tuple[int, int]] = []
        orig_has_punc: list[bool] = []
        cursor = 0
        for w in words:
            raw = str(w.get("text", ""))
            orig_has_punc.append(any(ch in SPLIT_PUNCT_SET for ch in raw))
            cleaned_piece = strip_marks(raw)
            # Preserve supplied Latin word boundaries. A punctuation-only
            # previous word can have an empty cleaned piece; do not index it.
            cleaned_piece = re.sub(r"\s+", " ", cleaned_piece)
            if cursor == 0:
                cleaned_piece = cleaned_piece.lstrip()
            start_pos = cursor
            cursor += len(cleaned_piece)
            end_pos = cursor
            pieces.append(cleaned_piece)
            spans.append((start_pos, end_pos))

        joined = "".join(pieces).rstrip()
        if not joined:
            return [dict(w) for w in words]

        pred = self.predict(joined, strip_existing=False)
        char_labels: dict[int, str] = pred["char_labels"]

        # Map character-end positions to predicted punctuation marks
        end_to_mark: dict[int, str] = {}
        for e, lab in char_labels.items():
            if lab == "0" or e <= 0 or e > len(joined):
                continue
            if not (e == len(joined) or joined[e] == " " or CJK_RE.match(joined[e - 1])):
                continue
            end_to_mark[e] = mark_for(lab, joined[e - 1])

        # Determine which word indices are allowed to receive restored punctuation
        allow_restore = [True] * len(words)
        if only_unpunctuated:
            allow_restore = [False] * len(words)
            run_start = 0
            run_chars = 0
            for idx in range(len(words)):
                run_chars += spans[idx][1] - spans[idx][0]
                if orig_has_punc[idx]:
                    if run_chars >= min_unpunctuated_chars:
                        for j in range(run_start, idx):
                            allow_restore[j] = True
                    run_start = idx + 1
                    run_chars = 0
            if run_chars >= min_unpunctuated_chars:
                for j in range(run_start, len(words)):
                    allow_restore[j] = True

        result: list[dict[str, Any]] = []
        for idx, w in enumerate(words):
            nw = dict(w)
            s, e = spans[idx]
            if only_unpunctuated and not allow_restore[idx]:
                result.append(nw)
                continue
            if only_unpunctuated:
                base_text = str(w.get("text", ""))
                # Append mark only if this word doesn't already end with punctuation
                if e > s and e in end_to_mark and not any(ch in SPLIT_PUNCT_SET for ch in base_text[-2:]):
                    nw["text"] = base_text + end_to_mark[e]
                result.append(nw)
            else:
                # Full restoration mode: rebuild text from stripped piece + any internal/trailing marks
                piece_text = pieces[idx]
                if e > s:
                    # Handle multi-char CJK words (e.g. "什么") where punctuation may land inside or at word end
                    rebuilt: list[str] = []
                    prev_rel = 0
                    for pos in range(s + 1, e + 1):
                        if pos in end_to_mark:
                            rel = pos - s
                            rebuilt.append(piece_text[prev_rel:rel] + end_to_mark[pos])
                            prev_rel = rel
                    rebuilt.append(piece_text[prev_rel:])
                    nw["text"] = "".join(rebuilt)
                else:
                    nw["text"] = piece_text
                result.append(nw)
        return result

    def close(self) -> None:
        self.backend.close()

    def __enter__(self) -> PunctuatorAscend:
        return self

    def __exit__(self, *args) -> None:
        self.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Horizon-Labs/punctuation-restoration-small (Ascend 310B1 / ONNX) CLI")
    ap.add_argument("--model-home", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--backend", choices=["acl", "onnx"], default="acl")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--text", default=None, help="Raw text to punctuate")
    ap.add_argument("--file", default=None, help="Path to UTF-8 text file to punctuate")
    ap.add_argument("--words-json", default=None, help="Path to ASR words.json [{start, end, text}, ...]")
    ap.add_argument("--only-unpunctuated", action="store_true", help="For --words-json: only restore punctuation in long unpunctuated spans")
    ap.add_argument("--out", default=None, help="Optional output file path")
    args = ap.parse_args()

    if sum(x is not None for x in (args.text, args.file, args.words_json)) != 1:
        ap.error("Specify exactly one of --text, --file, or --words-json")

    with PunctuatorAscend(args.model_home, backend=args.backend, device_id=args.device_id) as punc:
        if args.words_json is not None:
            with open(args.words_json, encoding="utf-8") as f:
                words = json.load(f)
            t0 = time.perf_counter()
            out_words = punc.punctuate_words(words, only_unpunctuated=args.only_unpunctuated)
            dt = time.perf_counter() - t0
            print(f"Load: {punc.load_seconds:.3f}s | Mem: {punc.backend.memory_stats}")
            print(f"Words: {len(words)} -> {len(out_words)} in {dt:.3f}s")
            preview = "".join(w["text"] for w in out_words[:80])
            print(f"Preview: {preview}")
            if args.out:
                with open(args.out, "w", encoding="utf-8") as f:
                    json.dump(out_words, f, ensure_ascii=False, indent=2)
        else:
            raw = args.text if args.text is not None else open(args.file, encoding="utf-8").read()
            res = punc.predict(raw)
            print(f"Load: {punc.load_seconds:.3f}s | Mem: {punc.backend.memory_stats}")
            print(f"Stats: {res['stats']}")
            print(res["text"])
            if args.out:
                with open(args.out, "w", encoding="utf-8") as f:
                    f.write(res["text"])


if __name__ == "__main__":
    main()
