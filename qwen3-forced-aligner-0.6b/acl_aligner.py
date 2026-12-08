"""Qwen3-ForcedAligner-0.6B Ascend 310B1 ACL & ONNX Runtime Engine.

Features:
  - Shared-workspace ACL loader: audio_encoder_8s.om + 4-stage text_aligner_s1024_p{0..3}of4.om
    share ONE single 1.54 GB workspace buffer (~2.94 GB total NPU RAM, zero reuse-memory bug).
  - Zero-copy device ping-pong buffers between the 4 text_aligner stages.
  - CPU mmap float16 embedding table (298 MB file, near-zero resident RAM).
  - Dual backend ('acl' for 310B1 NPU, 'onnx' for x86_64 CPU verification) sharing identical
    preprocessing, window packing, punctuation restoration, and LIS timestamp decoding.
  - Drop-in output format [{start, end, text}, ...] directly compatible with whisper-subtitle.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from align_preprocess import (
    AlignerTokenizer,
    AlignmentWindow,
    decode_timestamps,
    extract_whisper_mel,
    get_feat_extract_output_lengths,
    pack_segments_for_alignment,
    parse_srt,
    split_mel_into_8s_windows,
    tokenize_with_punctuation,
)


ACL_DTYPES = {0: np.float32, 1: np.float16, 3: np.int32, 9: np.int64, 12: np.bool_}
ACL_ERROR_REPEAT_INITIALIZE = 100002
_ACL_INITIALIZED = False


def _acl_check(code: int, op: str) -> None:
    if code != 0:
        raise RuntimeError(f"ACL error in {op}: code={code}")


def _acl_init_once(acl) -> None:
    global _ACL_INITIALIZED
    if _ACL_INITIALIZED:
        return
    code = acl.init()
    if code not in (0, ACL_ERROR_REPEAT_INITIALIZE):
        _acl_check(code, "acl.init")
    _ACL_INITIALIZED = True


@dataclass
class AclTensorSlot:
    name: str
    shape: Tuple[int, ...]
    dtype: np.dtype
    size: int
    ptr: int
    owns_ptr: bool
    data_buf: object


class _SharedAclStage:
    """One loaded OM model sharing an external device workspace buffer."""

    def __init__(
        self,
        acl,
        om_path: Path,
        shared_work_ptr: int,
        work_size: int,
        weight_size: int,
        external_in_ptrs: Optional[Dict[int, int]] = None,
        external_out_ptrs: Optional[Dict[int, int]] = None,
    ):
        self.acl = acl
        self.om_path = om_path
        self.work_size = work_size
        self.weight_size = weight_size
        self.weight_ptr: Optional[int] = None
        self.model_id: Optional[int] = None
        self.desc = None
        self.in_dataset = None
        self.out_dataset = None
        self.inputs: List[AclTensorSlot] = []
        self.outputs: List[AclTensorSlot] = []

        try:
            if weight_size > 0:
                self.weight_ptr, code = acl.rt.malloc(weight_size, 0)
                _acl_check(code, f"malloc(weight:{om_path.name})")
            else:
                self.weight_ptr = 0

            self.model_id, code = acl.mdl.load_from_file_with_mem(
                str(om_path.resolve(strict=True)),
                shared_work_ptr,
                work_size,
                self.weight_ptr,
                weight_size,
            )
            _acl_check(code, f"load_from_file_with_mem({om_path.name})")

            self.desc = acl.mdl.create_desc()
            _acl_check(acl.mdl.get_desc(self.desc, self.model_id), f"get_desc({om_path.name})")

            self.in_dataset, self.inputs = self._build_io("input", external_in_ptrs or {})
            self.out_dataset, self.outputs = self._build_io("output", external_out_ptrs or {})
        except Exception:
            self.close()
            raise

    def _build_io(self, direction: str, ext_ptrs: Dict[int, int]) -> Tuple[object, List[AclTensorSlot]]:
        acl = self.acl
        dataset = acl.mdl.create_dataset()
        count = getattr(acl.mdl, f"get_num_{direction}s")(self.desc)
        slots: List[AclTensorSlot] = []
        for idx in range(count):
            dims, code = getattr(acl.mdl, f"get_{direction}_dims")(self.desc, idx)
            _acl_check(code, f"get_{direction}_dims")
            name = getattr(acl.mdl, f"get_{direction}_name_by_index")(self.desc, idx)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            name = name.rsplit(":", 1)[-1]
            dtype = np.dtype(ACL_DTYPES[getattr(acl.mdl, f"get_{direction}_data_type")(self.desc, idx)])
            size = int(getattr(acl.mdl, f"get_{direction}_size_by_index")(self.desc, idx))
            shape = tuple(int(d) for d in dims["dims"])
            if idx in ext_ptrs:
                ptr = ext_ptrs[idx]
                owns = False
            else:
                ptr, code = acl.rt.malloc(size, 0)
                _acl_check(code, f"malloc({direction}:{name})")
                owns = True
            dbuf = acl.create_data_buffer(ptr, size)
            _, code = acl.mdl.add_dataset_buffer(dataset, dbuf)
            _acl_check(code, f"add_dataset_buffer({direction}:{name})")
            slots.append(AclTensorSlot(name, shape, dtype, size, ptr, owns, dbuf))
        return dataset, slots

    def write_input(self, idx: int, arr: np.ndarray) -> None:
        slot = self.inputs[idx]
        buf = np.ascontiguousarray(arr, dtype=slot.dtype)
        if buf.shape != slot.shape:
            raise ValueError(f"{self.om_path.name} input[{idx}] expects {slot.shape}, got {buf.shape}")
        _acl_check(self.acl.rt.memcpy(slot.ptr, slot.size, buf.ctypes.data, slot.size, 3), "memcpy(H2D)")

    def execute(self) -> None:
        _acl_check(self.acl.mdl.execute(self.model_id, self.in_dataset, self.out_dataset), f"execute({self.om_path.name})")

    def read_output(self, idx: int) -> np.ndarray:
        slot = self.outputs[idx]
        out = np.empty(slot.shape, dtype=slot.dtype)
        _acl_check(self.acl.rt.memcpy(out.ctypes.data, slot.size, slot.ptr, slot.size, 3), "memcpy(D2H)")
        return out

    def close(self) -> None:
        acl = self.acl
        if self.model_id is not None:
            acl.mdl.unload(self.model_id)
            self.model_id = None
        for slot in self.inputs + self.outputs:
            if slot.data_buf is not None:
                acl.destroy_data_buffer(slot.data_buf)
            if slot.owns_ptr and slot.ptr:
                acl.rt.free(slot.ptr)
        self.inputs.clear()
        self.outputs.clear()
        if self.in_dataset is not None:
            acl.mdl.destroy_dataset(self.in_dataset)
            self.in_dataset = None
        if self.out_dataset is not None:
            acl.mdl.destroy_dataset(self.out_dataset)
            self.out_dataset = None
        if self.desc is not None:
            acl.mdl.destroy_desc(self.desc)
            self.desc = None
        if self.weight_ptr:
            acl.rt.free(self.weight_ptr)
            self.weight_ptr = None


class _AclBackend:
    """Ascend 310B1 shared-workspace runtime for audio_encoder_8s + 4-stage (or 1-stage) text_aligner."""

    def __init__(self, model_dir: Path, seq_len: int = 1024, splits: int = 4, device_id: int = 0, acl_mod=None):
        if acl_mod is None:
            import acl as acl_mod
        self.acl = acl_mod
        self.device_id = device_id
        self.seq_len = seq_len
        self.splits = splits
        self.context = None
        self.shared_work_ptr: Optional[int] = None
        self.shared_work_size: int = 0
        self.ping_ptr: Optional[int] = None
        self.pong_ptr: Optional[int] = None
        self.audio_stage: Optional[_SharedAclStage] = None
        self.text_stages: List[_SharedAclStage] = []
        self.closed = False

        # Resolve OM files
        om_dir = model_dir / "om" if (model_dir / "om").is_dir() else model_dir
        audio_om = om_dir / "audio_encoder_8s.om"
        if splits == 1:
            text_oms = [om_dir / f"text_aligner_s{seq_len}.om"]
        else:
            text_oms = [om_dir / f"text_aligner_s{seq_len}_p{i}of{splits}.om" for i in range(splits)]

        for p in [audio_om] + text_oms:
            if not p.is_file():
                raise FileNotFoundError(f"Missing OM file: {p}")

        _acl_init_once(self.acl)
        try:
            _acl_check(self.acl.rt.set_device(device_id), "set_device")
            self.context, code = self.acl.rt.create_context(device_id)
            _acl_check(code, "create_context")
            run_mode, code = self.acl.rt.get_run_mode()
            _acl_check(code, "get_run_mode")
            if run_mode != 0:
                raise RuntimeError(f"Expected 310B RC/SoC mode (run_mode=0), got {run_mode}")

            # 1. Query memory sizes of all OMs and allocate ONE shared workspace buffer
            sizes = []
            for p in [audio_om] + text_oms:
                w_sz, wt_sz, code = self.acl.mdl.query_size(str(p.resolve(strict=True)))
                _acl_check(code, f"query_size({p.name})")
                sizes.append((p, int(w_sz), int(wt_sz)))

            self.shared_work_size = max(w for _, w, _ in sizes)
            self.total_weight_size = sum(wt for _, _, wt in sizes)
            self.shared_work_ptr, code = self.acl.rt.malloc(self.shared_work_size, 0)
            _acl_check(code, "malloc(shared_workspace)")

            # 2. Allocate two ping-pong FP16 [1, seq_len, 1024] buffers for zero-copy stage chaining
            hidden_bytes = 1 * seq_len * 1024 * 2  # FP16
            self.ping_ptr, code = self.acl.rt.malloc(hidden_bytes, 0)
            _acl_check(code, "malloc(ping)")
            if splits > 1:
                self.pong_ptr, code = self.acl.rt.malloc(hidden_bytes, 0)
                _acl_check(code, "malloc(pong)")

            # 3. Load audio_encoder_8s.om sharing workspace
            a_path, a_work, a_wt = sizes[0]
            self.audio_stage = _SharedAclStage(self.acl, a_path, self.shared_work_ptr, a_work, a_wt)

            # 4. Load text_aligner stages sharing workspace & ping-pong IO buffers
            for idx, (t_path, t_work, t_wt) in enumerate(sizes[1:]):
                in_ptr = self.ping_ptr if (idx % 2 == 0) else self.pong_ptr
                is_last = (idx == len(text_oms) - 1)
                ext_out = None if is_last else {0: (self.pong_ptr if (idx % 2 == 0) else self.ping_ptr)}
                stage = _SharedAclStage(
                    self.acl, t_path, self.shared_work_ptr, t_work, t_wt,
                    external_in_ptrs={0: in_ptr},
                    external_out_ptrs=ext_out,
                )
                self.text_stages.append(stage)
        except Exception:
            self.close()
            raise

    def run_audio_window(self, mel_chunks: np.ndarray, attn_mask: np.ndarray) -> np.ndarray:
        _acl_check(self.acl.rt.set_context(self.context), "set_context")
        self.audio_stage.write_input(0, mel_chunks)
        self.audio_stage.write_input(1, attn_mask)
        self.audio_stage.execute()
        return self.audio_stage.read_output(0)  # FP16 [104, 1024]

    def run_text_aligner(self, inputs_embeds: np.ndarray) -> np.ndarray:
        _acl_check(self.acl.rt.set_context(self.context), "set_context")
        self.text_stages[0].write_input(0, inputs_embeds)
        for stage in self.text_stages:
            stage.execute()
        return self.text_stages[-1].read_output(0)[0]  # INT32 [S]

    def memory_summary_mb(self) -> Dict[str, float]:
        return {
            "weights_mb": round(self.total_weight_size / (1024 * 1024), 1),
            "shared_workspace_mb": round(self.shared_work_size / (1024 * 1024), 1),
            "total_npu_mb": round((self.total_weight_size + self.shared_work_size) / (1024 * 1024), 1),
        }

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.context is not None:
            self.acl.rt.set_context(self.context)
        for st in self.text_stages:
            st.close()
        self.text_stages.clear()
        if self.audio_stage is not None:
            self.audio_stage.close()
            self.audio_stage = None
        for ptr_name in ("ping_ptr", "pong_ptr", "shared_work_ptr"):
            ptr = getattr(self, ptr_name)
            if ptr:
                self.acl.rt.free(ptr)
                setattr(self, ptr_name, None)
        if self.context is not None:
            self.acl.rt.destroy_context(self.context)
            self.context = None


class _OnnxBackend:
    """CPU ONNXRuntime backend mirroring _AclBackend exactly for local verification."""

    def __init__(self, model_dir: Path, seq_len: int = 1024, splits: int = 4, num_threads: int = 8):
        import onnxruntime as ort

        onnx_dir = model_dir / "onnx" if (model_dir / "onnx").is_dir() else model_dir
        audio_onnx = onnx_dir / "audio_encoder_8s.onnx"
        if splits == 1:
            text_onnxs = [onnx_dir / f"text_aligner_s{seq_len}.onnx"]
        else:
            text_onnxs = [onnx_dir / f"text_aligner_s{seq_len}_p{i}of{splits}.onnx" for i in range(splits)]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        self.audio_sess = ort.InferenceSession(str(audio_onnx), opts, providers=["CPUExecutionProvider"])
        self.text_sess = [ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"]) for p in text_onnxs]
        self.seq_len = seq_len

    def run_audio_window(self, mel_chunks: np.ndarray, attn_mask: np.ndarray) -> np.ndarray:
        return self.audio_sess.run(None, {
            "mel_chunks": mel_chunks.astype(np.float32),
            "attn_mask": attn_mask.astype(np.float32),
        })[0]

    def run_text_aligner(self, inputs_embeds: np.ndarray) -> np.ndarray:
        x = inputs_embeds.astype(np.float32)
        for idx, sess in enumerate(self.text_sess):
            in_name = sess.get_inputs()[0].name
            x = sess.run(None, {in_name: x})[0]
        return x[0].astype(np.int32)

    def memory_summary_mb(self) -> Dict[str, float]:
        return {"backend": "onnx_cpu"}

    def close(self) -> None:
        self.audio_sess = None
        self.text_sess = []


class Qwen3ForcedAlignerAscend:
    """High-level forced aligner for short clips and arbitrarily long audio."""

    def __init__(
        self,
        model_dir: str | Path,
        backend: str = "acl",
        seq_len: int = 1024,
        splits: int = 4,
        device_id: int = 0,
        cpu_threads: int = 8,
    ):
        self.model_dir = Path(model_dir)
        self.seq_len = seq_len
        self.backend_name = backend.lower()

        # Locate tokenizer & config & embed_tokens_fp16.npy
        tok_dir = self.model_dir
        if not (tok_dir / "config.json").is_file() and (self.model_dir / "weights" / "Qwen3-ForcedAligner-0.6B").is_dir():
            tok_dir = self.model_dir / "weights" / "Qwen3-ForcedAligner-0.6B"
        # Prefer standalone tokenizer.json if placed alongside onnx/ or model_dir
        self.tokenizer = AlignerTokenizer(tok_dir)
        if (self.model_dir / "onnx" / "tokenizer.json").is_file() and self.tokenizer._mode != "tokenizers":
            from tokenizers import Tokenizer
            self.tokenizer._tok = Tokenizer.from_file(str(self.model_dir / "onnx" / "tokenizer.json"))
            self.tokenizer._mode = "tokenizers"

        emb_candidates = [
            self.model_dir / "embed_tokens_fp16.npy",
            self.model_dir / "onnx" / "embed_tokens_fp16.npy",
        ]
        emb_path = next((p for p in emb_candidates if p.is_file()), None)
        if emb_path is None:
            raise FileNotFoundError(f"Missing embed_tokens_fp16.npy in {self.model_dir}")
        self.embed_table = np.load(str(emb_path), mmap_mode="r")  # [152064, 1024] float16

        if self.backend_name == "acl":
            self.backend = _AclBackend(self.model_dir, seq_len=seq_len, splits=splits, device_id=device_id)
        elif self.backend_name == "onnx":
            self.backend = _OnnxBackend(self.model_dir, seq_len=seq_len, splits=splits, num_threads=cpu_threads)
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        self.audio_seconds = 0.0
        self.text_seconds = 0.0
        self.windows_run = 0

    def __enter__(self) -> "Qwen3ForcedAlignerAscend":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        if self.backend is not None:
            self.backend.close()

    def align_window(
        self,
        audio_16k: np.ndarray,
        align_words: Sequence[str],
        surface_words: Optional[Sequence[str]] = None,
        time_offset: float = 0.0,
    ) -> List[Dict]:
        """Align one window of audio (<= ~35s) against pre-tokenized words.

        Returns list of {"start": float, "end": float, "text": str}.
        """
        if not align_words or audio_16k.size == 0:
            return []
        if surface_words is None:
            surface_words = align_words

        mel = extract_whisper_mel(audio_16k)
        num_audio_tokens = get_feat_extract_output_lengths(mel.shape[1])
        input_ids, ts_positions = self.tokenizer.build_input_ids(align_words, num_audio_tokens)
        if len(input_ids) > self.seq_len:
            raise ValueError(
                f"Window sequence length {len(input_ids)} exceeds static budget {self.seq_len} "
                f"(audio_tokens={num_audio_tokens}, words={len(align_words)})"
            )

        # 1. Encode audio in 8-second chunks
        t0 = time.perf_counter()
        chunks = []
        for mel_c, mask_c, vlen in split_mel_into_8s_windows(mel):
            out = self.backend.run_audio_window(mel_c, mask_c)
            chunks.append(out[:vlen])
        audio_embeds = np.concatenate(chunks, axis=0)
        assert audio_embeds.shape == (num_audio_tokens, 1024)
        self.audio_seconds += time.perf_counter() - t0

        # 2. Splice audio embeddings into text embeddings (right-padded to seq_len)
        dtype = np.float16 if self.backend_name == "acl" else np.float32
        inputs_embeds = np.zeros((1, self.seq_len, 1024), dtype=dtype)
        inputs_embeds[0, : len(input_ids)] = self.embed_table[input_ids].astype(dtype, copy=False)
        inputs_embeds[0, 1 : 1 + num_audio_tokens] = audio_embeds.astype(dtype, copy=False)

        # 3. Single forward pass through Qwen3-0.6B aligner backbone
        t1 = time.perf_counter()
        pred_ids = self.backend.run_text_aligner(inputs_embeds)
        self.text_seconds += time.perf_counter() - t1
        self.windows_run += 1

        ts_class_ids = [int(pred_ids[p]) for p in ts_positions]
        aligned = decode_timestamps(
            align_words,
            ts_class_ids,
            segment_time_ms=self.tokenizer.timestamp_segment_time,
            time_offset=time_offset,
        )

        win_dur = len(audio_16k) / 16000.0
        max_t = round(time_offset + win_dur, 3)
        results: List[Dict] = []
        for item, surf in zip(aligned, surface_words):
            s = min(max(item.start, time_offset), max_t)
            e = min(max(item.end, s), max_t)
            results.append({"start": round(s, 3), "end": round(e, 3), "text": surf})
        return results

    def align_text(
        self,
        audio_16k: np.ndarray,
        text: str,
        language: str = "japanese",
        time_offset: float = 0.0,
    ) -> List[Dict]:
        """Align a single short clip (<= ~35s) against raw text (preserving punctuation)."""
        aw, sw = tokenize_with_punctuation(text, language=language)
        if not aw:
            return []
        return self.align_window(audio_16k, aw, sw, time_offset=time_offset)

    def align_segments(
        self,
        audio_16k: np.ndarray,
        segments: Sequence[Dict],
        language: str = "japanese",
        max_window_sec: float = 35.0,
        max_gap_sec: float = 4.0,
        pad_sec: float = 0.35,
    ) -> List[Dict]:
        """Re-align arbitrarily long audio given coarse ASR segments [{start, end, text}, ...].

        Packs segments into <= seq_len windows, aligns each window, enforces global monotonicity
        across window boundaries, and returns [{start, end, text}, ...] with punctuation preserved.
        """
        audio_dur = len(audio_16k) / 16000.0
        windows = pack_segments_for_alignment(
            segments=segments,
            tokenizer=self.tokenizer,
            audio_duration=audio_dur,
            language=language,
            max_seq_len=self.seq_len,
            max_window_sec=max_window_sec,
            max_gap_sec=max_gap_sec,
            pad_sec=pad_sec,
        )
        all_words: List[Dict] = []
        last_end = 0.0
        for win in windows:
            i0 = max(0, int(round(win.start_s * 16000)))
            i1 = min(len(audio_16k), int(round(win.end_s * 16000)))
            if i1 <= i0:
                continue
            actual_offset = i0 / 16000.0
            words = self.align_window(audio_16k[i0:i1], win.align_words, win.surface_words, time_offset=actual_offset)
            for w in words:
                if w["start"] < last_end:
                    w["start"] = last_end
                if w["end"] < w["start"]:
                    w["end"] = w["start"]
                last_end = w["end"]
                all_words.append(w)
        return all_words


def load_audio_16k(path: str | Path, start_s: Optional[float] = None, duration_s: Optional[float] = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error"]
    if start_s is not None:
        cmd += ["-ss", str(start_s)]
    if duration_s is not None:
        cmd += ["-t", str(duration_s)]
    cmd += ["-i", str(path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32).copy()


def main():
    parser = argparse.ArgumentParser(description="Qwen3-ForcedAligner-0.6B Ascend 310B1 / ONNX CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_align = sub.add_parser("align", help="Align a short audio clip against transcript text")
    p_align.add_argument("audio")
    p_align.add_argument("--text", required=True)
    p_align.add_argument("--language", default="japanese")
    p_align.add_argument("--model-dir", default=str(Path(__file__).resolve().parent))
    p_align.add_argument("--backend", choices=["acl", "onnx"], default="acl")
    p_align.add_argument("--seq-len", type=int, default=1024)
    p_align.add_argument("--splits", type=int, default=4)
    p_align.add_argument("--start", type=float, default=None)
    p_align.add_argument("--duration", type=float, default=None)
    p_align.add_argument("--output-json", default=None)

    p_re = sub.add_parser("realign", help="Re-align a long audio file from an existing SRT/JSON")
    p_re.add_argument("audio")
    p_re.add_argument("--input-srt", required=True)
    p_re.add_argument("--language", default="japanese")
    p_re.add_argument("--model-dir", default=str(Path(__file__).resolve().parent))
    p_re.add_argument("--backend", choices=["acl", "onnx"], default="acl")
    p_re.add_argument("--seq-len", type=int, default=1024)
    p_re.add_argument("--splits", type=int, default=4)
    p_re.add_argument("--output-json", required=True)

    args = parser.parse_args()
    t_load = time.perf_counter()
    with Qwen3ForcedAlignerAscend(
        args.model_dir, backend=args.backend, seq_len=args.seq_len, splits=args.splits
    ) as aligner:
        print(f"Loaded aligner ({args.backend}) in {time.perf_counter() - t_load:.2f}s | {aligner.backend.memory_summary_mb()}")
        if args.cmd == "align":
            wav = load_audio_16k(args.audio, start_s=args.start, duration_s=args.duration)
            t0 = time.perf_counter()
            words = aligner.align_text(wav, args.text, language=args.language)
            dt = time.perf_counter() - t0
            print(f"Aligned {len(words)} words on {len(wav)/16000:.2f}s audio in {dt:.3f}s "
                  f"(audio_enc={aligner.audio_seconds:.3f}s, text_align={aligner.text_seconds:.3f}s)")
            for w in words[:40]:
                print(f"  [{w['start']:6.3f}s -> {w['end']:6.3f}s] {w['text']}")
            if args.output_json:
                Path(args.output_json).write_text(json.dumps(words, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            wav = load_audio_16k(args.audio)
            segs = parse_srt(args.input_srt)
            t0 = time.perf_counter()
            words = aligner.align_segments(wav, segs, language=args.language)
            dt = time.perf_counter() - t0
            print(f"Re-aligned {len(segs)} segments -> {len(words)} words across {aligner.windows_run} windows "
                  f"on {len(wav)/16000:.1f}s audio in {dt:.2f}s (RTF={dt/(len(wav)/16000):.4f})")
            Path(args.output_json).write_text(json.dumps(words, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
