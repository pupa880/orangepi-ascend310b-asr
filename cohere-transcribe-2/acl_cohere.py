"""Cohere Transcribe 2 (2B) inference runner for Ascend 310B1 (pyacl) and local ONNX Runtime.

Key 310B1 design features:
  - 6 x 8-layer FastConformer encoder stages + 1 x 8-layer GQA decoder step, ALL sharing
    ONE preallocated workspace buffer via acl.mdl.load_from_file_with_mem (--disable_reuse_memory=1).
  - Zero-copy device ping-pong buffers between encoder stages and precomputed decoder cross-KV.
  - Seq-first static KV-cache [512, 8, 4, 128]: each decode step updates KV in-place via
    two 8 KB Device-to-Device memcpys (zero CPU KV round-trip).
  - Pure-NumPy preprocessing, tokenization, and native 80ms CTC + 10ms boundary alignment
    (zero PyTorch / transformers / torchaudio dependency on board).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import time
from typing import Any

import numpy as np

from cohere_preprocess import (
    DEFAULT_DITHER,
    MAX_DEC_LEN,
    NO_SPACE_LANGS,
    SAMPLE_RATE,
    T_ENC,
    CohereTokenizer,
    NativeAlignmentHeadNumPy,
    build_decoder_rope_tables,
    build_static_encoder_inputs,
    is_cjk_or_kana_script,
    split_audio_chunks_energy,
)


def detect_repetition_loop(
    gen_tokens: list[int],
    max_period: int = 24,
) -> tuple[int, int] | None:
    """Detect a runaway autoregressive repetition loop at the end of `gen_tokens`.

    Uses a high-threshold safety valve (`min_repeats >= 8`, typically 48-70+
    consecutive locked tokens) so genuinely repeated speech (e.g. exclamations,
    chants, or choruses repeated 5-10 times) is left untouched while runaway
    decoder loops are stopped early.

    Returns `(loop_start, period)` where `loop_start` is the earliest token index
    where the looping suffix begins, and `period > 0` for an exact periodic loop
    or `period == 0` for a low-diversity drifting loop. Returns `None` if no loop
    is detected.
    """
    n = len(gen_tokens)
    for p in range(1, min(max_period, n // 8) + 1):
        min_repeats = min(24, max(8, (64 + p - 1) // p))
        span = p * min_repeats
        if n < span:
            continue
        pat = gen_tokens[n - p :]
        if all(
            gen_tokens[n - (r + 1) * p : n - r * p] == pat
            for r in range(1, min_repeats)
        ):
            loop_start = n - span
            while loop_start >= p and gen_tokens[loop_start - p : loop_start] == pat:
                loop_start -= p
            # Re-align phase to the true first token of the repeated pattern.
            while loop_start > 0 and gen_tokens[loop_start - 1] == gen_tokens[loop_start - 1 + p]:
                loop_start -= 1
            return loop_start, p

    if n >= 80:
        win = gen_tokens[n - 80 :]
        if len(set(win)) <= 5:
            counts: dict[int, int] = {}
            for tid in win:
                counts[tid] = counts.get(tid, 0) + 1
            dom = {tid for tid, c in counts.items() if c >= 4}
            loop_start = n - 80
            while loop_start > 0 and gen_tokens[loop_start - 1] in dom:
                loop_start -= 1
            return loop_start, 0
    return None


def trim_repetition_loop(
    gen_tokens: list[int],
    loop_start: int,
    period: int,
) -> list[int]:
    """Trim a detected repetition loop while preserving any real prefix before it.

    If the loop started essentially at the beginning of the chunk (`loop_start <= 2`),
    the entire chunk is treated as a hallucination and discarded. Otherwise, keep
    the prefix plus at most one copy of an exact periodic pattern.
    """
    if loop_start <= 2:
        return []
    keep = loop_start + period if period > 0 else loop_start
    return gen_tokens[:keep]


def load_audio_16k_mono(path: str) -> np.ndarray:
    """Load any audio/video file as 16 kHz mono float32 waveform (soundfile -> ffmpeg fallback)."""
    try:
        import soundfile as sf

        wav, sr = sf.read(path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr == SAMPLE_RATE:
            return np.ascontiguousarray(wav, dtype=np.float32)
    except Exception:
        pass

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        path,
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    out = subprocess.check_output(cmd)
    return np.frombuffer(out, dtype=np.float32).copy()


def _check_ret(ret: int, msg: str):
    if ret != 0:
        raise RuntimeError(f"ACL error {ret} in {msg}")


def _runtime_layout(model_home: str) -> dict:
    """Exported layout, defaulting to 2B. Legacy h_l24 names mean the configured
    boundary tap, which is block 18 for Nano and block 24 for 2B.
    """
    path = os.path.join(model_home, "runtime_config.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {
        "encoder_hidden_size": 1280,
        "ctc_stage": 1,
        "boundary_stage": 3,
        "decoder_layers": 8,
        "decoder_kv_heads": 4,
        "decoder_head_dim": 128,
        "decoder_rope_theta": 10000.0,
        "vocab_size": 16384,
    }


# ---------------------------------------------------------------------------
# Pure pyacl backend (Ascend 310B1)
# ---------------------------------------------------------------------------

class _AclSharedModel:
    """One .om model loaded into a shared workspace buffer with custom external IO binding."""

    def __init__(self, acl, om_path: str, shared_work_ptr: int, shared_work_size: int):
        self.acl = acl
        self.om_path = om_path
        work_size, weight_size, ret = acl.mdl.query_size(om_path)
        _check_ret(ret, f"query_size({om_path})")
        if work_size > shared_work_size:
            raise RuntimeError(f"{om_path} needs work_size={work_size} > shared={shared_work_size}")
        self.work_size = int(work_size)
        self.weight_size = int(weight_size)

        self.weight_ptr, ret = acl.rt.malloc(self.weight_size, 0)
        _check_ret(ret, f"malloc weight ({om_path})")
        self.model_id, ret = acl.mdl.load_from_file_with_mem(
            om_path,
            shared_work_ptr,
            shared_work_size,
            self.weight_ptr,
            self.weight_size,
        )
        _check_ret(ret, f"load_from_file_with_mem({om_path})")
        self.desc = acl.mdl.create_desc()
        _check_ret(acl.mdl.get_desc(self.desc, self.model_id), f"get_desc({om_path})")

        self.n_inputs = acl.mdl.get_num_inputs(self.desc)
        self.n_outputs = acl.mdl.get_num_outputs(self.desc)
        self.in_sizes = [int(acl.mdl.get_input_size_by_index(self.desc, i)) for i in range(self.n_inputs)]
        self.out_sizes = [int(acl.mdl.get_output_size_by_index(self.desc, i)) for i in range(self.n_outputs)]

        self._in_ds = None
        self._out_ds = None
        self._data_bufs: list[Any] = []
        self._closed = False

    def bind(self, in_ptrs: list[int], out_ptrs: list[int]):
        """Bind pre-allocated device pointers for all inputs and outputs."""
        assert len(in_ptrs) == self.n_inputs, f"{self.om_path}: expected {self.n_inputs} inputs, got {len(in_ptrs)}"
        assert len(out_ptrs) == self.n_outputs, f"{self.om_path}: expected {self.n_outputs} outputs, got {len(out_ptrs)}"
        self._free_datasets()
        acl = self.acl
        self._in_ds = acl.mdl.create_dataset()
        for ptr, sz in zip(in_ptrs, self.in_sizes):
            db = acl.create_data_buffer(ptr, sz)
            _, ret = acl.mdl.add_dataset_buffer(self._in_ds, db)
            _check_ret(ret, "add_dataset_buffer(in)")
            self._data_bufs.append(db)

        self._out_ds = acl.mdl.create_dataset()
        for ptr, sz in zip(out_ptrs, self.out_sizes):
            db = acl.create_data_buffer(ptr, sz)
            _, ret = acl.mdl.add_dataset_buffer(self._out_ds, db)
            _check_ret(ret, "add_dataset_buffer(out)")
            self._data_bufs.append(db)

    def execute(self):
        ret = self.acl.mdl.execute(self.model_id, self._in_ds, self._out_ds)
        _check_ret(ret, f"execute({self.om_path})")

    def _free_datasets(self):
        acl = self.acl
        if self._in_ds is not None:
            acl.mdl.destroy_dataset(self._in_ds)
            self._in_ds = None
        if self._out_ds is not None:
            acl.mdl.destroy_dataset(self._out_ds)
            self._out_ds = None
        for db in self._data_bufs:
            acl.destroy_data_buffer(db)
        self._data_bufs.clear()

    def close(self):
        if self._closed:
            return
        self._closed = True
        acl = self.acl
        # Always unload model FIRST before freeing weight memory
        try:
            acl.mdl.unload(self.model_id)
        finally:
            self._free_datasets()
            if self.desc is not None:
                acl.mdl.destroy_desc(self.desc)
                self.desc = None
            if self.weight_ptr:
                acl.rt.free(self.weight_ptr)
                self.weight_ptr = 0


class _AclBackend:
    """Manages ACL context, shared workspace, 7 .om models, and zero-copy device buffers."""

    MODEL_NAMES = ["enc_p0", "enc_p1", "enc_p2", "enc_p3", "enc_p4", "enc_p5", "dec_step"]
    ACL_MEMCPY_H2D = 1
    ACL_MEMCPY_D2H = 2
    ACL_MEMCPY_D2D = 3

    def __init__(self, om_dir: str, device_id: int = 0, acl_module=None, layout: dict | None = None):
        if acl_module is None:
            import acl as acl_module
        self.acl = acl_module
        self.device_id = device_id
        self.om_dir = om_dir
        self.layout = layout or _runtime_layout(os.path.dirname(om_dir))
        self._closed = False
        self._owned_ptrs: list[int] = []
        self.models: dict[str, _AclSharedModel] = {}

        ret = self.acl.init()
        # ret == 100002 means ACL already initialized in this process
        if ret not in (0, 100002):
            _check_ret(ret, "acl.init")
        self._did_init = (ret == 0)
        _check_ret(self.acl.rt.set_device(device_id), f"set_device({device_id})")
        self.context, ret = self.acl.rt.create_context(device_id)
        _check_ret(ret, "create_context")

        # 1. Query all 7 .om workspace sizes to allocate ONE shared workspace
        om_paths = {n: os.path.join(om_dir, f"{n}.om") for n in self.MODEL_NAMES}
        max_work = 0
        total_weight = 0
        self.per_model_mem: dict[str, dict[str, float]] = {}
        for name, path in om_paths.items():
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing compiled OM model: {path}")
            ws, wts, ret = self.acl.mdl.query_size(path)
            _check_ret(ret, f"query_size({name})")
            max_work = max(max_work, int(ws))
            total_weight += int(wts)
            self.per_model_mem[name] = {
                "work_mb": round(ws / (1024 * 1024), 2),
                "weight_mb": round(wts / (1024 * 1024), 2),
            }

        self.shared_work_size = max_work
        self.shared_work_ptr = self._malloc(max_work, "shared_workspace")
        self.memory_stats = {
            "weights_mb": round(total_weight / (1024 * 1024), 2),
            "shared_workspace_mb": round(max_work / (1024 * 1024), 2),
            "total_npu_mb": round((total_weight + max_work) / (1024 * 1024), 2),
            "models": self.per_model_mem,
        }

        # 2. Load all 7 models sharing shared_work_ptr
        for name, path in om_paths.items():
            self.models[name] = _AclSharedModel(self.acl, path, self.shared_work_ptr, self.shared_work_size)

        # 3. Allocate shared zero-copy IO device buffers
        m0 = self.models["enc_p0"]
        m1 = self.models["enc_p1"]
        m_ctc = self.models[f"enc_p{self.layout['ctc_stage']}"]
        m_boundary = self.models[f"enc_p{self.layout['boundary_stage']}"]
        m5 = self.models["enc_p5"]
        md = self.models["dec_step"]

        # Encoder inputs
        self.buf_mel = self._malloc(m0.in_sizes[0], "mel")
        self.buf_sub1 = self._malloc(m0.in_sizes[1], "sub_mask1")
        self.buf_sub2 = self._malloc(m0.in_sizes[2], "sub_mask2")
        self.buf_sub3 = self._malloc(m0.in_sizes[3], "sub_mask3")
        self.buf_enc_am = self._malloc(m0.in_sizes[4], "enc_attn_mask")
        self.buf_enc_cm = self._malloc(m0.in_sizes[5], "enc_conv_mask")

        # Ping-pong encoder hidden states + alignment taps
        self.buf_h_a = self._malloc(m0.out_sizes[0], "h_a")
        self.buf_h_b = self._malloc(m1.out_sizes[0], "h_b")
        self.buf_h_l8 = self._malloc(m_ctc.out_sizes[1], "h_ctc")
        self.buf_h_l24 = self._malloc(m_boundary.out_sizes[1], "h_boundary")

        # Precomputed decoder cross-KV (output of enc_p5, direct input to dec_step)
        self.buf_cross_k = self._malloc(m5.out_sizes[0], "cross_k")
        self.buf_cross_v = self._malloc(m5.out_sizes[1], "cross_v")

        # Decoder inputs/outputs
        self.buf_tok_emb = self._malloc(md.in_sizes[0], "tok_emb")
        self.buf_cos = self._malloc(md.in_sizes[1], "cos")
        self.buf_sin = self._malloc(md.in_sizes[2], "sin")
        self.buf_self_k = self._malloc(md.in_sizes[3], "self_k_cache")
        self.buf_self_v = self._malloc(md.in_sizes[4], "self_v_cache")
        self.buf_self_am = self._malloc(md.in_sizes[7], "self_attn_mask")
        self.buf_cross_am = self._malloc(md.in_sizes[8], "cross_attn_mask")

        self.buf_logits = self._malloc(md.out_sizes[0], "logits")
        self.buf_new_k = self._malloc(md.out_sizes[1], "new_k")
        self.buf_new_v = self._malloc(md.out_sizes[2], "new_v")
        self.kv_step_bytes = md.out_sizes[1]  # 1 * 8 * 4 * 128 * 2 = 8192 bytes
        self.self_kv_total_bytes = md.in_sizes[3]

        # Bind all 7 models once
        self.models["enc_p0"].bind(
            [self.buf_mel, self.buf_sub1, self.buf_sub2, self.buf_sub3, self.buf_enc_am, self.buf_enc_cm],
            [self.buf_h_a],
        )
        for stage in range(1, 5):
            source = self.buf_h_a if stage % 2 else self.buf_h_b
            target = self.buf_h_b if stage % 2 else self.buf_h_a
            outputs = [target]
            if stage == self.layout["ctc_stage"]:
                outputs.append(self.buf_h_l8)
            if stage == self.layout["boundary_stage"]:
                outputs.append(self.buf_h_l24)
            self.models[f"enc_p{stage}"].bind(
                [source, self.buf_enc_am, self.buf_enc_cm], outputs
            )
        self.models["enc_p5"].bind(
            [self.buf_h_a, self.buf_enc_am, self.buf_enc_cm],
            [self.buf_cross_k, self.buf_cross_v],
        )
        self.models["dec_step"].bind(
            [
                self.buf_tok_emb,
                self.buf_cos,
                self.buf_sin,
                self.buf_self_k,
                self.buf_self_v,
                self.buf_cross_k,
                self.buf_cross_v,
                self.buf_self_am,
                self.buf_cross_am,
            ],
            [self.buf_logits, self.buf_new_k, self.buf_new_v],
        )

        # Auto-detect model IO dtype from ACL descriptor (0=ACL_FLOAT/fp32, 1=ACL_FLOAT16/fp16)
        io_dt_code = 1
        if hasattr(self.acl.mdl, "get_input_data_type"):
            io_dt_code = int(self.acl.mdl.get_input_data_type(m0.desc, 0))
        self.io_dtype = np.float32 if io_dt_code == 0 else np.float16

        # Reusable host buffers for D2H
        self._host_logits = np.empty((1, self.layout["vocab_size"]), dtype=self.io_dtype)
        tap_shape = (1, T_ENC, self.layout["encoder_hidden_size"])
        self._host_h_l8 = np.empty(tap_shape, dtype=self.io_dtype)
        self._host_h_l24 = np.empty(tap_shape, dtype=self.io_dtype)

    def _malloc(self, size: int, name: str) -> int:
        ptr, ret = self.acl.rt.malloc(size, 0)
        _check_ret(ret, f"malloc({name}, {size})")
        self._owned_ptrs.append(ptr)
        return ptr

    def _h2d(self, dst_ptr: int, arr: np.ndarray):
        arr = np.ascontiguousarray(arr)
        ret = self.acl.rt.memcpy(dst_ptr, arr.nbytes, arr.ctypes.data, arr.nbytes, self.ACL_MEMCPY_H2D)
        _check_ret(ret, "memcpy H2D")

    def _d2h(self, dst_arr: np.ndarray, src_ptr: int):
        ret = self.acl.rt.memcpy(dst_arr.ctypes.data, dst_arr.nbytes, src_ptr, dst_arr.nbytes, self.ACL_MEMCPY_D2H)
        _check_ret(ret, "memcpy D2H")

    def run_encoder(self, enc_in, need_taps: bool = False) -> tuple[np.ndarray | None, np.ndarray | None]:
        self._h2d(self.buf_mel, enc_in.mel_padded)
        self._h2d(self.buf_sub1, enc_in.sub_mask1)
        self._h2d(self.buf_sub2, enc_in.sub_mask2)
        self._h2d(self.buf_sub3, enc_in.sub_mask3)
        self._h2d(self.buf_enc_am, enc_in.enc_attn_mask)
        self._h2d(self.buf_enc_cm, enc_in.enc_conv_mask)
        self._h2d(self.buf_cross_am, enc_in.cross_attn_mask)

        for name in ("enc_p0", "enc_p1", "enc_p2", "enc_p3", "enc_p4", "enc_p5"):
            self.models[name].execute()

        # Reset self-KV cache on NPU to zero for new chunk
        _check_ret(
            self.acl.rt.memset(self.buf_self_k, self.self_kv_total_bytes, 0, self.self_kv_total_bytes),
            "memset self_k",
        )
        _check_ret(
            self.acl.rt.memset(self.buf_self_v, self.self_kv_total_bytes, 0, self.self_kv_total_bytes),
            "memset self_v",
        )

        if not need_taps:
            return None, None
        self._d2h(self._host_h_l8, self.buf_h_l8)
        self._d2h(self._host_h_l24, self.buf_h_l24)
        l = enc_in.valid_enc_len
        return self._host_h_l8[0, :l].copy(), self._host_h_l24[0, :l].copy()

    def run_decoder_step(
        self,
        step: int,
        tok_emb: np.ndarray,
        cos: np.ndarray,
        sin: np.ndarray,
        self_attn_mask: np.ndarray,
        return_logits: bool = True,
    ) -> np.ndarray | None:
        self._h2d(self.buf_tok_emb, tok_emb)
        self._h2d(self.buf_cos, cos)
        self._h2d(self.buf_sin, sin)
        self._h2d(self.buf_self_am, self_attn_mask)

        self.models["dec_step"].execute()

        # In-place 8 KB D2D KV-cache update at slot `step` (zero CPU round-trip)
        offset = step * self.kv_step_bytes
        ret = self.acl.rt.memcpy(
            self.buf_self_k + offset,
            self.kv_step_bytes,
            self.buf_new_k,
            self.kv_step_bytes,
            self.ACL_MEMCPY_D2D,
        )
        _check_ret(ret, "memcpy D2D self_k")
        ret = self.acl.rt.memcpy(
            self.buf_self_v + offset,
            self.kv_step_bytes,
            self.buf_new_v,
            self.kv_step_bytes,
            self.ACL_MEMCPY_D2D,
        )
        _check_ret(ret, "memcpy D2D self_v")

        if not return_logits:
            return None
        self._d2h(self._host_logits, self.buf_logits)
        return self._host_logits[0]

    def close(self):
        if self._closed:
            return
        self._closed = True
        # 1. Unload all models FIRST (while shared_work_ptr & IO buffers are still alive)
        for m in self.models.values():
            m.close()
        self.models.clear()
        # 2. Free shared workspace and IO device buffers
        for ptr in reversed(self._owned_ptrs):
            self.acl.rt.free(ptr)
        self._owned_ptrs.clear()
        # 3. Destroy context & reset device
        if self.context is not None:
            self.acl.rt.destroy_context(self.context)
            self.context = None
        self.acl.rt.reset_device(self.device_id)
        if self._did_init:
            self.acl.finalize()


# ---------------------------------------------------------------------------
# Local ONNX Runtime backend (for x86_64 verification without NPU)
# ---------------------------------------------------------------------------

class _OnnxBackend:
    """Runs the exact same 7 ONNX graphs on CPU via onnxruntime."""

    def __init__(self, onnx_dir: str, num_threads: int = 8, layout: dict | None = None):
        import onnxruntime as ort

        self.layout = layout or _runtime_layout(os.path.dirname(onnx_dir))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sessions = {}
        for name in _AclBackend.MODEL_NAMES:
            p = os.path.join(onnx_dir, f"{name}.onnx")
            self.sessions[name] = ort.InferenceSession(p, sess_options=opts, providers=["CPUExecutionProvider"])
        cache_shape = (MAX_DEC_LEN, self.layout["decoder_layers"], self.layout["decoder_kv_heads"], self.layout["decoder_head_dim"])
        self.self_k = np.zeros(cache_shape, dtype=np.float32)
        self.self_v = np.zeros(cache_shape, dtype=np.float32)
        self.cross_k = None
        self.cross_v = None
        self.cross_am = None
        self.memory_stats = {"backend": "onnxruntime-cpu"}

    def run_encoder(self, enc_in, need_taps: bool = False):
        f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
        am = f32(enc_in.enc_attn_mask)
        cm = f32(enc_in.enc_conv_mask)
        (h,) = self.sessions["enc_p0"].run(
            None,
            {
                "mel": f32(enc_in.mel_padded),
                "sub_mask1": f32(enc_in.sub_mask1),
                "sub_mask2": f32(enc_in.sub_mask2),
                "sub_mask3": f32(enc_in.sub_mask3),
                "enc_attn_mask": am,
                "enc_conv_mask": cm,
            },
        )
        taps = {}
        for stage in range(1, 5):
            outputs = self.sessions[f"enc_p{stage}"].run(
                None, {"h_in": h, "enc_attn_mask": am, "enc_conv_mask": cm}
            )
            h = outputs[0]
            if stage in (self.layout["ctc_stage"], self.layout["boundary_stage"]):
                taps[stage] = outputs[1]
        h_l8 = taps[self.layout["ctc_stage"]]
        h_l24 = taps[self.layout["boundary_stage"]]
        self.cross_k, self.cross_v = self.sessions["enc_p5"].run(
            None, {"h_in": h, "enc_attn_mask": am, "enc_conv_mask": cm}
        )
        self.cross_am = f32(enc_in.cross_attn_mask)
        self.self_k.fill(0.0)
        self.self_v.fill(0.0)
        if not need_taps:
            return None, None
        l = enc_in.valid_enc_len
        return h_l8[0, :l].copy(), h_l24[0, :l].copy()

    def run_decoder_step(
        self,
        step: int,
        tok_emb: np.ndarray,
        cos: np.ndarray,
        sin: np.ndarray,
        self_attn_mask: np.ndarray,
        return_logits: bool = True,
    ):
        logits, new_k, new_v = self.sessions["dec_step"].run(
            None,
            {
                "token_emb": tok_emb.astype(np.float32),
                "cos": cos.astype(np.float32),
                "sin": sin.astype(np.float32),
                "self_k_cache": self.self_k,
                "self_v_cache": self.self_v,
                "cross_k": self.cross_k,
                "cross_v": self.cross_v,
                "self_attn_mask": self_attn_mask.astype(np.float32),
                "cross_attn_mask": self.cross_am,
            },
        )
        self.self_k[step] = new_k[0]
        self.self_v[step] = new_v[0]
        return logits[0] if return_logits else None

    def close(self):
        self.sessions.clear()


# ---------------------------------------------------------------------------
# High-level Cohere Transcribe 2 ASR Engine
# ---------------------------------------------------------------------------

class CohereTranscribeAscend:
    """High-level ASR + optional native timestamp engine for Cohere Transcribe 2."""

    def __init__(
        self,
        model_home: str,
        backend: str = "acl",
        device_id: int = 0,
        acl_module=None,
        load_alignment_head: bool = True,
    ):
        self.model_home = model_home
        self.backend_name = backend
        self.layout = _runtime_layout(model_home)
        self.tokenizer = CohereTokenizer(model_home)

        emb_path = os.path.join(model_home, "embed_tokens_fp16.npy")
        self.embed_table = np.load(emb_path, mmap_mode="r")  # [16384, 1024] fp16

        self.align_head: NativeAlignmentHeadNumPy | None = None
        ah_path = os.path.join(model_home, "alignment_head.npz")
        if load_alignment_head and os.path.exists(ah_path):
            self.align_head = NativeAlignmentHeadNumPy(ah_path)

        t0 = time.time()
        if backend == "acl":
            om_dir = os.path.join(model_home, "om")
            self.backend = _AclBackend(om_dir, device_id=device_id, acl_module=acl_module, layout=self.layout)
            self._dtype = self.backend.io_dtype
        elif backend == "onnx":
            onnx_dir = os.path.join(model_home, "onnx")
            self.backend = _OnnxBackend(onnx_dir, layout=self.layout)
            self._dtype = np.float32
        else:
            raise ValueError(f"Unknown backend: {backend!r}")
        self.load_seconds = round(time.time() - t0, 3)

        self.cos_table, self.sin_table = build_decoder_rope_tables(
            MAX_DEC_LEN, self.layout["decoder_head_dim"], self.layout["decoder_rope_theta"], dtype=self._dtype
        )
        # Prebuild self_attn_mask table for all steps [MAX_DEC_LEN, 1, 1, MAX_DEC_LEN + 1]
        self.self_masks = np.full((MAX_DEC_LEN, 1, 1, MAX_DEC_LEN + 1), -10000.0, dtype=self._dtype)
        for s in range(MAX_DEC_LEN):
            if s > 0:
                self.self_masks[s, 0, 0, :s] = 0.0
            self.self_masks[s, 0, 0, MAX_DEC_LEN] = 0.0

    def transcribe_chunk(
        self,
        waveform: np.ndarray,
        language: str | None = None,
        transcript_mode: str = "verbatim",
        max_new_tokens: int = 448,
        timestamps: bool = False,
        use_boundary_head: bool = True,
        time_offset: float = 0.0,
        dither: float = DEFAULT_DITHER,
        silence_peak_threshold: float = 1e-6,
        repetition_guard: bool = True,
    ) -> dict[str, Any]:
        wav = np.asarray(waveform, dtype=np.float32)
        audio_s = len(wav) / SAMPLE_RATE
        if wav.size == 0 or (
            silence_peak_threshold > 0.0
            and float(np.max(np.abs(wav))) < silence_peak_threshold
        ):
            return {
                "text": "",
                "token_ids": [],
                "words": [],
                "start": round(time_offset, 3),
                "end": round(time_offset + audio_s, 3),
                "stats": {
                    "audio_s": round(audio_s, 3),
                    "pre_s": 0.0,
                    "enc_s": 0.0,
                    "dec_s": 0.0,
                    "align_s": 0.0,
                    "n_tokens": 0,
                    "ms_per_tok": 0.0,
                    "silence_skipped": True,
                    "loop_detected": False,
                },
            }

        t_pre0 = time.time()
        enc_in = build_static_encoder_inputs(wav, dither=dither, dtype=self._dtype)
        t_pre = time.time() - t_pre0

        t_enc0 = time.time()
        h_l8, h_l24 = self.backend.run_encoder(enc_in, need_taps=timestamps)
        t_enc = time.time() - t_enc0

        prompt_ids = self.tokenizer.build_prompt_ids(language=language, transcript_mode=transcript_mode)
        eos_id = self.tokenizer.eos_token_id
        max_steps = min(MAX_DEC_LEN, len(prompt_ids) + max_new_tokens)

        t_dec0 = time.time()
        gen_tokens: list[int] = []
        step = 0
        logits = None
        # Feed prompt tokens one by one
        for i, tid in enumerate(prompt_ids):
            emb = np.ascontiguousarray(self.embed_table[tid].reshape(1, 1, -1), dtype=self._dtype)
            is_last_prompt = (i == len(prompt_ids) - 1)
            logits = self.backend.run_decoder_step(
                step,
                emb,
                self.cos_table[step : step + 1],
                self.sin_table[step : step + 1],
                self.self_masks[step : step + 1],
                return_logits=is_last_prompt,
            )
            step += 1

        # Autoregressive greedy decode
        n_gen = 0
        loop_detected = False
        while step < max_steps:
            next_id = int(np.argmax(logits))
            gen_tokens.append(next_id)
            n_gen += 1
            if next_id == eos_id:
                break
            if repetition_guard:
                hit = detect_repetition_loop(gen_tokens)
                if hit is not None:
                    loop_detected = True
                    gen_tokens = trim_repetition_loop(gen_tokens, hit[0], hit[1])
                    break
            emb = np.ascontiguousarray(self.embed_table[next_id].reshape(1, 1, -1), dtype=self._dtype)
            logits = self.backend.run_decoder_step(
                step,
                emb,
                self.cos_table[step : step + 1],
                self.sin_table[step : step + 1],
                self.self_masks[step : step + 1],
                return_logits=True,
            )
            step += 1
        t_dec = time.time() - t_dec0

        generated = list(prompt_ids) + gen_tokens
        text = self.tokenizer.decode(generated, skip_special_tokens=True)

        t_aln0 = time.time()
        words: list[dict] = []
        if timestamps and text and self.align_head is not None and h_l8 is not None:
            words = self.align_head.align_chunk(
                text=text,
                language=language,
                tokenizer=self.tokenizer,
                h_l8=h_l8,
                valid_mel_len=enc_in.valid_mel_len,
                h_l24=h_l24 if use_boundary_head else None,
                mel_valid=enc_in.mel_fp32_valid if use_boundary_head else None,
                use_boundary_head=use_boundary_head,
                time_offset=time_offset,
            )
        t_aln = time.time() - t_aln0

        return {
            "text": text,
            "token_ids": generated,
            "words": words,
            "start": round(time_offset, 3),
            "end": round(time_offset + audio_s, 3),
            "stats": {
                "audio_s": round(audio_s, 3),
                "pre_s": round(t_pre, 4),
                "enc_s": round(t_enc, 4),
                "dec_s": round(t_dec, 4),
                "align_s": round(t_aln, 4),
                "n_tokens": n_gen,
                "ms_per_tok": round(1000.0 * t_dec / max(1, n_gen + len(prompt_ids)), 2),
                "silence_skipped": False,
                "loop_detected": loop_detected,
            },
        }

    def transcribe(
        self,
        audio: str | np.ndarray,
        language: str | None = None,
        transcript_mode: str = "verbatim",
        max_new_tokens: int = 448,
        timestamps: bool = False,
        use_boundary_head: bool = True,
        max_chunk_s: float = 20.0,
        dither: float = DEFAULT_DITHER,
        silence_peak_threshold: float = 1e-6,
        repetition_guard: bool = True,
    ) -> dict[str, Any]:
        wav = load_audio_16k_mono(audio) if isinstance(audio, str) else np.asarray(audio, dtype=np.float32)
        total_audio_s = len(wav) / SAMPLE_RATE
        clip_s = max(2.0, min(float(max_chunk_s), 35.0))
        search_s = min(5.0, clip_s * 0.25)
        chunks = split_audio_chunks_energy(wav, max_audio_clip_s=clip_s, overlap_chunk_second=search_s)

        t0 = time.time()
        chunk_results = []
        all_words = []
        for chunk_wav, offset_s in chunks:
            res = self.transcribe_chunk(
                chunk_wav,
                language=language,
                transcript_mode=transcript_mode,
                max_new_tokens=max_new_tokens,
                timestamps=timestamps,
                use_boundary_head=use_boundary_head,
                time_offset=offset_s,
                dither=dither,
                silence_peak_threshold=silence_peak_threshold,
                repetition_guard=repetition_guard,
            )
            chunk_results.append(res)
            all_words.extend(res["words"])
        total_s = time.time() - t0

        texts = [c["text"].strip() for c in chunk_results if c["text"].strip()]
        no_space = language in NO_SPACE_LANGS or (
            language is None and is_cjk_or_kana_script("".join(texts))
        )
        full_text = ("" if no_space else " ").join(texts)

        enc_s = sum(c["stats"]["enc_s"] for c in chunk_results)
        dec_s = sum(c["stats"]["dec_s"] for c in chunk_results)
        aln_s = sum(c["stats"]["align_s"] for c in chunk_results)
        n_toks = sum(c["stats"]["n_tokens"] for c in chunk_results)

        return {
            "text": full_text,
            "language": language,
            "transcript_mode": transcript_mode,
            "chunks": chunk_results,
            "words": all_words,
            "stats": {
                "audio_s": round(total_audio_s, 3),
                "total_s": round(total_s, 3),
                "rtf": round(total_s / max(total_audio_s, 1e-6), 4),
                "speed_x": round(total_audio_s / max(total_s, 1e-6), 2),
                "enc_s": round(enc_s, 3),
                "dec_s": round(dec_s, 3),
                "align_s": round(aln_s, 3),
                "n_chunks": len(chunks),
                "n_tokens": n_toks,
            },
        }

    def close(self):
        self.backend.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def main():
    ap = argparse.ArgumentParser(description="Cohere Transcribe 2 (Ascend 310B1 / ONNX) CLI")
    ap.add_argument("audio", help="Path to audio/video file")
    ap.add_argument("--model-home", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--backend", choices=["acl", "onnx"], default="acl")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--language", default=None, help="Language code (zh, ja, en, ...) or omit for auto")
    ap.add_argument("--mode", choices=["verbatim", "clean"], default="verbatim")
    ap.add_argument("--max-chunk-s", type=float, default=20.0, help="Max chunk duration in seconds (<=35; 15-20s improves CJK punctuation)")
    ap.add_argument("--dither", type=float, default=DEFAULT_DITHER, help="Deterministic waveform dither std (default 1e-5 matching official config; 0 disables)")
    ap.add_argument("--no-repetition-guard", action="store_true", help="Disable autoregressive repetition-loop early stop and trimming")
    ap.add_argument("--timestamps", action="store_true", help="Compute native 10ms/80ms word timestamps")
    ap.add_argument("--ctc-only", action="store_true", help="Use 80ms CTC timestamps only (skip 10ms boundary head)")
    ap.add_argument("--json-out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    with CohereTranscribeAscend(
        args.model_home,
        backend=args.backend,
        device_id=args.device_id,
        load_alignment_head=args.timestamps,
    ) as engine:
        res = engine.transcribe(
            args.audio,
            language=args.language,
            transcript_mode=args.mode,
            timestamps=args.timestamps,
            use_boundary_head=not args.ctc_only,
            max_chunk_s=args.max_chunk_s,
            dither=args.dither,
            repetition_guard=not args.no_repetition_guard,
        )
        print(f"Load: {engine.load_seconds:.2f}s | Mem: {engine.backend.memory_stats}")
        print(f"Stats: {res['stats']}")
        print(f"Text: {res['text']}")
        if args.timestamps and res["words"]:
            print(f"Words ({len(res['words'])}): {res['words'][:8]} ...")
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
