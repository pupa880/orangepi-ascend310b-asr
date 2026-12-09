"""Local end-to-end verification for Cohere Transcribe 2 ONNX graphs, native alignment head,
and mock pyacl shared-workspace / D2D KV-cache lifecycle.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import soundfile as sf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from acl_cohere import (
    CohereTranscribeAscend,
    _AclBackend,
    detect_repetition_loop,
    trim_repetition_loop,
)
from cohere_preprocess import MAX_DEC_LEN, T_ENC, build_static_encoder_inputs


MODEL_HOME = os.environ.get("COHERE_MODEL_HOME", SCRIPT_DIR)
WEIGHTS_DIR = os.environ.get("COHERE_WEIGHTS_DIR", os.path.join(MODEL_HOME, "weights/cohere-transcribe-2.0"))
REF_PATH = os.path.join(MODEL_HOME, "ref_pytorch.json")


def verify_onnx_vs_pytorch():
    print("=== 1. Verifying 7-stage ONNX pipeline vs PyTorch FP32 reference ===")
    refs = json.load(open(REF_PATH, encoding="utf-8"))

    with CohereTranscribeAscend(MODEL_HOME, backend="onnx", load_alignment_head=True) as engine:
        for lang in ("en", "ja", "zh"):
            wav_path = os.path.join(WEIGHTS_DIR, "tests/audio", refs[lang]["file"])
            res = engine.transcribe(
                wav_path, language=lang, transcript_mode="verbatim", timestamps=True, max_chunk_s=35.0, dither=0.0
            )
            chunk0 = res["chunks"][0]
            tok_exact = chunk0["token_ids"] == refs[lang]["token_ids"]
            txt_exact = res["text"] == refs[lang]["text"]
            words = res["words"]
            # Check strict monotonicity of timestamps
            mono = all(
                words[i]["start"] <= words[i]["end"]
                and (i == 0 or words[i - 1]["end"] <= words[i]["start"] + 1e-6)
                for i in range(len(words))
            )
            print(
                f"[{lang}] tok_exact={tok_exact} txt_exact={txt_exact} "
                f"words={len(words)} mono={mono} stats={res['stats']}"
            )
            if not txt_exact:
                print(f"  REF: {refs[lang]['text']}")
                print(f"  ONX: {res['text']}")
            if words:
                print(f"  sample words: {words[:4]} ... {words[-2:]}")
            assert tok_exact, f"[{lang}] Token IDs diverged from PyTorch FP32!"
            assert txt_exact, f"[{lang}] Text diverged from PyTorch FP32!"
            assert len(words) > 0 and mono, f"[{lang}] Invalid timestamps!"
    print("PASS: 100% token-exact match + monotonic native 10ms timestamps across EN/JA/ZH!\n")


def verify_mock_acl_lifecycle():
    print("=== 2. Verifying _AclBackend shared-workspace, D2D KV offsets & zero-leak lifecycle ===")
    allocs: dict[int, int] = {}
    freed: set[int] = set()
    loaded_models: dict[int, tuple[int, int]] = {}  # mid -> (work_ptr, weight_ptr)
    next_ptr = [0x10000000]
    next_mid = [1]
    memcpy_log: list[tuple[int, int, int, int]] = []  # (dst, src, nbytes, kind)

    # Fake om file sizes (just create temp dummy paths or mock query_size)
    model_specs = {
        "enc_p0": (600 * 1024**2, 650 * 1024**2, [3504*128*2, 1752*2, 876*2, 438*2, 438*438*2, 438*2], [438*1280*2]),
        "enc_p1": (580 * 1024**2, 640 * 1024**2, [438*1280*2, 438*438*2, 438*2], [438*1280*2, 438*1280*2]),
        "enc_p2": (580 * 1024**2, 640 * 1024**2, [438*1280*2, 438*438*2, 438*2], [438*1280*2]),
        "enc_p3": (580 * 1024**2, 640 * 1024**2, [438*1280*2, 438*438*2, 438*2], [438*1280*2, 438*1280*2]),
        "enc_p4": (580 * 1024**2, 640 * 1024**2, [438*1280*2, 438*438*2, 438*2], [438*1280*2]),
        "enc_p5": (620 * 1024**2, 680 * 1024**2, [438*1280*2, 438*438*2, 438*2], [8*8*438*128*2, 8*8*438*128*2]),
        "dec_step": (
            200 * 1024**2,
            270 * 1024**2,
            [1024*2, 128*2, 128*2, 512*8*4*128*2, 512*8*4*128*2, 8*8*438*128*2, 8*8*438*128*2, 513*2, 438*2],
            [16384*2, 8*4*128*2, 8*4*128*2],
        ),
    }

    def _name_from_path(p: str) -> str:
        return os.path.splitext(os.path.basename(p))[0]

    def rt_malloc(sz, policy):
        ptr = next_ptr[0]
        next_ptr[0] += ((sz + 4095) // 4096) * 4096
        allocs[ptr] = sz
        return ptr, 0

    def rt_free(ptr):
        assert ptr in allocs and ptr not in freed, f"Double/invalid free {hex(ptr)}"
        # Ensure no still-loaded model references this ptr!
        for mid, (wp, wtp) in loaded_models.items():
            assert ptr != wp and ptr != wtp, f"Freed {hex(ptr)} while model {mid} still loaded!"
        freed.add(ptr)
        return 0

    def rt_memcpy(dst, dst_sz, src, count, kind):
        memcpy_log.append((dst, src, count, kind))
        return 0

    def mdl_query_size(path):
        ws, wts, _, _ = model_specs[_name_from_path(path)]
        return ws, wts, 0

    def mdl_load_from_file_with_mem(path, work_ptr, work_sz, weight_ptr, weight_sz):
        mid = next_mid[0]
        next_mid[0] += 1
        loaded_models[mid] = (work_ptr, weight_ptr)
        return mid, 0

    def mdl_unload(mid):
        assert mid in loaded_models
        del loaded_models[mid]
        return 0

    descs = {}
    def mdl_create_desc():
        d = {"in": [], "out": []}
        descs[id(d)] = d
        return d

    def mdl_get_desc(desc, mid):
        # map mid 1..7 to MODEL_NAMES order
        name = _AclBackend.MODEL_NAMES[mid - 1]
        _, _, ins, outs = model_specs[name]
        desc["in"] = ins
        desc["out"] = outs
        return 0

    fake_acl = SimpleNamespace(
        init=lambda: 0,
        finalize=lambda: 0,
        create_data_buffer=lambda ptr, sz: (ptr, sz),
        destroy_data_buffer=lambda db: 0,
        rt=SimpleNamespace(
            set_device=lambda d: 0,
            reset_device=lambda d: 0,
            create_context=lambda d: ("ctx", 0),
            destroy_context=lambda c: 0,
            malloc=rt_malloc,
            free=rt_free,
            memcpy=rt_memcpy,
            memset=lambda ptr, max_sz, val, cnt: 0,
        ),
        mdl=SimpleNamespace(
            query_size=mdl_query_size,
            load_from_file_with_mem=mdl_load_from_file_with_mem,
            unload=mdl_unload,
            create_desc=mdl_create_desc,
            get_desc=mdl_get_desc,
            destroy_desc=lambda d: 0,
            get_num_inputs=lambda d: len(d["in"]),
            get_num_outputs=lambda d: len(d["out"]),
            get_input_size_by_index=lambda d, i: d["in"][i],
            get_output_size_by_index=lambda d, i: d["out"][i],
            create_dataset=lambda: [],
            add_dataset_buffer=lambda ds, db: (ds.append(db) or db, 0),
            destroy_dataset=lambda ds: 0,
            execute=lambda mid, inp, out: 0,
        ),
    )

    tmp_om_dir = "/tmp/mock_cohere_om"
    os.makedirs(tmp_om_dir, exist_ok=True)
    for n in _AclBackend.MODEL_NAMES:
        open(os.path.join(tmp_om_dir, f"{n}.om"), "wb").close()

    backend = _AclBackend(tmp_om_dir, device_id=0, acl_module=fake_acl)
    assert backend.shared_work_size == 620 * 1024**2
    # Exercise encoder + 3 decoder steps and check D2D KV offsets!
    enc_in = build_static_encoder_inputs(np.zeros(16000, dtype=np.float32), dtype=np.float16)
    backend.run_encoder(enc_in, need_taps=True)
    for step in range(3):
        backend.run_decoder_step(
            step,
            np.zeros((1, 1, 1024), dtype=np.float16),
            np.ones((1, 1, 1, 128), dtype=np.float16),
            np.zeros((1, 1, 1, 128), dtype=np.float16),
            np.zeros((1, 1, 1, MAX_DEC_LEN + 1), dtype=np.float16),
            return_logits=(step == 2),
        )
    d2d = [x for x in memcpy_log if x[3] == _AclBackend.ACL_MEMCPY_D2D]
    assert len(d2d) == 6  # 2 per step x 3 steps
    for step in range(3):
        dst_k, src_k, cnt_k, _ = d2d[2 * step]
        dst_v, src_v, cnt_v, _ = d2d[2 * step + 1]
        assert cnt_k == 8192 and cnt_v == 8192
        assert dst_k == backend.buf_self_k + step * 8192
        assert dst_v == backend.buf_self_v + step * 8192

    backend.close()
    assert len(loaded_models) == 0
    assert len(allocs) == len(freed), f"Leak detected: allocs={len(allocs)} != freed={len(freed)}"
    print(f"PASS: mock ACL shared-workspace ({backend.memory_stats['total_npu_mb']:.1f} MB), D2D KV offsets exact, {len(allocs)} allocs == {len(freed)} frees!")


def verify_repetition_guard():
    print("=== 3. Verifying repetition-loop safety valve & trimmer ===")
    # Normal text should not trigger
    assert detect_repetition_loop(list(range(1, 80))) is None
    # Genuine repeated speech (up to 10 copies of a 3-4 token phrase, or 7 of a 5-token clause) should not trigger
    assert detect_repetition_loop([10, 20, 30] * 10) is None
    assert detect_repetition_loop([10, 20, 30, 40] * 10) is None
    assert detect_repetition_loop([10, 20, 30, 40, 50] * 7) is None
    # Whole-chunk runaway periodic loop should discard everything
    whole = [1] + [10, 20, 30, 40] * 16
    hit = detect_repetition_loop(whole)
    assert hit == (1, 4), f"unexpected hit={hit}"
    assert trim_repetition_loop(whole, *hit) == []
    # Tail runaway loop with phase shift should preserve prefix + 1 clean aligned copy
    tail = [100, 101, 102, 103] + [50, 51] * 24 + [50]
    hit2 = detect_repetition_loop(tail)
    assert hit2 == (4, 2), f"unexpected hit2={hit2}"
    assert trim_repetition_loop(tail, *hit2) == [100, 101, 102, 103, 50, 51]
    # Drifting non-periodic low-diversity loop (<= 5 unique tokens over 80 tokens)
    drift_pattern = [
        7, 8, 9, 7, 8, 9, 7, 8, 7, 9, 8, 7, 7, 8, 9, 8,
        7, 9, 7, 8, 8, 9, 7, 8, 9, 7, 7, 8, 9, 7, 8, 7,
        9, 8, 7, 8, 9, 7, 8, 9, 8, 7, 7, 8, 9, 7, 9, 8,
        8, 7, 9, 7, 8, 7, 9, 8, 9, 7, 8, 7, 8, 9, 7, 8,
        7, 9, 8, 8, 7, 9, 7, 8, 9, 8, 7, 9, 7, 7, 8, 9,
    ]
    drift = [200, 201, 202, 203] + drift_pattern
    hit3 = detect_repetition_loop(drift)
    assert hit3 == (4, 0), f"unexpected hit3={hit3}"
    assert trim_repetition_loop(drift, *hit3) == [200, 201, 202, 203]
    print("PASS: repetition-loop safety valve & trimmer passed all edge cases!\n")


if __name__ == "__main__":
    verify_repetition_guard()
    verify_mock_acl_lifecycle()
    verify_onnx_vs_pytorch()
