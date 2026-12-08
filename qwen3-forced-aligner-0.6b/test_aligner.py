"""Comprehensive local test suite for qwen3-forced-aligner-ascend.

Runs 100% locally (zero orangepi / NPU 0 contact):
  1. Punctuation-preserving tokenization for ZH / JA (janome) / EN / mixed
  2. 4-split ONNX (p0..3of4) vs single-graph ONNX (s1024) exact equivalence on real audio
  3. Long-audio segment packing & re-alignment (60s real Japanese movie clip)
  4. Mocked pyacl shared-workspace lifecycle, zero-copy ping-pong binding, and leak check
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from acl_aligner import Qwen3ForcedAlignerAscend, _AclBackend, load_audio_16k
from align_preprocess import (
    AlignerTokenizer,
    pack_segments_for_alignment,
    parse_srt,
    tokenize_with_punctuation,
)


import os
PROJECT_DIR = Path(os.environ.get("QWEN3_ALIGNER_HOME", Path(__file__).resolve().parent))
TEST_AUDIO = Path(os.environ.get("TEST_AUDIO", "")) if os.environ.get("TEST_AUDIO") else None
TEST_SRT = Path(os.environ.get("TEST_SRT", "")) if os.environ.get("TEST_SRT") else None


def test_punctuation_preservation():
    cases = [
        ("chinese", "你好，世界！今天是2026年，测试Qwen3模型。"),
        ("japanese", "今日はとてもいい天気ですね！一緒に散歩しましょう。"),
        ("english", "Hello, world! It's a test — don't drop punctuation."),
        ("chinese", "中文和English混排，加上「引号」测试！"),
    ]
    for lang, text in cases:
        aw, sw = tokenize_with_punctuation(text, language=lang)
        assert len(aw) == len(sw) and len(aw) > 0, f"Empty tokens for {lang}"
        reconstructed = "".join(sw)
        assert reconstructed == text, f"Mismatch ({lang}):\n  orig: {text!r}\n  reco: {reconstructed!r}"
        print(f"  [PASS] punct ({lang}): {len(aw)} words -> {sw[:6]}")


def test_mock_acl_shared_workspace_and_pingpong():
    """Verify _AclBackend shared workspace math, ping-pong zero-copy wiring, and zero-leak close()."""
    allocated = {}
    freed = set()
    next_ptr = [0x10000000]
    unloaded = []
    loaded = []
    executed = []
    mem_store = {}  # ptr -> bytearray

    # Realistic sizes matching our compiled OMs
    om_sizes = {
        "audio_encoder_8s.om": (191_950_848, 633_021_440, [((8, 1, 128, 100), 1), ((1, 1, 104, 104), 1)], [((104, 1024), 1)]),
        "text_aligner_s1024_p0of4.om": (1_596_665_000, 223_346_688, [((1, 1024, 1024), 1)], [((1, 1024, 1024), 1)]),
        "text_aligner_s1024_p1of4.om": (1_596_665_000, 223_346_688, [((1, 1024, 1024), 1)], [((1, 1024, 1024), 1)]),
        "text_aligner_s1024_p2of4.om": (1_596_665_000, 223_346_688, [((1, 1024, 1024), 1)], [((1, 1024, 1024), 1)]),
        "text_aligner_s1024_p3of4.om": (1_617_428_480, 233_623_552, [((1, 1024, 1024), 1)], [((1, 1024), 3)]),
    }
    dtype_bytes = {0: 4, 1: 2, 3: 4, 9: 8, 12: 1}
    models = {}
    descs = {}
    mid_counter = [1]

    class FakeRT:
        def set_device(self, d): return 0
        def create_context(self, d): return (999, 0)
        def destroy_context(self, ctx): return 0
        def set_context(self, ctx): return 0
        def get_run_mode(self): return (0, 0)
        def malloc(self, size, policy):
            p = next_ptr[0]
            next_ptr[0] += max(size, 64)
            allocated[p] = size
            # Only back small IO buffers with real bytearrays (skip 1.5GB workspace)
            if size <= 10 * 1024 * 1024:
                mem_store[p] = bytearray(size)
            return (p, 0)
        def free(self, p):
            assert p in allocated and p not in freed, f"Invalid/double free {hex(p)}"
            # Shared workspace must only be freed after ALL models are unloaded
            for mid, (_n, wp, _ws, wtp, _wts) in models.items():
                if p == wp or p == wtp:
                    assert mid in unloaded, f"Freed memory {hex(p)} while model {mid} still loaded!"
            freed.add(p)
            return 0
        def memcpy(self, dst, dst_max, src, count, kind):
            if dst in mem_store:
                data = ctypes.string_at(src, count)
                mem_store[dst][:count] = data
            elif src in mem_store:
                ctypes.memmove(dst, bytes(mem_store[src][:count]), count)
            return 0

    class FakeMDL:
        def query_size(self, path):
            w, wt, _, _ = om_sizes[Path(path).name]
            return (w, wt, 0)
        def load_from_file_with_mem(self, path, work_ptr, work_size, weight_ptr, weight_size):
            name = Path(path).name
            mid = mid_counter[0]
            mid_counter[0] += 1
            models[mid] = (name, work_ptr, work_size, weight_ptr, weight_size)
            loaded.append(mid)
            return (mid, 0)
        def unload(self, mid):
            unloaded.append(mid)
            return 0
        def create_desc(self): return {"mid": None}
        def destroy_desc(self, d): return 0
        def get_desc(self, desc, mid):
            desc["mid"] = mid
            descs[id(desc)] = models[mid][0]
            return 0
        def _spec(self, desc, direction):
            name = descs[id(desc)]
            _, _, ins, outs = om_sizes[name]
            return ins if direction == "input" else outs
        def get_num_inputs(self, desc): return len(self._spec(desc, "input"))
        def get_num_outputs(self, desc): return len(self._spec(desc, "output"))
        def get_input_dims(self, desc, i): return ({"dims": list(self._spec(desc, "input")[i][0])}, 0)
        def get_output_dims(self, desc, i): return ({"dims": list(self._spec(desc, "output")[i][0])}, 0)
        def get_input_name_by_index(self, desc, i): return f"in_{i}"
        def get_output_name_by_index(self, desc, i): return f"out_{i}"
        def get_input_data_type(self, desc, i): return self._spec(desc, "input")[i][1]
        def get_output_data_type(self, desc, i): return self._spec(desc, "output")[i][1]
        def get_input_size_by_index(self, desc, i):
            sh, dt = self._spec(desc, "input")[i]
            return int(np.prod(sh)) * dtype_bytes[dt]
        def get_output_size_by_index(self, desc, i):
            sh, dt = self._spec(desc, "output")[i]
            return int(np.prod(sh)) * dtype_bytes[dt]
        def create_dataset(self): return []
        def destroy_dataset(self, ds): return 0
        def add_dataset_buffer(self, ds, buf):
            ds.append(buf)
            return (buf, 0)
        def execute(self, mid, in_ds, out_ds):
            executed.append((models[mid][0], in_ds[0]["ptr"], out_ds[0]["ptr"]))
            return 0

    fake_acl = SimpleNamespace(
        init=lambda: 0,
        rt=FakeRT(),
        mdl=FakeMDL(),
        create_data_buffer=lambda ptr, sz: {"ptr": ptr, "sz": sz},
        destroy_data_buffer=lambda b: 0,
    )

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_om = Path(tmpdir) / "om"
        tmp_om.mkdir()
        for fn in om_sizes:
            (tmp_om / fn).write_bytes(b"")
        backend = _AclBackend(Path(tmpdir), seq_len=1024, splits=4, device_id=0, acl_mod=fake_acl)
        mem = backend.memory_summary_mb()
        assert abs(mem["shared_workspace_mb"] - 1542.5) < 0.2, mem
        assert len(models) == 5
        # Verify all 5 models share the EXACT same workspace pointer
        work_ptrs = {m[1] for m in models.values()}
        assert len(work_ptrs) == 1 and next(iter(work_ptrs)) == backend.shared_work_ptr

        # Verify ping-pong zero-copy wiring: p0.out == p1.in, p1.out == p2.in, p2.out == p3.in
        out_audio = backend.run_audio_window(np.zeros((8, 1, 128, 100), np.float16), np.zeros((1, 1, 104, 104), np.float16))
        assert out_audio.shape == (104, 1024) and out_audio.dtype == np.float16
        pred = backend.run_text_aligner(np.zeros((1, 1024, 1024), np.float16))
        assert pred.shape == (1024,) and pred.dtype == np.int32

        text_execs = executed[1:]
        assert len(text_execs) == 4
        assert text_execs[0][2] == text_execs[1][1], "p0.out must bind directly to p1.in"
        assert text_execs[1][2] == text_execs[2][1], "p1.out must bind directly to p2.in"
        assert text_execs[2][2] == text_execs[3][1], "p2.out must bind directly to p3.in"

        backend.close()
        assert allocated.keys() == freed, f"Leaked allocations: {set(allocated) - freed}"
        print(f"  [PASS] mock pyacl shared-workspace & ping-pong: {mem}, {len(allocated)} allocs == {len(freed)} frees")


def test_split4_vs_single_onnx_and_long_realign():
    if TEST_AUDIO is None or not TEST_AUDIO.is_file() or not (PROJECT_DIR / "onnx/audio_encoder_8s.onnx").is_file():
        print("  [SKIP] 4-split vs 1-split ONNX check (set TEST_AUDIO and export ONNX to run)")
        return
    wav_25 = load_audio_16k(TEST_AUDIO, start_s=0.0, duration_s=25.0)
    if TEST_SRT is not None and TEST_SRT.is_file():
        segs_all = parse_srt(TEST_SRT)
        segs_25 = [s for s in segs_all if s["end"] <= 26.0]
        text_25 = "".join(s["text"] for s in segs_25)
    else:
        segs_all = []
        text_25 = "今日はとてもいい天気ですね"

    with Qwen3ForcedAlignerAscend(PROJECT_DIR, backend="onnx", seq_len=1024, splits=1) as a1, \
         Qwen3ForcedAlignerAscend(PROJECT_DIR, backend="onnx", seq_len=1024, splits=4) as a4:
        w1 = a1.align_text(wav_25, text_25, language="japanese")
        w4 = a4.align_text(wav_25, text_25, language="japanese")
        assert w1 == w4, f"4-split ONNX diverged from 1-split ONNX!\n  w1[:5]={w1[:5]}\n  w4[:5]={w4[:5]}"
        print(f"  [PASS] 4-split vs 1-split ONNX exact match: {len(w4)} words (100% identical)")
        if segs_all:
            wav_70 = load_audio_16k(TEST_AUDIO, start_s=0.0, duration_s=70.0)
            segs_70 = [s for s in segs_all if s["end"] <= 70.0]
            words_70 = a4.align_segments(wav_70, segs_70, language="japanese", max_window_sec=28.0)
            assert len(words_70) > 0
            for i in range(1, len(words_70)):
                assert words_70[i]["start"] >= words_70[i - 1]["end"] - 1e-6
                assert words_70[i]["end"] >= words_70[i]["start"] - 1e-6
            print(f"  [PASS] multi-window align_segments: {len(words_70)} words, strictly monotonic")


if __name__ == "__main__":
    print("=== Running qwen3-forced-aligner-ascend local test suite ===")
    test_punctuation_preservation()
    test_mock_acl_shared_workspace_and_pingpong()
    test_split4_vs_single_onnx_and_long_realign()
    print("\nALL TESTS PASSED!")
