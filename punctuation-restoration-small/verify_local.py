"""Local verification for punctuation-restoration-small ONNX graph, word-timestamp alignment,
and mock pyacl lifecycle.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from acl_punctuate import PunctuatorAscend, _AclBackend


MODEL_HOME = os.environ.get("PUNC_MODEL_HOME", SCRIPT_DIR)
REF_PATH = os.path.join(MODEL_HOME, "ref_pytorch.json")


def verify_onnx_vs_pytorch() -> None:
    print("=== 1. Verifying static ONNX pipeline vs independent PyTorch FP32 reference ===")
    with open(REF_PATH, encoding="utf-8") as f:
        refs = json.load(f)

    total_tokens = 0
    total_agree = 0
    with PunctuatorAscend(MODEL_HOME, backend="onnx") as punc:
        for name, ref in refs.items():
            res = punc.predict(ref["input"])
            ref_ids = ref["token_label_ids"]
            got_ids = res["token_label_ids"]
            assert len(got_ids) == len(ref_ids), f"[{name}] len mismatch: {len(got_ids)} != {len(ref_ids)}"
            agree = sum(a == b for a, b in zip(got_ids, ref_ids))
            txt_exact = res["text"] == ref["output"]
            total_tokens += len(ref_ids)
            total_agree += agree
            print(
                f"  [{name:15s}] agree={agree}/{len(ref_ids)} ({100.0*agree/len(ref_ids):.2f}%) "
                f"txt_exact={txt_exact} windows={res['stats']['n_windows']} "
                f"ms/win={res['stats']['ms_per_window']:.1f}"
            )
            assert agree == len(ref_ids), f"[{name}] ONNX diverged from FP32 reference!"
            assert txt_exact, f"[{name}] Output text mismatch!\n  REF: {ref['output']}\n  GOT: {res['text']}"
    print(f"PASS: ONNX matches FP32 reference {total_agree}/{total_tokens} (100.00%) tokens across {len(refs)} samples!\n")


def verify_word_timestamp_preservation() -> None:
    print("=== 2. Verifying word-timestamp preservation in punctuate_words() ===")
    words = [
        {"start": 0.0, "end": 0.3, "text": "今天"},
        {"start": 0.3, "end": 0.6, "text": "天气"},
        {"start": 0.6, "end": 0.9, "text": "很好"},
        {"start": 0.9, "end": 1.2, "text": "我们"},
        {"start": 1.2, "end": 1.5, "text": "去"},
        {"start": 1.5, "end": 1.8, "text": "公园"},
        {"start": 1.8, "end": 2.1, "text": "散步"},
        {"start": 2.1, "end": 2.4, "text": "吧"},
        {"start": 2.4, "end": 2.7, "text": "你"},
        {"start": 2.7, "end": 3.0, "text": "觉得"},
        {"start": 3.0, "end": 3.4, "text": "怎么样"},
    ]
    with PunctuatorAscend(MODEL_HOME, backend="onnx") as punc:
        out_full = punc.punctuate_words(words, only_unpunctuated=False)
        assert len(out_full) == len(words)
        for orig, nw in zip(words, out_full):
            assert nw["start"] == orig["start"] and nw["end"] == orig["end"]
        joined = "".join(w["text"] for w in out_full)
        print(f"  Full restore: {joined}")
        assert "，" in joined or "。" in joined or "？" in joined

        # Test only_unpunctuated mode: short punctuated prefix untouched, long unpunctuated tail restored
        mixed_words = [
            {"start": 0.0, "end": 0.5, "text": "第一句。"},
            *[
                {"start": 1.0 + i * 0.1, "end": 1.1 + i * 0.1, "text": ch}
                for i, ch in enumerate(
                    "就核心来说就是要保护演员的表演能量表演能量是什么呢其实非常简单你自己做一个测试啊就知道了"
                )
            ],
        ]
        out_partial = punc.punctuate_words(mixed_words, only_unpunctuated=True, min_unpunctuated_chars=20)
        assert out_partial[0]["text"] == "第一句。"
        tail = "".join(w["text"] for w in out_partial[1:])
        print(f"  Partial restore tail: {tail}")
        assert "。" in tail and "？" in tail
    print("PASS: punctuate_words() preserves all timestamps and restores punctuation accurately!\n")


def verify_mock_acl_lifecycle() -> None:
    print("=== 3. Verifying _AclBackend lifecycle & zero-leak resource cleanup ===")
    allocs: dict[int, int] = {}
    freed: set[int] = set()
    loaded: dict[int, tuple[int, int]] = {}
    next_ptr = [0x10000000]
    memcpy_log: list[tuple[int, int, int, int]] = []

    work_sz = 48 * 1024 * 1024
    weight_sz = 84 * 1024 * 1024
    in_sizes = [512 * 384 * 2, 512 * 2]
    out_sizes = [512 * 6 * 2]

    def rt_malloc(sz, policy):
        ptr = next_ptr[0]
        next_ptr[0] += ((sz + 4095) // 4096) * 4096
        allocs[ptr] = sz
        return ptr, 0

    def rt_free(ptr):
        assert ptr in allocs and ptr not in freed, f"Double/invalid free {hex(ptr)}"
        for mid, (wp, wtp) in loaded.items():
            assert ptr != wp and ptr != wtp, f"Freed {hex(ptr)} while model {mid} still loaded!"
        freed.add(ptr)
        return 0

    def mdl_load(path, wp, wsz, wtp, wtsz):
        loaded[1] = (wp, wtp)
        return 1, 0

    def mdl_unload(mid):
        assert mid in loaded
        del loaded[mid]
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
            memcpy=lambda dst, dsz, src, cnt, kind: (memcpy_log.append((dst, src, cnt, kind)) or 0),
        ),
        mdl=SimpleNamespace(
            query_size=lambda p: (work_sz, weight_sz, 0),
            load_from_file_with_mem=mdl_load,
            unload=mdl_unload,
            create_desc=lambda: {},
            get_desc=lambda d, mid: 0,
            destroy_desc=lambda d: 0,
            get_num_inputs=lambda d: 2,
            get_num_outputs=lambda d: 1,
            get_input_size_by_index=lambda d, i: in_sizes[i],
            get_output_size_by_index=lambda d, i: out_sizes[i],
            get_input_data_type=lambda d, i: 1,   # FP16
            get_output_data_type=lambda d, i: 1,  # FP16
            create_dataset=lambda: [],
            add_dataset_buffer=lambda ds, db: (ds.append(db) or db, 0),
            destroy_dataset=lambda ds: 0,
            execute=lambda mid, inp, out: 0,
        ),
    )

    with tempfile.NamedTemporaryFile(suffix=".om") as tmp:
        backend = _AclBackend(tmp.name, seq_len=512, num_labels=6, device_id=0, acl_module=fake_acl)
        out = backend.run(np.zeros((1, 512, 384), dtype=np.float16), np.zeros((1, 1, 1, 512), dtype=np.float16))
        assert out.shape == (512, 6) and out.dtype == np.float32
        h2d = [x for x in memcpy_log if x[3] == _AclBackend.ACL_MEMCPY_H2D]
        d2h = [x for x in memcpy_log if x[3] == _AclBackend.ACL_MEMCPY_D2H]
        assert len(h2d) == 2 and len(d2h) == 1
        backend.close()
        assert len(loaded) == 0
        assert len(allocs) == len(freed), f"Leak detected: {len(allocs)} != {len(freed)}"
    print(f"PASS: mock ACL lifecycle clean ({len(allocs)} allocs == {len(freed)} frees)!\n")


if __name__ == "__main__":
    verify_mock_acl_lifecycle()
    verify_onnx_vs_pytorch()
    verify_word_timestamp_preservation()
