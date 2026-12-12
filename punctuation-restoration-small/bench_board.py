"""Board validation & latency benchmark for Horizon-Labs/punctuation-restoration-small on Ascend 310B1."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from acl_punctuate import PunctuatorAscend


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate & benchmark punctuation-restoration-small on Ascend 310B1")
    ap.add_argument("--model-home", default=SCRIPT_DIR)
    ap.add_argument("--backend", choices=["acl", "onnx"], default="acl")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=3, help="Number of repeated runs per sample for determinism & latency")
    ap.add_argument("--ref", default=os.path.join(SCRIPT_DIR, "ref_pytorch.json"))
    ap.add_argument("--json-out", default=None, help="Save compact validation JSON")
    ap.add_argument("--words-json", default=None, help="Optional ASR words.json to smoke-test end-to-end")
    args = ap.parse_args()

    with open(args.ref, encoding="utf-8") as f:
        refs = json.load(f)

    with PunctuatorAscend(args.model_home, backend=args.backend, device_id=args.device_id) as punc:
        print(f"Loaded backend={args.backend} in {punc.load_seconds:.3f}s | mem={punc.backend.memory_stats}")

        # Warmup 1 call before timing
        _ = punc.predict(refs["zh_short"]["input"])

        samples_out = {}
        total_tokens = 0
        total_agree = 0
        all_det = True

        for name, ref in refs.items():
            ref_ids = ref["token_label_ids"]
            run_ids = []
            run_texts = []
            run_times = []
            last_res = None
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                res = punc.predict(ref["input"])
                dt = time.perf_counter() - t0
                run_ids.append(res["token_label_ids"])
                run_texts.append(res["text"])
                run_times.append(dt)
                last_res = res

            det = all(x == run_ids[0] for x in run_ids[1:])
            all_det = all_det and det
            got_ids = run_ids[0]
            agree = sum(a == b for a, b in zip(got_ids, ref_ids))
            mismatches = [
                {"idx": i, "ref": ref_ids[i], "got": got_ids[i]}
                for i in range(len(ref_ids))
                if ref_ids[i] != got_ids[i]
            ]
            txt_exact = run_texts[0] == ref["output"]
            n_win = last_res["stats"]["n_windows"]
            mean_ms = 1000.0 * sum(run_times) / len(run_times)
            ms_per_win = mean_ms / max(1, n_win)

            total_tokens += len(ref_ids)
            total_agree += agree

            samples_out[name] = {
                "runs": args.repeats,
                "deterministic": det,
                "n_tokens": len(ref_ids),
                "n_windows": n_win,
                "fp32_token_agree": agree,
                "fp32_token_agreement_pct": round(100.0 * agree / max(1, len(ref_ids)), 2),
                "fp32_text_exact": txt_exact,
                "mismatches": mismatches,
                "mean_ms": round(mean_ms, 2),
                "ms_per_window": round(ms_per_win, 2),
                "output": run_texts[0],
            }
            print(
                f"  [{name:15s}] det={det} agree={agree}/{len(ref_ids)} "
                f"({100.0*agree/len(ref_ids):.2f}%) txt_exact={txt_exact} "
                f"win={n_win} mean={mean_ms:.2f}ms ({ms_per_win:.2f}ms/win)"
            )
            if not txt_exact:
                print(f"    REF: {ref['output']}")
                print(f"    GOT: {run_texts[0]}")

        words_test = None
        if args.words_json and os.path.exists(args.words_json):
            with open(args.words_json, encoding="utf-8") as f:
                words = json.load(f)
            t0 = time.perf_counter()
            out_w = punc.punctuate_words(words, only_unpunctuated=True)
            dt = time.perf_counter() - t0
            orig_punc = sum(any(c in ".,!?;，。！？；、" for c in w["text"]) for w in words)
            new_punc = sum(any(c in ".,!?;，。！？；、" for c in w["text"]) for w in out_w)
            words_test = {
                "file": os.path.basename(args.words_json),
                "n_words": len(words),
                "elapsed_s": round(dt, 4),
                "orig_punctuated_words": orig_punc,
                "restored_punctuated_words": new_punc,
            }
            print(f"  [words_json] {words_test}")

        summary = {
            "date": datetime.date.today().isoformat(),
            "model": punc.cfg.get("model_id", "Horizon-Labs/punctuation-restoration-small"),
            "revision": punc.cfg.get("revision"),
            "backend": args.backend,
            "seq_len": punc.seq_len,
            "board": {
                "hardware": "OrangePi AIpro 20T / Ascend310B1" if args.backend == "acl" else platform.machine(),
                "python": platform.python_version(),
            },
            "model_load_s": punc.load_seconds,
            "memory": punc.backend.memory_stats,
            "repeats": args.repeats,
            "all_deterministic": all_det,
            "total_tokens": total_tokens,
            "total_fp32_token_agree": total_agree,
            "overall_fp32_token_agreement_pct": round(100.0 * total_agree / max(1, total_tokens), 2),
            "samples": samples_out,
        }
        if words_test is not None:
            summary["words_json_smoke_test"] = words_test

        print(
            f"\nSUMMARY: {total_agree}/{total_tokens} ({summary['overall_fp32_token_agreement_pct']:.2f}%) "
            f"token agreement vs FP32, deterministic={all_det}"
        )
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"Saved {args.json_out}")


if __name__ == "__main__":
    main()
