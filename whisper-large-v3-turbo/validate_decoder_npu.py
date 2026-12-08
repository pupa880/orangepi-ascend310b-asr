"""Check real OM logits, device KV updates/reordering, and request reset."""

import json
import argparse
from pathlib import Path

import numpy as np

from ascend_whisper import AscendWhisperModel
from npu_decoder import NpuDecoder
from faster_whisper.audio import decode_audio, pad_or_trim
from validate_decoder_onnx import session, execute, controls
import validate_decoder_onnx as reference


ROOT = Path(__file__).resolve().parent


def comparison(actual, expected):
    actual = actual.astype(np.float64)
    expected = expected.astype(np.float64)
    relative = float(np.linalg.norm(actual-expected) / np.linalg.norm(expected))
    cosine = float(np.dot(actual.ravel(), expected.ravel()) /
                   (np.linalg.norm(actual) * np.linalg.norm(expected)))
    result = {"relative_l2": relative, "cosine": cosine,
              "max_abs": float(np.abs(actual-expected).max())}
    if actual.shape[-1] == 51865:
        # Softmax distributions, unlike raw logits, are invariant to row offsets.
        def probabilities(x):
            x = x - x.max(axis=-1, keepdims=True)
            p = np.exp(x)
            return p / p.sum(axis=-1, keepdims=True)
        a, b = probabilities(actual), probabilities(expected)
        kl = np.sum(b * (np.log(b + 1e-300) - np.log(a + 1e-300)), axis=-1)
        tv = np.abs(a-b).sum(axis=-1) / 2
        result.update(kl_max=float(kl.max()), total_variation_max=float(tv.max()),
                      top1_actual=np.argmax(actual, axis=-1).tolist(),
                      top1_reference=np.argmax(expected, axis=-1).tolist())
        assert kl.max() < 0.05 and tv.max() < 0.15, result
    else:
        assert relative < 0.04 and cosine > 0.999, result
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["tiny", "small", "large-v3-turbo"], default="large-v3-turbo")
    parser.add_argument("--cache-swap", action="store_true")
    parser.add_argument("--audio", default=str(Path.home() / "models/asr_zh.wav"))
    args = parser.parse_args()
    reference.MODELS = ROOT / f"models/{args.model}/decoder"
    config = json.loads((reference.MODELS / "config.json").read_text())
    layers, heads = config["layers"], config["heads"]
    model = AscendWhisperModel(str(ROOT / f"models/ct2-{args.model}"),
                              encoder_model_path=ROOT / f"models/{args.model}/encoder.om")
    audio = decode_audio(args.audio)
    encoded = np.array(model.encode(pad_or_trim(model.feature_extractor(audio))))
    decoder = NpuDecoder(reference.MODELS)
    decoder.cache_swap_enabled = args.cache_swap
    report = {"cache_swap": args.cache_swap, "steps": [], "beam_reorders": []}
    try:
        cross_reference = execute(session("cross_kv.onnx"), {"encoder_hidden_states": encoded})
        g = decoder.prepare(encoded, 1)
        report["cross_kv"] = {k: comparison(decoder.cross.read(k), v)
                               for k, v in cross_reference.items()}
        reference_model = session("decoder_step_b1.onnx")
        feeds = {}
        for layer in range(layers):
            for kind in ["key", "value"]:
                feeds[f"past_key_values.{layer}.encoder.{kind}"] = cross_reference[f"cross.{layer}.{kind}"]
                feeds[f"past_key_values.{layer}.decoder.{kind}"] = np.zeros((1, heads, 448, 64), np.float32)
        tokens = [50258, 50260, 50359, 50364, 17556, 20844, 7781, 9581, 28455, 31962, 23575]
        for index, token in enumerate(tokens):
            actual = decoder.step(g, [token], index)
            output = execute(reference_model, {**feeds, **controls(index),
                                               "input_ids": np.array([[token]], np.int64)})
            report["steps"].append(comparison(actual, output["logits"][:, 0]))
            decoder.reorder(g, [0])
            for layer in range(layers):
                for kind in ["key", "value"]:
                    feeds[f"past_key_values.{layer}.decoder.{kind}"] = output[f"present.{layer}.decoder.{kind}"]
        print("NPU_INCREMENTAL_OK", json.dumps(report["steps"][-1]), flush=True)
        # Duplicated and permuted beam parents exercise in-device cache routing.
        g = decoder.prepare(encoded, 5)
        reference_model = session("decoder_step_b5.onnx")
        feeds = {k: np.repeat(v, 5, axis=0) for k, v in feeds.items()}
        for key in feeds:
            if ".decoder." in key:
                feeds[key].fill(0)
        parent_sets = [[0, 1, 2, 3, 4]] * 3 + [[4, 0, 3, 1, 2], [0, 0, 1, 1, 4], [2, 4, 4, 0, 1]]
        for index, parents in enumerate(parent_sets):
            tokens = [[50258] * 5, [50260] * 5, [50359] * 5][index] if index < 3 else (
                [50364 + row for row in range(5)] if index == 3 else [17556 + row for row in range(5)])
            actual = decoder.step(g, tokens, index)
            output = execute(reference_model, {**feeds, **controls(index),
                                               "input_ids": np.array(tokens, np.int64)[:, None]})
            report["beam_reorders"].append(comparison(actual, output["logits"][:, 0]))
            decoder.reorder(g, parents)
            for layer in range(layers):
                for kind in ["key", "value"]:
                    feeds[f"past_key_values.{layer}.decoder.{kind}"] = output[f"present.{layer}.decoder.{kind}"][parents]
        print("NPU_BEAM_CACHE_REORDER_OK", flush=True)
        # A fresh request must not inherit preceding caches, even after another batch.
        g = decoder.prepare(encoded, 1)
        first = decoder.step(g, [50258], 0)
        g = decoder.prepare(encoded, 1)
        second = decoder.step(g, [50258], 0)
        assert np.array_equal(first, second)
        report["request_reset_exact"] = True
        # The last cache slot uses its real positional embedding, not cache capacity.
        reference_full = session("decoder_model.onnx")
        tokens = ([50258, 50260, 50359, 50364, 17556, 20844] * 75)[:448]
        full = execute(reference_full, {"input_ids": np.array([tokens], np.int64),
                                        "encoder_hidden_states": encoded})
        g = decoder.prepare(encoded, 1)
        for layer in range(layers):
            for kind in ["key", "value"]:
                cache = np.zeros((1, heads, 448, 64), np.float32)
                cache[:, :, :447] = full[f"present.{layer}.decoder.{kind}"][:, :, :447]
                g.write(f"past_key_values.{layer}.decoder.{kind}", cache)
        last = decoder.step(g, [tokens[-1]], 447)
        report["last_cache_position"] = comparison(last, full["logits"][:, -1])
        report["stats"] = decoder.stats
        filename = "npu-validation.json" if args.model == "tiny" else f"npu-validation-{args.model}.json"
        if args.cache_swap:
            filename = filename.replace(".json", "-cache-swap.json")
        (ROOT / "logs/decoder" / filename).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("NPU_DECODER_VALIDATION_OK", json.dumps(report["stats"]), flush=True)
    finally:
        decoder.close()
        model.close()


if __name__ == "__main__":
    main()
