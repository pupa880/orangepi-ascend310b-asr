"""Export Cohere Transcribe 2 Nano to six 4-layer encoder graphs and a decoder.

Shares the FP16-safe operators with the 2B port. Alignment taps read blocks 8
and 18 (zero based), before the encoder's final output normalization.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq

SHARED = Path(__file__).resolve().parent.parent / "cohere-transcribe-2"
sys.path.insert(0, str(SHARED))
from export_onnx import (
    EncoderStage0, EncoderStageMid, EncoderStageLast, StaticDecoderStep,
    _build_enc_rope, _export_one, export_alignment_head,
)
from cohere_preprocess import MAX_DEC_LEN, N_MELS, T_ENC, T_MEL, T_SUB1, T_SUB2


def main():
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=root / "weights/cohere-transcribe-2.0-nano")
    ap.add_argument("--out-dir", type=Path, default=root / "onnx")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    t0 = time.time()
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model_dir, dtype=torch.float32).eval()
    enc, dec, ah = model.config.encoder_config, model.config.decoder_config, model.config.alignment_head_config
    if (enc.num_hidden_layers, enc.hidden_size, dec.num_hidden_layers) != (24, 768, 4):
        raise ValueError("Expected the 24-layer / 768-dim encoder and 4-layer Nano decoder")
    layout = {
        "model_id": "CohereLabs/cohere-transcribe-2.0-nano",
        "encoder_hidden_size": enc.hidden_size,
        "ctc_layer": ah.word_timestamp_layer,
        "boundary_layer": ah.word_boundary_layer,
        "ctc_stage": ah.word_timestamp_layer // 4,
        "boundary_stage": ah.word_boundary_layer // 4,
        "decoder_layers": dec.num_hidden_layers,
        "decoder_kv_heads": dec.num_key_value_heads,
        "decoder_head_dim": dec.head_dim,
        "decoder_rope_theta": dec.rope_parameters["rope_theta"],
        "vocab_size": dec.vocab_size,
    }
    if not (1 <= layout["ctc_stage"] < layout["boundary_stage"] <= 4):
        raise ValueError("Alignment taps must lie in separate middle encoder stages")
    model_home = args.out_dir.parent
    np.save(args.out_dir / "embed_tokens_fp16.npy", model.model.decoder.embed_tokens.weight.detach().numpy().astype(np.float16))
    export_alignment_head(model, str(args.out_dir / "alignment_head.npz"))
    for name in ("config.json", "tokenizer.json"):
        shutil.copy2(args.model_dir / name, model_home / name)
    shutil.copytree(args.model_dir / "alignment_tokenizer", model_home / "alignment_tokenizer", dirs_exist_ok=True)

    cos, sin = _build_enc_rope(model)
    mel = torch.zeros(1, T_MEL, N_MELS)
    masks = [torch.ones(1, 1, length, 1) for length in (T_SUB1, T_SUB2, T_ENC)]
    hidden = torch.zeros(1, T_ENC, enc.hidden_size)
    attn_mask = torch.zeros(1, 1, T_ENC, T_ENC)
    conv_mask = torch.ones(1, 1, T_ENC)
    for i in range(6):
        if i == 0:
            stage = EncoderStage0(model, cos, sin, end=4)
            inputs = (mel, *masks, attn_mask, conv_mask)
            input_names = ["mel", "sub_mask1", "sub_mask2", "sub_mask3", "enc_attn_mask", "enc_conv_mask"]
            output_names = ["h_out"]
        elif i == 5:
            stage = EncoderStageLast(model, cos, sin, start=20)
            inputs = (hidden, attn_mask, conv_mask)
            input_names = ["h_in", "enc_attn_mask", "enc_conv_mask"]
            output_names = ["cross_k", "cross_v"]
        else:
            tap = None
            output_names = ["h_out"]
            for key in ("ctc", "boundary"):
                if i == layout[f"{key}_stage"]:
                    tap = layout[f"{key}_layer"]
                    output_names.append(f"h_{key}")
            stage = EncoderStageMid(model, i * 4, (i + 1) * 4, cos, sin, tap_layer=tap)
            inputs = (hidden, attn_mask, conv_mask)
            input_names = ["h_in", "enc_attn_mask", "enc_conv_mask"]
        _export_one(stage, inputs, str(args.out_dir / f"enc_p{i}.onnx"), input_names, output_names)
        del stage
        gc.collect()

    cache_shape = (MAX_DEC_LEN, dec.num_hidden_layers, dec.num_key_value_heads, dec.head_dim)
    cross_shape = (dec.num_hidden_layers, dec.num_attention_heads, T_ENC, dec.head_dim)
    _export_one(
        StaticDecoderStep(model),
        (torch.zeros(1, 1, dec.hidden_size), torch.ones(1, 1, 1, dec.head_dim),
         torch.zeros(1, 1, 1, dec.head_dim), torch.zeros(cache_shape), torch.zeros(cache_shape),
         torch.zeros(cross_shape), torch.zeros(cross_shape),
         torch.zeros(1, 1, 1, MAX_DEC_LEN + 1), torch.zeros(1, 1, 1, T_ENC)),
        str(args.out_dir / "dec_step.onnx"),
        ["token_emb", "cos", "sin", "self_k_cache", "self_v_cache", "cross_k", "cross_v", "self_attn_mask", "cross_attn_mask"],
        ["logits", "new_k", "new_v"],
    )
    for name in ("embed_tokens_fp16.npy", "alignment_head.npz"):
        shutil.copy2(args.out_dir / name, model_home / name)
    (model_home / "runtime_config.json").write_text(json.dumps(layout, indent=2) + "\n")
    print(f"All Nano exports completed in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
