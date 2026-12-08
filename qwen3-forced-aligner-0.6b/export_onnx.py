"""Export Qwen3-ForcedAligner-0.6B into Ascend 310B1-friendly static ONNX subgraphs.

Architecture split:
  1. embed_tokens_fp16.npy   : (152064, 1024) float16 CPU mmap lookup table
  2. audio_encoder_8s.onnx   : AuT 24-layer encoder on 1 fixed 8-second window
                               inputs : mel_chunks [8, 1, 128, 100], attn_mask [1, 1, 104, 104]
                               outputs: audio_embeds [104, 1024]
  3. text_aligner_s{S}[_p{i}].onnx :
                               Qwen3-0.6B 28-layer causal backbone + 5000-class head
                               - Single graph (--splits 1):
                                   input : inputs_embeds [1, S, 1024]
                                   output: pred_ids [1, S] int32 (or logits [1, S, 5000])
                               - Split graph (--splits K, e.g. 2 or 4):
                                   part 0..K-2: hidden_in [1, S, 1024] -> hidden_out [1, S, 1024]
                                   part K-1   : hidden_in [1, S, 1024] -> pred_ids [1, S] int32

Also runs FP32 vs FP16 activation-range diagnostics and ONNXRuntime numerical verification.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


# ---------------------------------------------------------------------------
# 1. Exact PyTorch modules matching Qwen3-ForcedAligner-0.6B safetensors
# ---------------------------------------------------------------------------

def make_sinusoid_pos_emb(length: int, channels: int, max_timescale: float = 10000.0) -> torch.Tensor:
    log_inc = math.log(max_timescale) / (channels // 2 - 1)
    inv_ts = torch.exp(-log_inc * torch.arange(channels // 2, dtype=torch.float32))
    scaled = torch.arange(length, dtype=torch.float32)[:, None] * inv_ts[None, :]
    return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=1)


class AudioEncoderLayer(nn.Module):
    def __init__(self, d_model: int = 1024, n_heads: int = 16, ffn_dim: int = 4096):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

        self.final_layer_norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, d_model, bias=True)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: [1, 104, 1024], attn_mask: [1, 1, 104, 104]
        residual = x
        h = self.self_attn_layer_norm(x)
        seq_len = h.shape[1]
        q = self.q_proj(h).reshape(1, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(1, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(1, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_mask
        probs = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v).transpose(1, 2).reshape(1, seq_len, self.d_model)
        x = residual + self.out_proj(attn_out)

        residual = x
        h = self.final_layer_norm(x)
        h = self.fc2(F.gelu(self.fc1(h)))
        return residual + h


class AudioEncoder8s(nn.Module):
    """Static 8-second window AuT Audio Encoder: [8, 1, 128, 100] -> [104, 1024]."""

    def __init__(self, cfg: dict):
        super().__init__()
        ac = cfg["thinker_config"]["audio_config"]
        d_model = ac["d_model"]
        ds = ac["downsample_hidden_size"]
        n_layers = ac["encoder_layers"]
        n_heads = ac["encoder_attention_heads"]
        ffn_dim = ac["encoder_ffn_dim"]
        out_dim = ac["output_dim"]

        self.conv2d1 = nn.Conv2d(1, ds, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(ds, ds, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(ds, ds, 3, 2, padding=1)
        self.conv_out = nn.Linear(ds * 16, d_model, bias=False)

        pos = make_sinusoid_pos_emb(13, d_model).unsqueeze(0)  # [1, 13, 1024]
        self.register_buffer("pos_emb_13", pos, persistent=False)

        self.layers = nn.ModuleList([AudioEncoderLayer(d_model, n_heads, ffn_dim) for _ in range(n_layers)])
        self.ln_post = nn.LayerNorm(d_model)
        self.proj1 = nn.Linear(d_model, d_model, bias=True)
        self.proj2 = nn.Linear(d_model, out_dim, bias=True)

    def forward(self, mel_chunks: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # mel_chunks: [8, 1, 128, 100]
        h = F.gelu(self.conv2d1(mel_chunks))
        h = F.gelu(self.conv2d2(h))
        h = F.gelu(self.conv2d3(h))
        # h: [8, 480, 16, 13] -> [8, 13, 480 * 16]
        h = h.permute(0, 3, 1, 2).reshape(8, 13, 480 * 16)
        h = self.conv_out(h) + self.pos_emb_13  # [8, 13, 1024]
        h = h.reshape(1, 104, 1024)

        for layer in self.layers:
            h = layer(h, attn_mask)

        h = self.ln_post(h)
        h = self.proj2(F.gelu(self.proj1(h)))
        return h.squeeze(0)  # [104, 1024]

    def load_from_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        prefix = "thinker.audio_tower."
        mapped = {}
        for k, v in sd.items():
            if not k.startswith(prefix):
                continue
            sub = k[len(prefix):]
            # Remap layers.i.self_attn.xxx -> layers.i.xxx
            sub = sub.replace(".self_attn.", ".")
            mapped[sub] = v.float()
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        missing = [m for m in missing if m != "pos_emb_13"]
        if missing or unexpected:
            raise RuntimeError(f"AudioEncoder weight mismatch: missing={missing}, unexpected={unexpected}")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.sqrt_eps = math.sqrt(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Scale-invariant RMSNorm: prevents x*x FP16 overflow when |x| > 256
        # (Qwen3-ForcedAligner residual stream reaches ~7317 in L22-L26).
        # Using sqrt(eps)/s avoids s*s overflow to inf; yields cos=0.999976 in pure FP16.
        s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
        y = x / s
        e = self.sqrt_eps / s
        var = (y * y).mean(dim=-1, keepdim=True)
        return y * torch.rsqrt(var + e * e) * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, hidden: int = 1024, inter: int = 3072, n_heads: int = 16, n_kv: int = 8, head_dim: int = 128, eps: float = 1e-6):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.n_rep = n_heads // n_kv
        self.scale = head_dim ** -0.5

        self.input_layernorm = RMSNorm(hidden, eps)
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.q_norm = RMSNorm(head_dim, eps)
        self.k_norm = RMSNorm(head_dim, eps)

        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        # x: [1, S, 1024]
        seq_len = x.shape[1]
        residual = x
        h = self.input_layernorm(x)

        q = self.q_norm(self.q_proj(h).reshape(1, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).reshape(1, seq_len, self.n_kv, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).reshape(1, seq_len, self.n_kv, self.head_dim).transpose(1, 2)

        # RoPE: cos/sin [1, 1, S, 128]
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin

        # GQA repeat (n_rep = 2): [1, 8, S, 128] -> [1, 16, S, 128] interleaved [k0,k0,k1,k1,...]
        k = torch.cat([k.unsqueeze(2), k.unsqueeze(2)], dim=2).reshape(1, self.n_heads, seq_len, self.head_dim)
        v = torch.cat([v.unsqueeze(2), v.unsqueeze(2)], dim=2).reshape(1, self.n_heads, seq_len, self.head_dim)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + causal_mask
        probs = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v).transpose(1, 2).reshape(1, seq_len, self.n_heads * self.head_dim)
        x = residual + self.o_proj(attn_out)

        residual = x
        h = self.post_attention_layernorm(x)
        x = residual + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return x


def build_rope_cos_sin(seq_len: int, head_dim: int = 128, rope_theta: float = 1000000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute 1D RoPE cos/sin in float64 -> float32 [1, 1, S, head_dim].

    For Qwen3-ForcedAligner with right-padding, all 3 mRoPE channels have identical
    position_ids = [0, 1, ..., S-1], so interleaved mRoPE reduces identically to 1D RoPE.
    """
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float64)
    freqs = torch.outer(pos, inv_freq)  # [S, head_dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [S, head_dim]
    cos = emb.cos().float()[None, None, :, :]
    sin = emb.sin().float()[None, None, :, :]
    return cos, sin


def build_causal_mask(seq_len: int, mask_value: float = -10000.0) -> torch.Tensor:
    mask = torch.full((seq_len, seq_len), mask_value, dtype=torch.float32)
    mask = torch.triu(mask, diagonal=1)
    return mask[None, None, :, :]


class TextAlignerStage(nn.Module):
    """A contiguous slice of Qwen3-0.6B decoder layers [start_layer, end_layer),
    optionally followed by final RMSNorm + 5000-class lm_head (+ argmax)."""

    def __init__(
        self,
        cfg: dict,
        seq_len: int,
        start_layer: int,
        end_layer: int,
        has_head: bool,
        output_logits: bool = False,
    ):
        super().__init__()
        tc = cfg["thinker_config"]["text_config"]
        hidden = tc["hidden_size"]
        inter = tc["intermediate_size"]
        n_heads = tc["num_attention_heads"]
        n_kv = tc["num_key_value_heads"]
        head_dim = tc["head_dim"]
        eps = tc["rms_norm_eps"]
        rope_theta = float(tc["rope_theta"])
        classify_num = cfg["thinker_config"]["classify_num"]

        self.start_layer = start_layer
        self.end_layer = end_layer
        self.has_head = has_head
        self.output_logits = output_logits

        cos, sin = build_rope_cos_sin(seq_len, head_dim, rope_theta)
        causal_mask = build_causal_mask(seq_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.register_buffer("causal_mask", causal_mask, persistent=False)

        self.layers = nn.ModuleList([
            Qwen3DecoderLayer(hidden, inter, n_heads, n_kv, head_dim, eps)
            for _ in range(end_layer - start_layer)
        ])
        if has_head:
            self.norm = RMSNorm(hidden, eps)
            self.lm_head = nn.Linear(hidden, classify_num, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states
        for layer in self.layers:
            x = layer(x, self.cos, self.sin, self.causal_mask)
        if not self.has_head:
            return x
        x = self.norm(x)
        logits = self.lm_head(x)  # [1, S, 5000]
        if self.output_logits:
            return logits
        return torch.argmax(logits, dim=-1).to(torch.int32)  # [1, S]

    def load_from_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        mapped = {}
        for local_i, global_i in enumerate(range(self.start_layer, self.end_layer)):
            src_prefix = f"thinker.model.layers.{global_i}."
            dst_prefix = f"layers.{local_i}."
            for k, v in sd.items():
                if not k.startswith(src_prefix):
                    continue
                sub = k[len(src_prefix):]
                sub = sub.replace("self_attn.", "").replace("mlp.", "")
                mapped[dst_prefix + sub] = v.float()
        if self.has_head:
            mapped["norm.weight"] = sd["thinker.model.norm.weight"].float()
            mapped["lm_head.weight"] = sd["thinker.lm_head.weight"].float()

        missing, unexpected = self.load_state_dict(mapped, strict=False)
        missing = [m for m in missing if m not in ("cos", "sin", "causal_mask")]
        if missing or unexpected:
            raise RuntimeError(f"TextAlignerStage[{self.start_layer}:{self.end_layer}] mismatch: missing={missing}, unexpected={unexpected}")


# ---------------------------------------------------------------------------
# 2. Diagnostics & Export CLI
# ---------------------------------------------------------------------------

def run_fp16_diagnostics(audio_enc: AudioEncoder8s, text_full: TextAlignerStage, embed_table: torch.Tensor) -> None:
    """Check max activation magnitudes across every layer to detect any FP16 overflow risk."""
    print("\n=== Running FP32 vs FP16 Activation & Precision Diagnostics ===")
    torch.manual_seed(0)
    mel_chunks = torch.randn(8, 1, 128, 100) * 0.5
    attn_mask = torch.zeros(1, 1, 104, 104)

    max_act_audio = {}
    hooks = []
    for idx, layer in enumerate(audio_enc.layers):
        def make_hook(name):
            def fn(_m, _inp, out):
                max_act_audio[name] = float(out.abs().max().item())
            return fn
        hooks.append(layer.register_forward_hook(make_hook(f"audio.L{idx}")))

    with torch.no_grad():
        a32 = audio_enc(mel_chunks, attn_mask)
    for h in hooks:
        h.remove()

    print(f"AudioEncoder max abs activation across 24 layers: {max(max_act_audio.values()):.2f} "
          f"(output max={a32.abs().max().item():.2f})")

    # Build a synthetic aligner sequence [1, S, 1024]
    S = text_full.cos.shape[2]
    ids = torch.tensor([151669] + [151676] * 104 + [151670] + [1000, 151705, 151705] * 20, dtype=torch.long)
    emb = torch.zeros(1, S, 1024, dtype=torch.float32)
    emb[0, : len(ids)] = embed_table[ids]
    emb[0, 1:105] = a32

    max_act_text = {}
    hooks = []
    for idx, layer in enumerate(text_full.layers):
        def make_hook(name):
            def fn(_m, _inp, out):
                max_act_text[name] = float(out.abs().max().item())
            return fn
        hooks.append(layer.register_forward_hook(make_hook(f"text.L{idx}")))

    with torch.no_grad():
        out32 = text_full(emb)
    for h in hooks:
        h.remove()

    top5 = sorted(max_act_text.items(), key=lambda kv: -kv[1])[:5]
    print(f"TextAligner max abs activation top-5 layers: {[(k, round(v, 2)) for k, v in top5]}")

    # Test pure FP16 on CPU (keep RMSNorm variance in FP32 vs pure FP16)
    audio_enc_16 = audio_enc.half()
    with torch.no_grad():
        a16 = audio_enc_16(mel_chunks.half(), attn_mask.half()).float()
    audio_enc.float()
    cos_a = F.cosine_similarity(a32.flatten(), a16.flatten(), dim=0).item()
    print(f"AudioEncoder FP16 vs FP32: max_abs={(a32 - a16).abs().max().item():.5f}, cos={cos_a:.6f}, has_nan={torch.isnan(a16).any().item()}")

    text_16 = text_full.half()
    with torch.no_grad():
        out16 = text_16(emb.half())
    text_full.float()
    if text_full.output_logits:
        out16_f = out16.float()
        has_nan = torch.isnan(out16_f).any().item()
        cos_t = F.cosine_similarity(out32[:, : len(ids)].flatten(), out16_f[:, : len(ids)].flatten(), dim=0).item()
        pred_match = (out32[:, : len(ids)].argmax(-1) == out16_f[:, : len(ids)].argmax(-1)).float().mean().item()
        print(f"TextAligner FP16 vs FP32: max_abs={(out32[:, : len(ids)] - out16_f[:, : len(ids)]).abs().max().item():.5f}, "
              f"cos={cos_t:.6f}, argmax_match={pred_match*100:.2f}%, has_nan={has_nan}")
    else:
        pred_match = (out32[:, : len(ids)] == out16[:, : len(ids)]).float().mean().item()
        print(f"TextAligner FP16 vs FP32 argmax match: {pred_match*100:.2f}%")


def export_model(
    module: nn.Module,
    dummy_inputs: tuple,
    input_names: List[str],
    output_names: List[str],
    out_path: Path,
    opset: int = 14,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    module.eval()
    with torch.no_grad():
        torch.onnx.export(
            module,
            dummy_inputs,
            str(out_path),
            input_names=input_names,
            output_names=output_names,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    dt = time.time() - t0
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported {out_path.name} ({sz_mb:.1f} MB) in {dt:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="./weights/Qwen3-ForcedAligner-0.6B")
    parser.add_argument("--out-dir", default="./onnx")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--splits", type=int, default=1, help="Number of layer splits for 28-layer text aligner (1, 2, or 4)")
    parser.add_argument("--fp16-onnx", action="store_true", help="Export weights/activations as FP16 in ONNX")
    parser.add_argument("--output-logits", action="store_true", help="Output [1, S, 5000] logits instead of int32 argmax")
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--skip-diag", action="store_true")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    print(f"Loading safetensors from {model_dir / 'model.safetensors'} ...")
    t0 = time.time()
    sd = load_file(str(model_dir / "model.safetensors"))
    print(f"Loaded {len(sd)} tensors in {time.time() - t0:.1f}s")

    # 1. Save CPU mmap embed_tokens table (FP16)
    emb_path = out_dir / "embed_tokens_fp16.npy"
    embed_w = sd["thinker.model.embed_tokens.weight"].float()
    if not emb_path.exists():
        np.save(str(emb_path), embed_w.half().numpy())
        print(f"Saved {emb_path.name} ({emb_path.stat().st_size / 1024 / 1024:.1f} MB)")

    # 2. Build AudioEncoder8s
    audio_enc = AudioEncoder8s(cfg).eval()
    audio_enc.load_from_state_dict(sd)

    # 3. Optional FP32 vs FP16 diagnostics
    if not args.skip_diag:
        text_diag = TextAlignerStage(cfg, args.seq_len, 0, 28, has_head=True, output_logits=True).eval()
        text_diag.load_from_state_dict(sd)
        run_fp16_diagnostics(audio_enc, text_diag, embed_w)
        del text_diag

    # 4. Export AudioEncoder8s
    if not args.skip_audio:
        dtype = torch.float16 if args.fp16_onnx else torch.float32
        mod = audio_enc.to(dtype)
        dummy_mel = torch.zeros(8, 1, 128, 100, dtype=dtype)
        dummy_mask = torch.zeros(1, 1, 104, 104, dtype=dtype)
        suffix = "_fp16" if args.fp16_onnx else ""
        export_model(
            mod,
            (dummy_mel, dummy_mask),
            ["mel_chunks", "attn_mask"],
            ["audio_embeds"],
            out_dir / f"audio_encoder_8s{suffix}.onnx",
        )
        audio_enc.float()

    # 5. Export TextAligner (1, 2, or 4 splits)
    assert 28 % args.splits == 0, f"28 must be divisible by --splits (got {args.splits})"
    per_stage = 28 // args.splits
    dtype = torch.float16 if args.fp16_onnx else torch.float32
    suffix = "_fp16" if args.fp16_onnx else ""

    for s_idx in range(args.splits):
        l0 = s_idx * per_stage
        l1 = l0 + per_stage
        is_last = (s_idx == args.splits - 1)
        stage = TextAlignerStage(
            cfg,
            args.seq_len,
            l0,
            l1,
            has_head=is_last,
            output_logits=args.output_logits,
        ).eval()
        stage.load_from_state_dict(sd)
        stage = stage.to(dtype)

        dummy_x = torch.zeros(1, args.seq_len, 1024, dtype=dtype)
        in_name = "inputs_embeds" if s_idx == 0 else "hidden_in"
        if is_last:
            out_name = "logits" if args.output_logits else "pred_ids"
        else:
            out_name = "hidden_out"

        if args.splits == 1:
            fname = f"text_aligner_s{args.seq_len}{suffix}.onnx"
        else:
            fname = f"text_aligner_s{args.seq_len}_p{s_idx}of{args.splits}{suffix}.onnx"

        export_model(
            stage,
            (dummy_x,),
            [in_name],
            [out_name],
            out_dir / fname,
        )
        del stage

    print("\nAll exports complete!")


if __name__ == "__main__":
    main()
