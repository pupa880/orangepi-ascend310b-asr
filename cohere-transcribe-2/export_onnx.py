"""Export static-shape, FP16-safe (Scaled-RMSNorm + folded BatchNorm) ONNX graphs
for CohereLabs/cohere-transcribe-2.0 targeting Ascend 310B1 (CANN 8.5.0).

Exports to <out_dir>:
  - enc_p0.onnx .. enc_p5.onnx   (6 x 8-layer FastConformer stages; p1 also emits h_l8,
                                  p3 emits h_l24, p5 emits precomputed decoder cross_k/cross_v)
  - dec_step.onnx                (8-layer GQA decoder step with seq-first static KV cache + lm_head)
  - embed_tokens_fp16.npy        ([16384, 1024] FP16 token embedding table for CPU lookup)
  - alignment_head.npz           (native CTC 80ms + boundary 10ms heads for CPU alignment)
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from transformers import AutoModelForSpeechSeq2Seq
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
    CohereAsrV2EncoderBlock,
    CohereAsrV2EncoderConvolutionModule,
    CohereAsrV2EncoderSubsamplingConv2D,
    CohereAsrV2RMSNorm,
)

from cohere_preprocess import MAX_DEC_LEN, N_MELS, T_ENC, T_MEL, T_SUB1, T_SUB2


class ScaledRMSNorm(nn.Module):
    """FP16-safe scale-invariant RMSNorm: prevents x*x overflow when |x| ~ 7000-9000."""

    def __init__(self, orig: CohereAsrV2RMSNorm):
        super().__init__()
        self.weight = nn.Parameter(orig.weight.detach().float().clone())
        self.sqrt_eps = float(math.sqrt(orig.variance_epsilon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
        y = x / s
        e = self.sqrt_eps / s
        inv_rms = torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + e * e)
        return (y * inv_rms) * self.weight


def _silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def _fold_conv1d_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> nn.Conv1d:
    """Fold BatchNorm1d into Conv1d weight & bias in FP64 -> FP32."""
    w = conv.weight.detach().double()
    b = conv.bias.detach().double() if conv.bias is not None else torch.zeros(conv.out_channels, dtype=torch.float64)
    mean = bn.running_mean.detach().double()
    var = bn.running_var.detach().double()
    gamma = bn.weight.detach().double()
    beta = bn.bias.detach().double()
    scale = gamma / torch.sqrt(var + float(bn.eps))

    w_new = w * scale.view(-1, 1, 1)
    b_new = (b - mean) * scale + beta

    fused = nn.Conv1d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    with torch.no_grad():
        fused.weight.copy_(w_new.float())
        fused.bias.copy_(b_new.float())
    return fused


class StaticSubsampler(nn.Module):
    """Static-shape subsampler using explicit precomputed masks (no dynamic arange)."""

    def __init__(self, orig: CohereAsrV2EncoderSubsamplingConv2D):
        super().__init__()
        # orig.layers: [Conv0, SiLU, DWConv1, PWConv1, SiLU, DWConv2, PWConv2, SiLU]
        self.conv0 = orig.layers[0]
        self.dw1 = orig.layers[2]
        self.pw1 = orig.layers[3]
        self.dw2 = orig.layers[5]
        self.pw2 = orig.layers[6]
        self.linear = orig.linear

    def forward(
        self,
        mel: torch.Tensor,         # [1, T_MEL, 128]
        sub_mask1: torch.Tensor,   # [1, 1, T_SUB1, 1]
        sub_mask2: torch.Tensor,   # [1, 1, T_SUB2, 1]
        sub_mask3: torch.Tensor,   # [1, 1, T_ENC, 1]
    ) -> torch.Tensor:
        # mel is already zeroed on padding frames by preprocessing
        x = mel.unsqueeze(1)  # [1, 1, T_MEL, 128]
        x = self.conv0(x) * sub_mask1
        x = _silu(x)

        x = self.dw1(x) * sub_mask2
        x = self.pw1(x) * sub_mask2
        x = _silu(x)

        x = self.dw2(x) * sub_mask3
        x = self.pw2(x) * sub_mask3
        x = _silu(x)

        # [1, 256, T_ENC, 16] -> [1, T_ENC, 4096] -> [1, T_ENC, 1280]
        x = x.transpose(1, 2).reshape(1, T_ENC, -1)
        return self.linear(x)


class StaticEncoderBlock(nn.Module):
    """Static FastConformer block with ScaledRMSNorm, explicit GLU/SiLU, and folded BN."""

    def __init__(self, orig: CohereAsrV2EncoderBlock):
        super().__init__()
        self.norm_ff1 = ScaledRMSNorm(orig.norm_feed_forward1)
        self.ff1_gate = orig.feed_forward1.gate_proj
        self.ff1_up = orig.feed_forward1.up_proj
        self.ff1_down = orig.feed_forward1.down_proj

        self.norm_attn = ScaledRMSNorm(orig.norm_self_att)
        self.q_proj = orig.self_attn.q_proj
        self.k_proj = orig.self_attn.k_proj
        self.v_proj = orig.self_attn.v_proj
        self.o_proj = orig.self_attn.o_proj
        self.q_norm = ScaledRMSNorm(orig.self_attn.q_norm)
        self.k_norm = ScaledRMSNorm(orig.self_attn.k_norm)
        self.n_heads = orig.self_attn.config.num_attention_heads
        self.head_dim = orig.self_attn.head_dim
        self.scale = float(orig.self_attn.scaling)

        self.norm_conv = ScaledRMSNorm(orig.norm_conv)
        self.pw1 = orig.conv.pointwise_conv1
        self.dw_bn = _fold_conv1d_bn(orig.conv.depthwise_conv, orig.conv.norm)
        self.pw2 = orig.conv.pointwise_conv2
        self.channels = orig.conv.pointwise_conv2.out_channels

        self.norm_ff2 = ScaledRMSNorm(orig.norm_feed_forward2)
        self.ff2_gate = orig.feed_forward2.gate_proj
        self.ff2_up = orig.feed_forward2.up_proj
        self.ff2_down = orig.feed_forward2.down_proj

    def forward(
        self,
        x: torch.Tensor,              # [1, T_ENC, 1280]
        enc_attn_mask: torch.Tensor,  # [1, 1, T_ENC, T_ENC]
        enc_conv_mask: torch.Tensor,  # [1, 1, T_ENC]
        cos: torch.Tensor,            # [1, 1, T_ENC, 160]
        sin: torch.Tensor,            # [1, 1, T_ENC, 160]
    ) -> torch.Tensor:
        # 1. Half-step FF1
        h = self.norm_ff1(x)
        h = self.ff1_down(_silu(self.ff1_gate(h)) * self.ff1_up(h))
        x = x + 0.5 * h

        # 2. Bidirectional Self-Attention with QK-Norm + RoPE
        h = self.norm_attn(x)
        q = self.q_norm(self.q_proj(h).view(1, T_ENC, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(1, T_ENC, self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(1, T_ENC, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        scores = torch.matmul(q, k.transpose(2, 3)) * self.scale + enc_attn_mask
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v).transpose(1, 2).reshape(1, T_ENC, -1)
        x = x + self.o_proj(attn_out)

        # 3. Convolution module (explicit GLU + zero-mask + folded DWConv+BN + SiLU + PWConv2)
        h = self.norm_conv(x).transpose(1, 2)  # [1, C, T_ENC]
        h = self.pw1(h)
        h_a = h[:, : self.channels, :]
        h_b = h[:, self.channels :, :]
        h = h_a * torch.sigmoid(h_b)
        h = h * enc_conv_mask
        h = _silu(self.dw_bn(h))
        h = self.pw2(h).transpose(1, 2)
        x = x + h

        # 4. Half-step FF2
        h = self.norm_ff2(x)
        h = self.ff2_down(_silu(self.ff2_gate(h)) * self.ff2_up(h))
        x = x + 0.5 * h
        return x


class EncoderStage0(nn.Module):
    """Subsampler + Encoder layers 0..7."""

    def __init__(self, model, cos: torch.Tensor, sin: torch.Tensor, end: int = 8):
        super().__init__()
        self.subsampler = StaticSubsampler(model.model.encoder.subsampler)
        self.blocks = nn.ModuleList([StaticEncoderBlock(model.model.encoder.layers[i]) for i in range(0, end)])
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, mel, sub_mask1, sub_mask2, sub_mask3, enc_attn_mask, enc_conv_mask):
        x = self.subsampler(mel, sub_mask1, sub_mask2, sub_mask3)
        for blk in self.blocks:
            x = blk(x, enc_attn_mask, enc_conv_mask, self.cos, self.sin)
        return x


class EncoderStageMid(nn.Module):
    """8-layer middle encoder stage, optionally tapping an intermediate layer output."""

    def __init__(self, model, start: int, end: int, cos: torch.Tensor, sin: torch.Tensor, tap_layer: int | None = None):
        super().__init__()
        self.start = start
        self.tap_rel = (tap_layer - start) if tap_layer is not None else -1
        self.blocks = nn.ModuleList([StaticEncoderBlock(model.model.encoder.layers[i]) for i in range(start, end)])
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x, enc_attn_mask, enc_conv_mask):
        tapped = None
        for idx, blk in enumerate(self.blocks):
            x = blk(x, enc_attn_mask, enc_conv_mask, self.cos, self.sin)
            if idx == self.tap_rel:
                tapped = x
        if tapped is not None:
            return x, tapped
        return x


class EncoderStageLast(nn.Module):
    """Layers 40..47 + out_norm + multi_modal_projector + precomputed decoder cross K/V."""

    def __init__(self, model, cos: torch.Tensor, sin: torch.Tensor, start: int = 40):
        super().__init__()
        self.blocks = nn.ModuleList([
            StaticEncoderBlock(model.model.encoder.layers[i])
            for i in range(start, len(model.model.encoder.layers))
        ])
        self.out_norm = ScaledRMSNorm(model.model.encoder.out_norm)
        self.projector = model.model.multi_modal_projector.linear

        dec_layers = model.model.decoder.layers
        self.n_dec_layers = len(dec_layers)
        self.dec_heads = model.config.decoder_config.num_attention_heads
        self.dec_head_dim = model.config.decoder_config.head_dim

        self.cross_k_projs = nn.ModuleList([dl.encoder_attn.k_proj for dl in dec_layers])
        self.cross_k_norms = nn.ModuleList([ScaledRMSNorm(dl.encoder_attn.k_norm) for dl in dec_layers])
        self.cross_v_projs = nn.ModuleList([dl.encoder_attn.v_proj for dl in dec_layers])

        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x, enc_attn_mask, enc_conv_mask):
        for blk in self.blocks:
            x = blk(x, enc_attn_mask, enc_conv_mask, self.cos, self.sin)
        x = self.out_norm(x)
        proj = self.projector(x)  # [1, T_ENC, 1024]

        ks = []
        vs = []
        for i in range(self.n_dec_layers):
            k = self.cross_k_norms[i](
                self.cross_k_projs[i](proj).view(1, T_ENC, self.dec_heads, self.dec_head_dim)
            ).transpose(1, 2)  # [1, 8, T_ENC, 128]
            v = self.cross_v_projs[i](proj).view(1, T_ENC, self.dec_heads, self.dec_head_dim).transpose(1, 2)
            ks.append(k)
            vs.append(v)
        cross_k = torch.cat(ks, dim=0)  # [8, 8, T_ENC, 128]
        cross_v = torch.cat(vs, dim=0)  # [8, 8, T_ENC, 128]
        return cross_k, cross_v


class StaticDecoderLayer(nn.Module):
    """Single-step decoder layer with GQA self-attn + precomputed cross-attn KV."""

    def __init__(self, orig_layer):
        super().__init__()
        self.input_ln = ScaledRMSNorm(orig_layer.input_layernorm)
        self.self_q_proj = orig_layer.self_attn.q_proj
        self.self_k_proj = orig_layer.self_attn.k_proj
        self.self_v_proj = orig_layer.self_attn.v_proj
        self.self_o_proj = orig_layer.self_attn.o_proj
        self.self_q_norm = ScaledRMSNorm(orig_layer.self_attn.q_norm)
        self.self_k_norm = ScaledRMSNorm(orig_layer.self_attn.k_norm)
        self.n_q_heads = orig_layer.self_attn.config.num_attention_heads
        self.n_kv_heads = orig_layer.self_attn.config.num_key_value_heads
        self.n_rep = self.n_q_heads // self.n_kv_heads
        self.head_dim = orig_layer.self_attn.head_dim
        self.scale = float(orig_layer.self_attn.scaling)

        self.post_attn_ln = ScaledRMSNorm(orig_layer.post_attention_layernorm)
        self.cross_q_proj = orig_layer.encoder_attn.q_proj
        self.cross_q_norm = ScaledRMSNorm(orig_layer.encoder_attn.q_norm)
        self.cross_o_proj = orig_layer.encoder_attn.o_proj

        self.final_ln = ScaledRMSNorm(orig_layer.final_layernorm)
        self.mlp_gate = orig_layer.mlp.gate_proj
        self.mlp_up = orig_layer.mlp.up_proj
        self.mlp_down = orig_layer.mlp.down_proj

    def forward(
        self,
        x: torch.Tensor,                # [1, 1, 1024]
        cos: torch.Tensor,              # [1, 1, 1, 128]
        sin: torch.Tensor,              # [1, 1, 1, 128]
        past_k: torch.Tensor,           # [1, 4, 512, 128]
        past_v: torch.Tensor,           # [1, 4, 512, 128]
        cross_k: torch.Tensor,          # [1, 8, T_ENC, 128]
        cross_v: torch.Tensor,          # [1, 8, T_ENC, 128]
        self_attn_mask: torch.Tensor,   # [1, 1, 1, 513]
        cross_attn_mask: torch.Tensor,  # [1, 1, 1, T_ENC]
    ):
        # 1. Self-Attention
        res = x
        h = self.input_ln(x)
        q = self.self_q_norm(self.self_q_proj(h).view(1, 1, self.n_q_heads, self.head_dim)).transpose(1, 2)
        k_new = self.self_k_norm(self.self_k_proj(h).view(1, 1, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v_new = self.self_v_proj(h).view(1, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k_new = _apply_rope(q, k_new, cos, sin)

        # Append current KV as slot 512; self_attn_mask enables [0..step-1] and [512]
        k_all = torch.cat([past_k, k_new], dim=2)  # [1, 4, 513, 128]
        v_all = torch.cat([past_v, v_new], dim=2)

        # GQA repeat (4 -> 8)
        k_rep = k_all.unsqueeze(2).expand(1, self.n_kv_heads, self.n_rep, MAX_DEC_LEN + 1, self.head_dim).reshape(
            1, self.n_q_heads, MAX_DEC_LEN + 1, self.head_dim
        )
        v_rep = v_all.unsqueeze(2).expand(1, self.n_kv_heads, self.n_rep, MAX_DEC_LEN + 1, self.head_dim).reshape(
            1, self.n_q_heads, MAX_DEC_LEN + 1, self.head_dim
        )

        scores = torch.matmul(q, k_rep.transpose(2, 3)) * self.scale + self_attn_mask
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v_rep).transpose(1, 2).reshape(1, 1, -1)
        x = res + self.self_o_proj(attn_out)

        # 2. Cross-Attention (using precomputed cross_k, cross_v)
        res = x
        h = self.post_attn_ln(x)
        cq = self.cross_q_norm(self.cross_q_proj(h).view(1, 1, self.n_q_heads, self.head_dim)).transpose(1, 2)
        c_scores = torch.matmul(cq, cross_k.transpose(2, 3)) * self.scale + cross_attn_mask
        c_probs = torch.softmax(c_scores, dim=-1)
        c_out = torch.matmul(c_probs, cross_v).transpose(1, 2).reshape(1, 1, -1)
        x = res + self.cross_o_proj(c_out)

        # 3. SwiGLU MLP
        res = x
        h = self.final_ln(x)
        h = self.mlp_down(_silu(self.mlp_gate(h)) * self.mlp_up(h))
        x = res + h

        # Return k_new/v_new in [1, 4, 128] for seq-first cache layout [512, 8, 4, 128]
        return x, k_new.squeeze(2), v_new.squeeze(2)


class StaticDecoderStep(nn.Module):
    """8-layer single-token decoder + final RMSNorm + tied lm_head."""

    def __init__(self, model):
        super().__init__()
        self.layers = nn.ModuleList([StaticDecoderLayer(dl) for dl in model.model.decoder.layers])
        self.norm = ScaledRMSNorm(model.model.decoder.norm)
        self.proj_out = model.proj_out
        self.n_layers = len(self.layers)

    def forward(
        self,
        token_emb: torch.Tensor,        # [1, 1, 1024]
        cos: torch.Tensor,              # [1, 1, 1, 128]
        sin: torch.Tensor,              # [1, 1, 1, 128]
        self_k_cache: torch.Tensor,     # [512, 8, 4, 128]
        self_v_cache: torch.Tensor,     # [512, 8, 4, 128]
        cross_k: torch.Tensor,          # [8, 8, T_ENC, 128]
        cross_v: torch.Tensor,          # [8, 8, T_ENC, 128]
        self_attn_mask: torch.Tensor,   # [1, 1, 1, 513]
        cross_attn_mask: torch.Tensor,  # [1, 1, 1, T_ENC]
    ):
        # Transpose seq-first cache [512, 8, 4, 128] -> [8, 4, 512, 128]
        k_by_layer = self_k_cache.permute(1, 2, 0, 3)
        v_by_layer = self_v_cache.permute(1, 2, 0, 3)

        x = token_emb
        new_ks = []
        new_vs = []
        for i, layer in enumerate(self.layers):
            pk = k_by_layer[i : i + 1]  # [1, 4, 512, 128]
            pv = v_by_layer[i : i + 1]
            ck = cross_k[i : i + 1]     # [1, 8, T_ENC, 128]
            cv = cross_v[i : i + 1]
            x, nk, nv = layer(x, cos, sin, pk, pv, ck, cv, self_attn_mask, cross_attn_mask)
            new_ks.append(nk)  # [1, 4, 128]
            new_vs.append(nv)

        x = self.norm(x)
        logits = self.proj_out(x).squeeze(1)  # [1, 16384]
        new_k = torch.stack(new_ks, dim=1)    # [1, 8, 4, 128]
        new_v = torch.stack(new_vs, dim=1)    # [1, 8, 4, 128]
        return logits, new_k, new_v


def _build_enc_rope(model) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = model.config.encoder_config.hidden_size // model.config.encoder_config.num_attention_heads
    base = float(model.config.encoder_config.rope_parameters["rope_theta"])
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    pos = torch.arange(T_ENC, dtype=torch.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos().float().view(1, 1, T_ENC, head_dim)
    sin = emb.sin().float().view(1, 1, T_ENC, head_dim)
    return cos, sin


def _export_one(module: nn.Module, dummy_inputs: tuple, path: str, input_names: list[str], output_names: list[str]):
    t0 = time.time()
    module.eval()
    with torch.inference_mode():
        torch.onnx.export(
            module,
            dummy_inputs,
            path,
            input_names=input_names,
            output_names=output_names,
            opset_version=14,
            do_constant_folding=True,
            dynamo=False,
        )
    mb = os.path.getsize(path) / (1024 * 1024)
    print(f"Exported {os.path.basename(path):16s}  {mb:7.1f} MB  ({time.time()-t0:.1f}s)")


def export_alignment_head(model, out_path: str):
    ah = model.alignment_head
    ctc = ah.word_timestamp_head[str(ah.config.word_timestamp_layer)]
    arrays = {
        "ctc_weight": ctc.weight.detach().float().squeeze(-1).numpy().astype(np.float16),  # [14965, 1280]
        "ctc_bias": ctc.bias.detach().float().numpy(),                                      # [14965]
        "proj_enc_w": ah.projector.encoder_projection.weight.detach().float().numpy(),
        "proj_enc_b": ah.projector.encoder_projection.bias.detach().float().numpy(),
        "proj_sub_emb": ah.projector.subframe_embeddings.detach().float().numpy(),
        "proj_mel_w": ah.projector.mel_projection.weight.detach().float().numpy(),
        "proj_mel_b": ah.projector.mel_projection.bias.detach().float().numpy(),
        "cls_w": ah.word_boundary_head.classifier.weight.detach().float().numpy(),
        "cls_b": ah.word_boundary_head.classifier.bias.detach().float().numpy(),
    }
    for i, blk in enumerate(ah.word_boundary_head.blocks):
        arrays[f"blk{i}_gn_w"] = blk.norm.weight.detach().float().numpy()
        arrays[f"blk{i}_gn_b"] = blk.norm.bias.detach().float().numpy()
        arrays[f"blk{i}_conv_w"] = blk.conv.weight.detach().float().numpy()
        arrays[f"blk{i}_conv_b"] = blk.conv.bias.detach().float().numpy()
        arrays[f"blk{i}_pw_w"] = blk.pointwise_conv.weight.detach().float().numpy()
        arrays[f"blk{i}_pw_b"] = blk.pointwise_conv.bias.detach().float().numpy()
    np.savez(out_path, **arrays)
    print(f"Exported {os.path.basename(out_path):20s}  {os.path.getsize(out_path)/(1024*1024):6.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="./weights/cohere-transcribe-2.0")
    ap.add_argument("--out-dir", default="./onnx")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    print(f"Loading FP32 model from {args.model_dir} ...")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model_dir, dtype=torch.float32)
    model.eval()
    print(f"Loaded in {time.time()-t0:.1f}s")

    # 1. Token embeddings (FP16 numpy) + alignment head
    emb = model.model.decoder.embed_tokens.weight.detach().float().numpy().astype(np.float16)
    emb_path = os.path.join(args.out_dir, "embed_tokens_fp16.npy")
    np.save(emb_path, emb)
    print(f"Exported {os.path.basename(emb_path):20s}  {os.path.getsize(emb_path)/(1024*1024):6.1f} MB  shape={emb.shape}")
    export_alignment_head(model, os.path.join(args.out_dir, "alignment_head.npz"))

    cos, sin = _build_enc_rope(model)
    d_mel = torch.zeros(1, T_MEL, N_MELS, dtype=torch.float32)
    d_m1 = torch.ones(1, 1, T_SUB1, 1, dtype=torch.float32)
    d_m2 = torch.ones(1, 1, T_SUB2, 1, dtype=torch.float32)
    d_m3 = torch.ones(1, 1, T_ENC, 1, dtype=torch.float32)
    d_h = torch.zeros(1, T_ENC, 1280, dtype=torch.float32)
    d_am = torch.zeros(1, 1, T_ENC, T_ENC, dtype=torch.float32)
    d_cm = torch.ones(1, 1, T_ENC, dtype=torch.float32)

    # 2. Encoder stages 0..5 (6 x 8 layers)
    s0 = EncoderStage0(model, cos, sin)
    _export_one(
        s0,
        (d_mel, d_m1, d_m2, d_m3, d_am, d_cm),
        os.path.join(args.out_dir, "enc_p0.onnx"),
        ["mel", "sub_mask1", "sub_mask2", "sub_mask3", "enc_attn_mask", "enc_conv_mask"],
        ["h_out"],
    )
    del s0; gc.collect()

    s1 = EncoderStageMid(model, 8, 16, cos, sin, tap_layer=8)
    _export_one(
        s1,
        (d_h, d_am, d_cm),
        os.path.join(args.out_dir, "enc_p1.onnx"),
        ["h_in", "enc_attn_mask", "enc_conv_mask"],
        ["h_out", "h_l8"],
    )
    del s1; gc.collect()

    s2 = EncoderStageMid(model, 16, 24, cos, sin, tap_layer=None)
    _export_one(
        s2,
        (d_h, d_am, d_cm),
        os.path.join(args.out_dir, "enc_p2.onnx"),
        ["h_in", "enc_attn_mask", "enc_conv_mask"],
        ["h_out"],
    )
    del s2; gc.collect()

    s3 = EncoderStageMid(model, 24, 32, cos, sin, tap_layer=24)
    _export_one(
        s3,
        (d_h, d_am, d_cm),
        os.path.join(args.out_dir, "enc_p3.onnx"),
        ["h_in", "enc_attn_mask", "enc_conv_mask"],
        ["h_out", "h_l24"],
    )
    del s3; gc.collect()

    s4 = EncoderStageMid(model, 32, 40, cos, sin, tap_layer=None)
    _export_one(
        s4,
        (d_h, d_am, d_cm),
        os.path.join(args.out_dir, "enc_p4.onnx"),
        ["h_in", "enc_attn_mask", "enc_conv_mask"],
        ["h_out"],
    )
    del s4; gc.collect()

    s5 = EncoderStageLast(model, cos, sin)
    _export_one(
        s5,
        (d_h, d_am, d_cm),
        os.path.join(args.out_dir, "enc_p5.onnx"),
        ["h_in", "enc_attn_mask", "enc_conv_mask"],
        ["cross_k", "cross_v"],
    )
    del s5; gc.collect()

    # 3. Decoder step
    dec = StaticDecoderStep(model)
    d_tok = torch.zeros(1, 1, 1024, dtype=torch.float32)
    d_cos = torch.ones(1, 1, 1, 128, dtype=torch.float32)
    d_sin = torch.zeros(1, 1, 1, 128, dtype=torch.float32)
    d_sk = torch.zeros(MAX_DEC_LEN, 8, 4, 128, dtype=torch.float32)
    d_sv = torch.zeros(MAX_DEC_LEN, 8, 4, 128, dtype=torch.float32)
    d_ck = torch.zeros(8, 8, T_ENC, 128, dtype=torch.float32)
    d_cv = torch.zeros(8, 8, T_ENC, 128, dtype=torch.float32)
    d_sam = torch.zeros(1, 1, 1, MAX_DEC_LEN + 1, dtype=torch.float32)
    d_cam = torch.zeros(1, 1, 1, T_ENC, dtype=torch.float32)

    _export_one(
        dec,
        (d_tok, d_cos, d_sin, d_sk, d_sv, d_ck, d_cv, d_sam, d_cam),
        os.path.join(args.out_dir, "dec_step.onnx"),
        ["token_emb", "cos", "sin", "self_k_cache", "self_v_cache", "cross_k", "cross_v", "self_attn_mask", "cross_attn_mask"],
        ["logits", "new_k", "new_v"],
    )
    print(f"ALL EXPORTS DONE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
