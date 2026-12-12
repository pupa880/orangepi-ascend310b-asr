"""Export static-shape, FP16-safe (ScaledLayerNorm) ONNX graph and FP32 reference
for Horizon-Labs/punctuation-restoration-small (ModernBERT-small, 140M total / 42M backbone)
targeting Ascend 310B1 (CANN 8.5.0).

Exports to <out_dir>:
  - punc_s512.onnx          (22-layer ModernBERT backbone + prediction head + classifier,
                             static seq_len=512, inputs: inputs_embeds [1,512,384], attn_mask [1,1,1,512])
  - embed_tokens_fp16.npy   ([256000, 384] FP16 pre-LayerNormed token embedding table for CPU mmap lookup)
  - runtime_config.json     (model metadata, special token IDs, id2label, seq_len)
  - tokenizer.json          (copied from weights dir for standalone deployment)

Also generates ref_pytorch.json in the project directory from the untouched upstream FP32 model.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForTokenClassification, AutoTokenizer

SEQ_LEN = 512
CHUNK_TOKENS = 400
OVERLAP_TOKENS = 50
MASK_NEG_INF = -10000.0


class ScaledLayerNorm(nn.Module):
    """FP16-safe scale-invariant LayerNorm.

    ModernBERT-small layers 11..21 have residual stream peaks around 2200..3031;
    squaring unscaled values in vanilla FP16 LayerNorm overflows 65504 to Inf/NaN.
    Scaling by row amax before mean & variance is mathematically identical and keeps
    all intermediate values strictly inside [-4, 4].
    """

    def __init__(self, orig: nn.LayerNorm):
        super().__init__()
        self.weight = nn.Parameter(orig.weight.detach().float().clone())
        self.bias = (
            nn.Parameter(orig.bias.detach().float().clone())
            if orig.bias is not None
            else None
        )
        self.sqrt_eps = float(math.sqrt(orig.eps))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
        y = x / s
        y = y - y.mean(dim=-1, keepdim=True)
        e = self.sqrt_eps / s
        inv_std = torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + e * e)
        out = (y * inv_std) * self.weight
        if self.bias is not None:
            out = out + self.bias
        return out


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class StaticModernBertLayer(nn.Module):
    """Static-shape ModernBERT encoder layer with ScaledLayerNorm and explicit SDPA."""

    def __init__(self, orig_layer, layer_idx: int, n_heads: int, head_dim: int):
        super().__init__()
        self.is_first = layer_idx == 0
        self.attention_type = orig_layer.attention_type
        self.attn_norm = (
            nn.Identity() if self.is_first else ScaledLayerNorm(orig_layer.attn_norm)
        )
        self.wqkv = orig_layer.attn.Wqkv
        self.wo = orig_layer.attn.Wo
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.scale = float(head_dim ** -0.5)

        self.mlp_norm = ScaledLayerNorm(orig_layer.mlp_norm)
        self.wi = orig_layer.mlp.Wi
        self.wo_mlp = orig_layer.mlp.Wo
        self.inter_size = orig_layer.mlp.Wo.in_features

    def forward(
        self,
        x: torch.Tensor,           # [1, S, H]
        attn_mask: torch.Tensor,   # [1, 1, 1, S] or [1, 1, S, S]
        cos: torch.Tensor,         # [1, 1, S, D]
        sin: torch.Tensor,         # [1, 1, S, D]
    ) -> torch.Tensor:
        seq_len = x.shape[1]
        h = self.attn_norm(x)
        qkv = self.wqkv(h).view(1, seq_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0, :, :].transpose(1, 2)  # [1, nh, S, D]
        k = qkv[:, :, 1, :, :].transpose(1, 2)
        v = qkv[:, :, 2, :, :].transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)

        scores = torch.matmul(q, k.transpose(2, 3)) * self.scale + attn_mask
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v).transpose(1, 2).reshape(1, seq_len, -1)
        x = x + self.wo(attn_out)

        h = self.mlp_norm(x)
        wi_out = self.wi(h)
        a = wi_out[:, :, : self.inter_size]
        g = wi_out[:, :, self.inter_size :]
        x = x + self.wo_mlp(F.gelu(a) * g)
        return x


class StaticModernBertPunc(nn.Module):
    """Static-shape ModernBERT backbone + token classification head.

    Embedding lookup + embeddings.norm are pre-applied into embed_tokens_fp16.npy on CPU.
    """

    def __init__(self, model: AutoModelForTokenClassification, seq_len: int = SEQ_LEN):
        super().__init__()
        cfg = model.config
        self.seq_len = seq_len
        n_heads = cfg.num_attention_heads
        head_dim = cfg.hidden_size // n_heads
        half_win = int(cfg.local_attention) // 2

        self.layers = nn.ModuleList(
            [
                StaticModernBertLayer(lyr, i, n_heads, head_dim)
                for i, lyr in enumerate(model.model.layers)
            ]
        )
        self.final_norm = ScaledLayerNorm(model.model.final_norm)
        self.head_dense = model.head.dense
        self.head_norm = ScaledLayerNorm(model.head.norm)
        self.classifier = model.classifier

        # Precompute RoPE tables for full & sliding attention directly from model.rotary_emb
        pos_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
        dummy = torch.zeros(1, seq_len, cfg.hidden_size, dtype=torch.float32)
        with torch.no_grad():
            cos_full, sin_full = model.model.rotary_emb(dummy, pos_ids, "full_attention")
            cos_slide, sin_slide = model.model.rotary_emb(dummy, pos_ids, "sliding_attention")
        self.register_buffer("cos_full", cos_full.float().unsqueeze(1))    # [1, 1, S, D]
        self.register_buffer("sin_full", sin_full.float().unsqueeze(1))
        self.register_buffer("cos_slide", cos_slide.float().unsqueeze(1))
        self.register_buffer("sin_slide", sin_slide.float().unsqueeze(1))

        # Static bidirectional sliding-window band mask: |i - j| <= local_attention // 2
        idx = torch.arange(seq_len)
        band = (idx[:, None] - idx[None, :]).abs() <= half_win
        band_mask = torch.where(
            band,
            torch.zeros(seq_len, seq_len, dtype=torch.float32),
            torch.full((seq_len, seq_len), MASK_NEG_INF, dtype=torch.float32),
        ).view(1, 1, seq_len, seq_len)
        self.register_buffer("band_mask", band_mask)

    def forward(
        self,
        inputs_embeds: torch.Tensor,  # [1, S, 384]
        attn_mask: torch.Tensor,      # [1, 1, 1, S]  (0.0 valid, -10000.0 pad)
    ) -> torch.Tensor:
        full_mask = attn_mask
        sliding_mask = attn_mask + self.band_mask  # [1, 1, S, S], values in {0, -10000, -20000}

        x = inputs_embeds
        for lyr in self.layers:
            if lyr.attention_type == "full_attention":
                x = lyr(x, full_mask, self.cos_full, self.sin_full)
            else:
                x = lyr(x, sliding_mask, self.cos_slide, self.sin_slide)

        x = self.final_norm(x)
        x = self.head_norm(F.gelu(self.head_dense(x)))
        logits = self.classifier(x)  # [1, S, 6]
        return logits


REFERENCE_SAMPLES = {
    "zh_sub7": (
        "就核心来说就是要保护演员的表演能量表演能量是什么呢其实非常简单你自己做一个测试啊就知道了"
        "尝试把眼睛闭上然后做一个忽然睁开眼睛的动作呀这个动作一定要充满能量是让对方感到你的亢奋感到激动的东西"
        "有一种什么感觉呢像是我想到了一个能得诺贝尔奖的想法或者是我想出了一句能成为千古名句的诗"
        "要有这样一种情绪啊迸发出来在你睁开眼睛的这一瞬间啊迸发出来然后呢一二三闭上眼睛然后再猛地睁开眼睛"
        "然后再一二三闭上眼睛就是这样不断重复啊你可以感受一下你是重复到第几次的时候发现自己提不起那个能量了"
        "或者你可以把你的测试啊录下来录一个视频在视频回放里观察一下你是在第几次的时候脸上传达出来的那种能量开始后劲不足了"
    ),
    "zh_short": "今天天气很好我们去公园散步吧你觉得怎么样",
    "en": (
        "hello how are you today i hope everything is fine what are your plans for the weekend "
        "we could go hiking or just stay home and watch a movie"
    ),
    "ja": "今日はいい天気ですね公園へ散歩に行きませんか明日は雨が降るそうですだから今のうちに出かけましょう",
    "mixed_zh_en": (
        "今天我们来聊一下 Ascend 310B1 上的语音识别部署其实最大的问题不是算力而是内存和标点稳定性"
        "你们有没有遇到过类似的情况呢"
    ),
    # Multi-window (>400 tokens) stress test covering overlapping chunk stitching
    "zh_multi_window": (
        "就核心来说就是要保护演员的表演能量表演能量是什么呢其实非常简单你自己做一个测试啊就知道了"
        "尝试把眼睛闭上然后做一个忽然睁开眼睛的动作呀这个动作一定要充满能量是让对方感到你的亢奋感到激动的东西"
        "有一种什么感觉呢像是我想到了一个能得诺贝尔奖的想法或者是我想出了一句能成为千古名句的诗"
        "要有这样一种情绪啊迸发出来在你睁开眼睛的这一瞬间啊迸发出来然后呢一二三闭上眼睛然后再猛地睁开眼睛"
        "然后再一二三闭上眼睛就是这样不断重复啊你可以感受一下你是重复到第几次的时候发现自己提不起那个能量了"
        "或者你可以把你的测试啊录下来录一个视频在视频回放里观察一下你是在第几次的时候脸上传达出来的那种能量开始后劲不足了"
        "这其实就是所谓的表演能量这就是为什么我们不希望演员在剧组的日常生活中啊消耗掉太多的精神能量"
        "所以主要演员有两个助理啊有生活助理啊其实都是正常现象如果没有的话制片组就要尽可能照顾好演员的状态"
        "都是为了演员最后能交出好活当然我显然并不是说演员就应该带一个警卫排全天候跟着你是在演戏不是要去智取威虎山"
        "你也取不了啊梁家辉在那儿等着呢而且梁家辉并不是真的一个人坐高铁啊他的工作人员只是临时走开了而已"
        "理解了这个概念之后呢你就知道为什么很多时候导演拍一些耗能的戏啊拍个三五遍就差不多了因为再尝试啊也没有意义"
        "除非明天再来啊就拍几十条那种我觉得是没用的因为两条三条拍没有就没有就是没有你就回去想办法改剧本改到他能演为止"
        "那当然有一种特殊情况就是导演故意要利用你的能量耗尽的状态啊比如在很多经典电影的拍摄花絮里导演一直不喊卡"
        "一直等到演员彻底耗尽精力露出最真实最粗粝没有滤镜包装的反应这种状态往往能拍出意想不到的神来之笔"
        "但是在绝大多数正常的影视拍摄现场里保护演员的表演能量依然是整个剧组最重要的生产管理原则之一"
    ),
}


def build_reference(model, tok, model_dir: str) -> dict:
    """Run the untouched upstream PyTorch FP32 model + official punctuate.py logic."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("upstream_punctuate", os.path.join(model_dir, "punctuate.py"))
    up = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(up)

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    refs = {}
    with torch.inference_mode():
        for name, raw_text in REFERENCE_SAMPLES.items():
            clean = up.re.sub(r"\s+", " ", up.strip_marks(raw_text)).strip()
            enc = tok(clean, return_offsets_mapping=True, add_special_tokens=False)
            ids, offs = enc["input_ids"], enc["offset_mapping"]
            token_labels = []
            start = 0
            n_windows = 0
            while start < len(ids):
                end = min(len(ids), start + CHUNK_TOKENS)
                x = torch.tensor([[tok.cls_token_id] + ids[start:end] + [tok.sep_token_id]], dtype=torch.long)
                logits = model(input_ids=x).logits[0, 1:-1]
                preds = logits.argmax(-1).tolist()
                keep_to = end if end == len(ids) else end - OVERLAP_TOKENS
                token_labels.extend(preds[: keep_to - start])
                n_windows += 1
                if end == len(ids):
                    break
                start = keep_to
            assert len(token_labels) == len(ids)

            # Reconstruct punctuated text using exact upstream punctuate.py rule
            out_map = {}
            for k, lab_id in enumerate(token_labels):
                s, e = offs[k]
                if e > s:
                    out_map[e] = id2label[lab_id]
            res, prev = [], 0
            for e in sorted(out_map):
                lab = out_map[e]
                if lab == "0" or not (e == len(clean) or clean[e] == " " or up.CJK.match(clean[e - 1])):
                    continue
                res.append(clean[prev:e] + up.mark_for(lab, clean[e - 1]))
                prev = e
            punctuated = "".join(res) + clean[prev:]

            refs[name] = {
                "input": raw_text,
                "n_tokens": len(ids),
                "n_windows": n_windows,
                "token_label_ids": token_labels,
                "output": punctuated,
            }
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="./weights/punctuation-restoration-small")
    ap.add_argument("--out-dir", default="./onnx")
    ap.add_argument("--seq-len", type=int, default=SEQ_LEN)
    ap.add_argument("--ref-out", default="./ref_pytorch.json")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    base_dir = Path(args.out_dir).resolve().parent

    t0 = time.time()
    print(f"Loading FP32 model from {args.model_dir} ...")
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir, dtype=torch.float32).eval()
    print(f"Loaded in {time.time() - t0:.2f}s")

    # 1. Generate independent FP32 reference BEFORE wrapping
    print("Generating independent FP32 reference ...")
    refs = build_reference(model, tok, args.model_dir)
    with open(args.ref_out, "w", encoding="utf-8") as f:
        json.dump(refs, f, ensure_ascii=False, indent=2)
    print(f"Saved {args.ref_out} ({len(refs)} samples)")
    for k, v in refs.items():
        print(f"  [{k:15s}] tokens={v['n_tokens']:3d} windows={v['n_windows']} | {v['output'][:80]}")

    # 2. Export pre-LayerNormed token embeddings [256000, 384] FP16
    with torch.no_grad():
        emb_w = model.model.embeddings.tok_embeddings.weight.detach().float()
        emb_normed = model.model.embeddings.norm(emb_w).numpy().astype(np.float16)
    emb_path = os.path.join(args.out_dir, "embed_tokens_fp16.npy")
    np.save(emb_path, emb_normed)
    # Also place top-level copy in model_home for uniform deployment layout
    shutil.copy2(emb_path, os.path.join(base_dir, "embed_tokens_fp16.npy"))
    print(
        f"Exported embed_tokens_fp16.npy  {os.path.getsize(emb_path)/1048576:.1f} MB  "
        f"shape={emb_normed.shape} max_abs={np.abs(emb_normed).max():.2f}"
    )

    # Copy tokenizer.json + write runtime_config.json
    shutil.copy2(os.path.join(args.model_dir, "tokenizer.json"), os.path.join(args.out_dir, "tokenizer.json"))
    shutil.copy2(os.path.join(args.model_dir, "tokenizer.json"), os.path.join(base_dir, "tokenizer.json"))
    runtime_cfg = {
        "model_id": "Horizon-Labs/punctuation-restoration-small",
        "revision": "23399c0377ed6202a3b8a79265087db6f92bafc8",
        "seq_len": args.seq_len,
        "chunk_tokens": CHUNK_TOKENS,
        "overlap_tokens": OVERLAP_TOKENS,
        "hidden_size": int(model.config.hidden_size),
        "num_labels": int(model.config.num_labels),
        "cls_token_id": int(tok.cls_token_id),
        "sep_token_id": int(tok.sep_token_id),
        "pad_token_id": int(tok.pad_token_id),
        "id2label": {str(k): v for k, v in model.config.id2label.items()},
        "mask_neg_inf": MASK_NEG_INF,
    }
    for dst in (os.path.join(args.out_dir, "runtime_config.json"), os.path.join(base_dir, "runtime_config.json")):
        with open(dst, "w", encoding="utf-8") as f:
            json.dump(runtime_cfg, f, ensure_ascii=False, indent=2)

    # 3. Build static FP32 module and verify against untouched upstream model BEFORE export
    static_mod = StaticModernBertPunc(model, seq_len=args.seq_len).eval()
    ref_logits_cache: dict[str, tuple[list[int], torch.Tensor]] = {}
    print("\nVerifying StaticModernBertPunc (FP32) vs untouched upstream model ...")
    with torch.inference_mode():
        for name in ("zh_sub7", "zh_short", "en", "ja", "mixed_zh_en"):
            txt = refs[name]["input"]
            ids = [tok.cls_token_id] + tok(txt, add_special_tokens=False)["input_ids"] + [tok.sep_token_id]
            L = len(ids)
            ref_logits = model(input_ids=torch.tensor([ids], dtype=torch.long)).logits[0]  # [L, 6]
            ref_logits_cache[name] = (ids, ref_logits)

            padded_ids = ids + [tok.pad_token_id] * (args.seq_len - L)
            inp_emb = torch.from_numpy(emb_normed[padded_ids].astype(np.float32)).unsqueeze(0)
            am = torch.full((1, 1, 1, args.seq_len), MASK_NEG_INF, dtype=torch.float32)
            am[0, 0, 0, :L] = 0.0
            out_logits = static_mod(inp_emb, am)[0, :L]
            max_diff = float((out_logits - ref_logits).abs().max().item())
            agree = int((out_logits.argmax(-1) == ref_logits.argmax(-1)).sum().item())
            print(f"  [{name:11s}] FP32 max_abs_diff={max_diff:.5f}  label_agree={agree}/{L}")
            assert agree == L, f"Static FP32 diverged on {name}!"

    # 4. Export static ONNX
    onnx_name = f"punc_s{args.seq_len}.onnx"
    onnx_path = os.path.join(args.out_dir, onnx_name)
    d_emb = torch.zeros(1, args.seq_len, model.config.hidden_size, dtype=torch.float32)
    d_am = torch.zeros(1, 1, 1, args.seq_len, dtype=torch.float32)
    t_exp = time.time()
    with torch.inference_mode():
        torch.onnx.export(
            static_mod,
            (d_emb, d_am),
            onnx_path,
            input_names=["inputs_embeds", "attn_mask"],
            output_names=["logits"],
            opset_version=14,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"\nExported {onnx_name}  {os.path.getsize(onnx_path)/1048576:.1f} MB  ({time.time()-t_exp:.1f}s)")

    # 5. Simulate pure FP16 execution (checking zero NaN even on padding rows & short/long inputs)
    print("\nVerifying pure FP16 numerical stability (ScaledLayerNorm) ...")
    static_fp16 = static_mod.half().eval()
    with torch.inference_mode():
        for name, (ids, ref_logits) in ref_logits_cache.items():
            L = len(ids)
            padded_ids = ids + [tok.pad_token_id] * (args.seq_len - L)
            inp_emb = torch.from_numpy(emb_normed[padded_ids]).unsqueeze(0)  # fp16
            am = torch.full((1, 1, 1, args.seq_len), MASK_NEG_INF, dtype=torch.float16)
            am[0, 0, 0, :L] = 0.0
            out_full = static_fp16(inp_emb, am)[0]
            has_nan = bool(torch.isnan(out_full).any().item() or torch.isinf(out_full).any().item())
            out_valid = out_full[:L].float()
            max_diff = float((out_valid - ref_logits).abs().max().item())
            agree = int((out_valid.argmax(-1) == ref_logits.argmax(-1)).sum().item())
            print(f"  [{name:11s}] FP16 has_nan={has_nan} max_abs_diff={max_diff:.4f} label_agree={agree}/{L}")
            assert not has_nan, f"FP16 NaN/Inf detected on {name}!"

    print(f"\nALL EXPORTS DONE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
