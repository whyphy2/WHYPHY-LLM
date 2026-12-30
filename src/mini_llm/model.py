"""Memory-efficient modern Decoder-only Transformer written from scratch in PyTorch.

Architecture highlights:
- RMSNorm (Pre-Norm, bias-free)
- Real-valued RoPE (cos/sin rotate_half, 100% Apple MPS / CUDA / CPU safe)
- Grouped-Query Attention (GQA) with KV-cache and dual-path execution:
    * Fast path: F.scaled_dot_product_attention (memory-efficient training & decode)
    * Educational / inspection path: explicit QK^T / sqrt(d_k) + causal mask + softmax
- SwiGLU feed-forward network (bias-free)
- Weight tying between token embeddings and output lm_head (preserved in INT8 mode)
- Optional gradient checkpointing for ultra-low-RAM training
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint_fn

from mini_llm.config import ModelConfig


class TiedEmbeddingBackend(Protocol):
    """Protocol implemented by QuantizedTiedEmbedding so FP32 and INT8 share forward()."""

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor: ...

    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor: ...


@dataclass
class ModelOutput:
    """Structured output returned by MiniLLM.forward."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None
    attentions: list[torch.Tensor] | None = None


class KVCache:
    """Per-layer Key/Value cache for fast O(1)-per-step autoregressive generation."""

    def __init__(self, n_layers: int) -> None:
        self.keys: list[torch.Tensor | None] = [None] * n_layers
        self.values: list[torch.Tensor | None] = [None] * n_layers

    @property
    def seq_len(self) -> int:
        first = self.keys[0]
        return 0 if first is None else int(first.size(2))

    def update(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev_k = self.keys[layer_idx]
        prev_v = self.values[layer_idx]
        if prev_k is None or prev_v is None:
            k_all, v_all = k_new, v_new
        else:
            k_all = torch.cat([prev_k, k_new], dim=2)
            v_all = torch.cat([prev_v, v_new], dim=2)
        self.keys[layer_idx] = k_all
        self.values[layer_idx] = v_all
        return k_all, v_all

    def memory_bytes(self) -> int:
        total = 0
        for tensor in (*self.keys, *self.values):
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        return total


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no mean subtraction, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms * self.weight.float()).to(orig_dtype)


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute real-valued cosine and sine tables for Rotary Position Embeddings."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
    return angles.cos(), angles.sin()


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start_pos: int = 0,
) -> torch.Tensor:
    """Apply real-valued RoPE rotation to Q or K tensor of shape (B, n_heads, T, head_dim)."""
    seq_len = x.size(2)
    half = x.size(-1) // 2
    cos_slice = cos[start_pos : start_pos + seq_len].to(device=x.device, dtype=x.dtype)
    sin_slice = sin[start_pos : start_pos + seq_len].to(device=x.device, dtype=x.dtype)
    # Broadcast across (batch, heads)
    cos_slice = cos_slice.unsqueeze(0).unsqueeze(0)  # (1, 1, T, half)
    sin_slice = sin_slice.unsqueeze(0).unsqueeze(0)

    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated_1 = x1 * cos_slice - x2 * sin_slice
    rotated_2 = x2 * cos_slice + x1 * sin_slice
    return torch.cat([rotated_1, rotated_2], dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads (B, n_kv_heads, T, head_dim) -> (B, n_heads, T, head_dim)."""
    if n_rep == 1:
        return x
    bsz, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x.unsqueeze(2)
        .expand(bsz, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(bsz, n_kv_heads * n_rep, seq_len, head_dim)
    )


class CausalGroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention with KV-cache and dual-path execution."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout = config.dropout

        self.w_q = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)
        self.q_norm: RMSNorm | None = (
            RMSNorm(self.head_dim, eps=config.norm_eps) if config.qk_norm else None
        )
        self.k_norm: RMSNorm | None = (
            RMSNorm(self.head_dim, eps=config.norm_eps) if config.qk_norm else None
        )

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
        return_attentions: bool = False,
        manual_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = x.shape

        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, rope_cos, rope_sin, start_pos=start_pos)
        k = apply_rope(k, rope_cos, rope_sin, start_pos=start_pos)

        if kv_cache is not None:
            k, v = kv_cache.update(layer_idx, k, v)

        # Expand shared KV heads to match Query heads
        k_full = _repeat_kv(k, self.n_rep)
        v_full = _repeat_kv(v, self.n_rep)
        t_k = k_full.size(2)

        attn_weights_out: torch.Tensor | None = None
        dropout_p = self.dropout if self.training else 0.0

        if return_attentions or manual_attn:
            # Explicit educational attention path: QK^T / sqrt(d_k) + causal mask + softmax @ V
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k_full.transpose(-2, -1)) * scale
            if seq_len > 1:
                q_pos = torch.arange(start_pos, start_pos + seq_len, device=x.device)
                k_pos = torch.arange(0, t_k, device=x.device)
                future_mask = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
                scores = scores.masked_fill(future_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn_probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
            if return_attentions:
                attn_weights_out = attn_probs.detach()
            if dropout_p > 0.0:
                attn_probs = F.dropout(attn_probs, p=dropout_p, training=True)
            out = torch.matmul(attn_probs, v_full)
        else:
            # Fast memory-efficient SDPA path (fused kernel on CUDA/MPS/CPU)
            if seq_len == t_k and start_pos == 0:
                out = F.scaled_dot_product_attention(
                    q, k_full, v_full, is_causal=True, dropout_p=dropout_p
                )
            elif seq_len == 1:
                # Single-token cached decode attends to all past keys 0..t_k-1
                out = F.scaled_dot_product_attention(
                    q, k_full, v_full, is_causal=False, dropout_p=dropout_p
                )
            else:
                q_pos = torch.arange(start_pos, start_pos + seq_len, device=x.device)
                k_pos = torch.arange(0, t_k, device=x.device)
                keep_mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
                out = F.scaled_dot_product_attention(
                    q, k_full, v_full, attn_mask=keep_mask, is_causal=False, dropout_p=dropout_p
                )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        out = self.w_o(out)
        if dropout_p > 0.0:
            out = F.dropout(out, p=dropout_p, training=True)
        return out, attn_weights_out


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward network (bias-free)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.dropout = config.dropout
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        if self.dropout > 0.0 and self.training:
            out = F.dropout(out, p=self.dropout, training=True)
        return out


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer decoder block with GQA and SwiGLU."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalGroupedQueryAttention(config)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mlp = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
        return_attentions: bool = False,
        manual_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, attn_weights = self.attn(
            self.attn_norm(x),
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            start_pos=start_pos,
            return_attentions=return_attentions,
            manual_attn=manual_attn,
        )
        x = x + attn_out
        x = x + self.mlp(self.mlp_norm(x))
        return x, attn_weights


class MiniLLM(nn.Module):
    """Memory-efficient modern Decoder-only Language Model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb: nn.Embedding | None = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head: nn.Linear | None = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self._tied_quantized_emb: nn.Module | None = None

        # Weight tying: share embedding matrix directly with lm_head
        self.lm_head.weight = self.tok_emb.weight

        # Non-persistent RoPE buffers (recomputed deterministically on construction)
        rope_cos, rope_sin = precompute_rope_freqs(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        self.grad_checkpoint = False
        self._init_weights()

    def _init_weights(self) -> None:
        residual_std = 0.02 / math.sqrt(2.0 * self.config.n_layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        for block in self.blocks:
            assert isinstance(block, TransformerBlock)
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=residual_std)

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._tied_quantized_emb is not None:
            return self._tied_quantized_emb.embed(input_ids)  # type: ignore[operator]
        assert self.tok_emb is not None
        return self.tok_emb(input_ids)

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self._tied_quantized_emb is not None:
            return self._tied_quantized_emb.lm_head(hidden)  # type: ignore[operator]
        assert self.lm_head is not None
        return self.lm_head(hidden)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int | None = None,
        return_attentions: bool = False,
        manual_attn: bool = False,
    ) -> ModelOutput:
        _, seq_len = input_ids.shape
        pos = (kv_cache.seq_len if kv_cache is not None else 0) if start_pos is None else start_pos
        if pos + seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length ({pos + seq_len}) exceeds max_seq_len ({self.config.max_seq_len})"
            )

        x = self._embed_tokens(input_ids)
        if self.config.dropout > 0.0 and self.training:
            x = F.dropout(x, p=self.config.dropout, training=True)

        attentions: list[torch.Tensor] | None = [] if return_attentions else None
        use_ckpt = (
            self.grad_checkpoint
            and self.training
            and kv_cache is None
            and not return_attentions
        )

        for layer_idx, block in enumerate(self.blocks):
            if use_ckpt:
                def _run_block(h: torch.Tensor, blk: nn.Module = block, idx: int = layer_idx) -> torch.Tensor:
                    out_h, _ = blk(
                        h,
                        rope_cos=self.rope_cos,
                        rope_sin=self.rope_sin,
                        kv_cache=None,
                        layer_idx=idx,
                        start_pos=pos,
                        return_attentions=False,
                        manual_attn=manual_attn,
                    )
                    return out_h

                x = grad_checkpoint_fn(_run_block, x, use_reentrant=False)
            else:
                x, attn_weights = block(
                    x,
                    rope_cos=self.rope_cos,
                    rope_sin=self.rope_sin,
                    kv_cache=kv_cache,
                    layer_idx=layer_idx,
                    start_pos=pos,
                    return_attentions=return_attentions,
                    manual_attn=manual_attn,
                )
                if attentions is not None and attn_weights is not None:
                    attentions.append(attn_weights)

        x = self.final_norm(x)
        logits = self._project_logits(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return ModelOutput(logits=logits, loss=loss, attentions=attentions)

    def create_kv_cache(self) -> KVCache:
        return KVCache(self.config.n_layers)

    def count_parameters(self) -> int:
        """Count unique trainable parameters (and quantized int8 weight elements if quantized)."""
        seen: set[int] = set()
        total = 0
        for param in self.parameters():
            pid = id(param)
            if pid not in seen:
                seen.add(pid)
                total += param.numel()
        for name, buf in self.named_buffers():
            if name.endswith("weight_q"):
                bid = id(buf)
                if bid not in seen:
                    seen.add(bid)
                    total += buf.numel()
        return total

    def weight_memory_bytes(self) -> int:
        """Exact byte size of all unique parameters and persistent model weight/scale buffers."""
        seen: set[int] = set()
        total = 0
        for param in self.parameters():
            pid = id(param)
            if pid not in seen:
                seen.add(pid)
                total += param.numel() * param.element_size()
        for name, buf in self.named_buffers():
            if name in {"rope_cos", "rope_sin"}:
                continue
            bid = id(buf)
            if bid not in seen:
                seen.add(bid)
                total += buf.numel() * buf.element_size()
        return total
