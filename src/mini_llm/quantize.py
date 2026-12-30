"""From-scratch per-channel symmetric INT8 quantization and self-contained checkpoints.

Quantization strategy (Option 2A — pure PyTorch, zero C++ extensions):
- Every Transformer linear layer becomes `QuantizedLinear` storing int8 weights + fp16 per-channel scales.
- Token embedding & lm_head become a single shared `QuantizedTiedEmbedding` (preserving true weight tying).
- RMSNorm weights stay in float32 for numerical stability.
- Checkpoints embed plain primitive configs + tokenizer JSON so `torch.load(..., weights_only=True)`
  works cleanly and a single `.pt` file runs standalone on any low-spec PC.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.config import ModelConfig
from mini_llm.model import MiniLLM, TransformerBlock
from mini_llm.tokenizer import BPETokenizer

QUANT_NONE = "none"
QUANT_INT8 = "int8_per_channel"
CHECKPOINT_FORMAT_VERSION = 1


def quantize_per_channel_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel (per-row) INT8 quantization with zero-row guard."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    w_fp32 = weight.detach().to(device="cpu", dtype=torch.float32)
    max_abs = w_fp32.abs().amax(dim=1)
    # Clamp above fp16 subnormal floor so scale never underflows to 0.0 on zero rows
    scale_fp16 = (max_abs / 127.0).clamp_min(1e-5).to(torch.float16)
    scale_safe = scale_fp16.float().unsqueeze(1)
    w_q = torch.round(torch.clamp(w_fp32 / scale_safe, -127.0, 127.0)).to(torch.int8)
    return w_q.contiguous(), scale_fp16.contiguous()


class QuantizedLinear(nn.Module):
    """Weight-only per-channel symmetric INT8 linear layer written from scratch."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_q", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scale", torch.ones((out_features,), dtype=torch.float16))

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> QuantizedLinear:
        if linear.bias is not None:
            raise ValueError("QuantizedLinear expects bias=False linear layers")
        layer = cls(linear.in_features, linear.out_features)
        w_q, scale = quantize_per_channel_int8(linear.weight)
        layer.weight_q.copy_(w_q)
        layer.scale.copy_(scale)
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight_q.to(dtype=x.dtype) * self.scale.to(dtype=x.dtype).unsqueeze(1)
        return F.linear(x, weight)


class QuantizedTiedEmbedding(nn.Module):
    """Single INT8 buffer shared by token embedding lookup and output lm_head projection."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.register_buffer("weight_q", torch.zeros((vocab_size, d_model), dtype=torch.int8))
        self.register_buffer("scale", torch.ones((vocab_size,), dtype=torch.float16))

    @classmethod
    def from_embedding(cls, embedding: nn.Embedding) -> QuantizedTiedEmbedding:
        layer = cls(embedding.num_embeddings, embedding.embedding_dim)
        w_q, scale = quantize_per_channel_int8(embedding.weight)
        layer.weight_q.copy_(w_q)
        layer.scale.copy_(scale)
        return layer

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Dequantize only the indexed rows (tiny memory footprint)
        rows_q = F.embedding(input_ids, self.weight_q)
        rows_s = F.embedding(input_ids, self.scale.unsqueeze(1))
        return rows_q.float() * rows_s.float()

    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        weight = self.weight_q.to(dtype=hidden.dtype) * self.scale.to(dtype=hidden.dtype).unsqueeze(1)
        return F.linear(hidden, weight)


def create_empty_quantized_model(config: ModelConfig) -> MiniLLM:
    """Build a MiniLLM skeleton with QuantizedLinear & QuantizedTiedEmbedding modules."""
    model = MiniLLM(config)
    model._tied_quantized_emb = QuantizedTiedEmbedding(config.vocab_size, config.d_model)
    model.tok_emb = None
    model.lm_head = None

    for block in model.blocks:
        assert isinstance(block, TransformerBlock)
        block.attn.w_q = QuantizedLinear(config.d_model, config.n_heads * config.head_dim)  # type: ignore[assignment]
        block.attn.w_k = QuantizedLinear(config.d_model, config.n_kv_heads * config.head_dim)  # type: ignore[assignment]
        block.attn.w_v = QuantizedLinear(config.d_model, config.n_kv_heads * config.head_dim)  # type: ignore[assignment]
        block.attn.w_o = QuantizedLinear(config.n_heads * config.head_dim, config.d_model)  # type: ignore[assignment]
        block.mlp.w_gate = QuantizedLinear(config.d_model, config.d_ff)  # type: ignore[assignment]
        block.mlp.w_up = QuantizedLinear(config.d_model, config.d_ff)  # type: ignore[assignment]
        block.mlp.w_down = QuantizedLinear(config.d_ff, config.d_model)  # type: ignore[assignment]

    return model


def quantize_model_int8(model: MiniLLM) -> MiniLLM:
    """Convert an FP32 MiniLLM into a per-channel INT8 MiniLLM (preserving weight tying)."""
    if model._tied_quantized_emb is not None:
        raise ValueError("Model is already quantized")
    assert model.tok_emb is not None

    q_model = create_empty_quantized_model(model.config)
    q_model._tied_quantized_emb = QuantizedTiedEmbedding.from_embedding(model.tok_emb)
    q_model.final_norm.weight.data.copy_(model.final_norm.weight.detach().float().cpu())

    for src_blk, dst_blk in zip(model.blocks, q_model.blocks, strict=True):
        assert isinstance(src_blk, TransformerBlock) and isinstance(dst_blk, TransformerBlock)
        dst_blk.attn_norm.weight.data.copy_(src_blk.attn_norm.weight.detach().float().cpu())
        dst_blk.mlp_norm.weight.data.copy_(src_blk.mlp_norm.weight.detach().float().cpu())
        if src_blk.attn.q_norm is not None and dst_blk.attn.q_norm is not None:
            dst_blk.attn.q_norm.weight.data.copy_(src_blk.attn.q_norm.weight.detach().float().cpu())
        if src_blk.attn.k_norm is not None and dst_blk.attn.k_norm is not None:
            dst_blk.attn.k_norm.weight.data.copy_(src_blk.attn.k_norm.weight.detach().float().cpu())

        dst_blk.attn.w_q = QuantizedLinear.from_linear(src_blk.attn.w_q)  # type: ignore[assignment]
        dst_blk.attn.w_k = QuantizedLinear.from_linear(src_blk.attn.w_k)  # type: ignore[assignment]
        dst_blk.attn.w_v = QuantizedLinear.from_linear(src_blk.attn.w_v)  # type: ignore[assignment]
        dst_blk.attn.w_o = QuantizedLinear.from_linear(src_blk.attn.w_o)  # type: ignore[assignment]

        dst_blk.mlp.w_gate = QuantizedLinear.from_linear(src_blk.mlp.w_gate)  # type: ignore[assignment]
        dst_blk.mlp.w_up = QuantizedLinear.from_linear(src_blk.mlp.w_up)  # type: ignore[assignment]
        dst_blk.mlp.w_down = QuantizedLinear.from_linear(src_blk.mlp.w_down)  # type: ignore[assignment]

    q_model.eval()
    return q_model


@dataclass
class LoadedCheckpoint:
    """Self-contained checkpoint bundle restored safely via weights_only=True."""

    model: MiniLLM
    config: ModelConfig
    tokenizer: BPETokenizer
    stage: str
    quantization: str
    train_state: dict[str, Any] | None = None
    system_prompt: str | None = None


def save_checkpoint(
    path: str | Path,
    model: MiniLLM,
    tokenizer: BPETokenizer,
    stage: str,
    quantization: str | None = None,
    train_state: dict[str, Any] | None = None,
    system_prompt: str | None = None,
) -> Path:
    """Save a self-contained, weights_only=True compatible checkpoint."""
    inferred_quant = QUANT_INT8 if model._tied_quantized_emb is not None else QUANT_NONE
    quant_mode = inferred_quant if quantization is None else quantization

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    # Save weights on CPU to keep checkpoint device-independent across CUDA/MPS/CPU
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "stage": str(stage),
        "quantization": str(quant_mode),
        "model_config": model.config.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "model_state": cpu_state,
    }
    if system_prompt is not None:
        payload["system_prompt"] = str(system_prompt)
    if train_state is not None:
        payload["train_state"] = train_state

    # Atomic replace via temp file prevents corrupt checkpoints on Ctrl+C / power loss
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target)
    return target


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    load_train_state: bool = False,
) -> LoadedCheckpoint:
    """Load a self-contained checkpoint safely using torch.load(..., weights_only=True)."""
    target_device = torch.device(device)
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)

    version = int(payload.get("format_version", 0))
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format_version={version}")

    config = ModelConfig.from_dict(payload["model_config"])
    tokenizer = BPETokenizer.from_dict(payload["tokenizer"])
    stage = str(payload["stage"])
    quantization = str(payload.get("quantization", QUANT_NONE))

    if quantization == QUANT_INT8:
        model = create_empty_quantized_model(config)
    elif quantization == QUANT_NONE:
        model = MiniLLM(config)
    else:
        raise ValueError(f"Unsupported quantization mode '{quantization}'")

    model.load_state_dict(payload["model_state"])
    model.to(target_device)

    train_state = payload.get("train_state") if load_train_state else None
    raw_sp = payload.get("system_prompt")
    system_prompt = str(raw_sp) if raw_sp is not None else None
    return LoadedCheckpoint(
        model=model,
        config=config,
        tokenizer=tokenizer,
        stage=stage,
        quantization=quantization,
        train_state=train_state,
        system_prompt=system_prompt,
    )
