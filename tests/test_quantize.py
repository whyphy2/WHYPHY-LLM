"""Unit tests for from-scratch INT8 quantization and weights_only=True checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from mini_llm.config import get_preset
from mini_llm.device import set_seed
from mini_llm.model import MiniLLM
from mini_llm.quantize import (
    QUANT_INT8,
    QUANT_NONE,
    load_checkpoint,
    quantize_model_int8,
    quantize_per_channel_int8,
    save_checkpoint,
)
from mini_llm.tokenizer import BPETokenizer


def test_zero_row_quantization_produces_exact_zero_no_nan() -> None:
    w = torch.randn(8, 16)
    w[0].zero_()
    w[5].zero_()
    w_q, scale = quantize_per_channel_int8(w)
    assert torch.isfinite(scale.float()).all().item()
    assert (scale.float() > 0).all().item()
    reconstructed = w_q.float() * scale.float().unsqueeze(1)
    assert torch.isfinite(reconstructed).all().item()
    assert torch.equal(reconstructed[0], torch.zeros(16))
    assert torch.equal(reconstructed[5], torch.zeros(16))


def test_int8_preserves_weight_tying_and_shrinks_memory_4x() -> None:
    set_seed(42)
    for preset_name, max_int8_mb in [("micro", 0.6), ("tiny", 5.6), ("small", 15.1)]:
        cfg, _, _ = get_preset(preset_name)
        fp32_model = MiniLLM(cfg).eval()
        q_model = quantize_model_int8(fp32_model)

        assert q_model.tok_emb is None
        assert q_model.lm_head is None
        assert q_model._tied_quantized_emb is not None
        assert q_model.count_parameters() == fp32_model.count_parameters()

        fp32_bytes = fp32_model.weight_memory_bytes()
        int8_bytes = q_model.weight_memory_bytes()
        compression = fp32_bytes / int8_bytes
        assert 3.7 <= compression <= 4.05, f"{preset_name}: compression={compression:.2f}x"
        assert (int8_bytes / (1024 * 1024)) <= max_int8_mb


def test_int8_forward_and_kv_cache_close_to_fp32() -> None:
    set_seed(11)
    cfg, _, _ = get_preset("micro")
    fp32_model = MiniLLM(cfg).eval()
    q_model = quantize_model_int8(fp32_model)

    tokens = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        fp32_logits = fp32_model(tokens).logits
        q_logits = q_model(tokens).logits

        # Verify quantized KV-cache decode matches quantized full forward
        cache = q_model.create_kv_cache()
        q_prefill = q_model(tokens[:, :10], kv_cache=cache).logits
        assert torch.allclose(q_prefill, q_logits[:, :10], atol=1e-4)
        for pos in range(10, 16):
            step_logits = q_model(tokens[:, pos : pos + 1], kv_cache=cache).logits
            assert torch.allclose(step_logits, q_logits[:, pos : pos + 1], atol=1e-4)

    cos_sim = F.cosine_similarity(fp32_logits.flatten(), q_logits.flatten(), dim=0).item()
    assert cos_sim > 0.995, f"Expected cosine similarity > 0.995, got {cos_sim:.4f}"


def test_self_contained_checkpoint_weights_only_roundtrip(tmp_path: Path) -> None:
    set_seed(5)
    cfg, _, _ = get_preset("micro")
    tok = BPETokenizer.train(["Once upon a time, a tiny fox ran fast."] * 20, vocab_size=300)
    fp32_model = MiniLLM(cfg).eval()
    q_model = quantize_model_int8(fp32_model)

    fp32_path = tmp_path / "best.pt"
    int8_path = tmp_path / "sft_int8.pt"

    save_checkpoint(fp32_path, fp32_model, tok, stage="pretrain")
    save_checkpoint(int8_path, q_model, tok, stage="sft")

    # INT8 file on disk should be substantially smaller than FP32 file
    assert int8_path.stat().st_size < fp32_path.stat().st_size * 0.4

    loaded_fp32 = load_checkpoint(fp32_path, device="cpu")
    loaded_int8 = load_checkpoint(int8_path, device="cpu")

    assert loaded_fp32.stage == "pretrain"
    assert loaded_fp32.quantization == QUANT_NONE
    assert loaded_int8.stage == "sft"
    assert loaded_int8.quantization == QUANT_INT8
    assert loaded_int8.tokenizer.merges == tok.merges

    tokens = torch.randint(0, cfg.vocab_size, (1, 10))
    with torch.no_grad():
        assert torch.allclose(loaded_fp32.model(tokens).logits, fp32_model(tokens).logits)
        assert torch.allclose(loaded_int8.model(tokens).logits, q_model(tokens).logits)
