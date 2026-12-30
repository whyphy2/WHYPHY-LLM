"""Unit tests for the memory-efficient modern Transformer architecture."""

from __future__ import annotations

import pytest
import torch

from mini_llm.config import get_preset
from mini_llm.device import resolve_device, set_seed
from mini_llm.model import MiniLLM


def test_exact_parameter_counts_and_weight_tying() -> None:
    for preset_name, expected in [("micro", 500_352), ("tiny", 5_205_248), ("small", 14_162_304)]:
        cfg, _, _ = get_preset(preset_name)
        model = MiniLLM(cfg)
        assert model.count_parameters() == expected
        assert model.tok_emb is not None and model.lm_head is not None
        assert model.lm_head.weight is model.tok_emb.weight
        assert model.weight_memory_bytes() == expected * 4  # FP32


def test_sdpa_and_manual_attention_numerical_equivalence() -> None:
    set_seed(42)
    cfg, _, _ = get_preset("micro")
    model = MiniLLM(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 16))

    with torch.no_grad():
        out_sdpa = model(tokens, manual_attn=False)
        out_manual = model(tokens, manual_attn=True, return_attentions=True)

    assert torch.allclose(out_sdpa.logits, out_manual.logits, atol=1e-5)
    assert out_manual.attentions is not None
    assert len(out_manual.attentions) == cfg.n_layers
    assert out_manual.attentions[0].shape == (2, cfg.n_heads, 16, 16)
    # Verify attention probabilities sum to 1 along key dim
    row_sums = out_manual.attentions[0].sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_kv_cache_matches_full_forward() -> None:
    set_seed(7)
    cfg, _, _ = get_preset("micro")
    model = MiniLLM(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, 20))

    with torch.no_grad():
        full_logits = model(tokens).logits

        # Prefill first 12 tokens, then decode 1 token at a time
        cache = model.create_kv_cache()
        prefill_logits = model(tokens[:, :12], kv_cache=cache).logits
        assert torch.allclose(prefill_logits, full_logits[:, :12], atol=1e-5)

        for step in range(12, 20):
            step_logits = model(tokens[:, step : step + 1], kv_cache=cache).logits
            assert torch.allclose(step_logits, full_logits[:, step : step + 1], atol=1e-5)
        assert cache.seq_len == 20
        assert cache.memory_bytes() > 0


def test_training_backward_with_and_without_grad_checkpoint() -> None:
    set_seed(99)
    cfg, _, _ = get_preset("micro")
    tokens = torch.randint(0, cfg.vocab_size, (2, 16))
    targets = torch.randint(0, cfg.vocab_size, (2, 16))
    targets[:, :5] = -100  # test masked loss

    m_plain = MiniLLM(cfg).train()
    m_ckpt = MiniLLM(cfg).train()
    m_ckpt.load_state_dict(m_plain.state_dict())
    m_ckpt.grad_checkpoint = True

    out_plain = m_plain(tokens, targets=targets)
    assert out_plain.loss is not None
    out_plain.loss.backward()

    out_ckpt = m_ckpt(tokens, targets=targets)
    assert out_ckpt.loss is not None
    out_ckpt.loss.backward()

    assert torch.allclose(out_plain.loss, out_ckpt.loss, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(m_plain.named_parameters(), m_ckpt.named_parameters(), strict=True):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5)


def test_sequence_overflow_raises() -> None:
    cfg, _, _ = get_preset("micro")
    model = MiniLLM(cfg).eval()
    too_long = torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len + 1))
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        model(too_long)


def test_accelerator_forward_backward_sanity() -> None:
    device = resolve_device("auto")
    if device.type == "cpu":
        pytest.skip("No GPU/MPS accelerator present")
    cfg, _, _ = get_preset("micro")
    model = MiniLLM(cfg).to(device)
    tokens = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    targets = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    out = model(tokens, targets=targets)
    assert out.loss is not None
    assert torch.isfinite(out.loss).item()
    out.loss.backward()
    assert model.tok_emb is not None and model.tok_emb.weight.grad is not None
    assert torch.isfinite(model.tok_emb.weight.grad).all().item()
