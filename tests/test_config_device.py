"""Unit tests for configuration presets and cross-platform device utilities."""

from __future__ import annotations

import pytest
import torch

from mini_llm.config import ModelConfig, get_preset
from mini_llm.device import (
    autocast_context,
    get_peak_rss_mb,
    resolve_device,
    resolve_dtype,
    set_seed,
)


def test_preset_exact_parameter_counts() -> None:
    micro, _, _ = get_preset("micro")
    tiny, _, _ = get_preset("tiny")
    small, _, _ = get_preset("small")

    assert micro.expected_param_count() == 500_352
    assert tiny.expected_param_count() == 5_205_248
    assert small.expected_param_count() == 14_162_304


def test_preset_kv_cache_sizes() -> None:
    tiny, _, _ = get_preset("tiny")
    small, _, _ = get_preset("small")

    # 6 * 2 * 512 * 2 * 32 * 2 bytes = 786,432 bytes (~0.75 MiB)
    assert tiny.kv_cache_bytes(bytes_per_elem=2) == 786_432
    assert tiny.kv_cache_bytes(bytes_per_elem=4) == 1_572_864
    # 8 * 2 * 512 * 2 * 64 * 2 bytes = 2,097,152 bytes (2.0 MiB)
    assert small.kv_cache_bytes(bytes_per_elem=2) == 2_097_152
    assert small.kv_cache_bytes(bytes_per_elem=4) == 4_194_304


def test_model_config_primitive_roundtrip() -> None:
    cfg, _, _ = get_preset("small")
    raw = cfg.to_dict()
    for val in raw.values():
        assert isinstance(val, (str, int, float, bool))
    restored = ModelConfig.from_dict(raw)
    assert restored == cfg


def test_model_config_validation() -> None:
    with pytest.raises(ValueError):
        ModelConfig(
            name="bad",
            vocab_size=100,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            max_seq_len=64,
        )
    with pytest.raises(ValueError):
        ModelConfig(
            name="bad_gqa",
            vocab_size=512,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=3,
            d_ff=128,
            max_seq_len=64,
        )


def test_unknown_preset_raises() -> None:
    with pytest.raises(ValueError):
        get_preset("giant")


def test_device_and_dtype_resolution() -> None:
    cpu = resolve_device("cpu")
    assert cpu.type == "cpu"
    assert resolve_dtype(cpu, "auto") == torch.float32
    assert resolve_dtype(cpu, "fp32") == torch.float32

    auto_dev = resolve_device("auto")
    assert auto_dev.type in {"cuda", "mps", "cpu"}
    if auto_dev.type == "mps":
        # Spec §5.2e: MPS defaults strictly to float32
        assert resolve_dtype(auto_dev, "auto") == torch.float32

    with autocast_context(cpu, torch.float32):
        x = torch.ones((2, 2), device=cpu)
        assert float(x.sum().item()) == 4.0


def test_peak_rss_positive_and_seeding() -> None:
    rss = get_peak_rss_mb()
    assert rss > 0.0

    set_seed(123)
    a = torch.randn(4)
    set_seed(123)
    b = torch.randn(4)
    assert torch.equal(a, b)
