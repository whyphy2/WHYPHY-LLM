"""Unit tests for KV-cache generation, multi-turn ChatSession eviction, and 5 ASCII inspectors."""

from __future__ import annotations

import json
from pathlib import Path

from mini_llm.config import get_preset
from mini_llm.device import set_seed
from mini_llm.generate import ChatSession, generate_completion
from mini_llm.inspect_tools import (
    benchmark_checkpoint_isolated,
    format_attention_ascii,
    format_chat_turn_inspection,
    format_history_ascii,
    format_memory_report,
    format_next_token_inspection,
    format_token_inspection,
)
from mini_llm.model import MiniLLM
from mini_llm.quantize import quantize_model_int8, save_checkpoint
from mini_llm.tokenizer import BPETokenizer


def _build_micro_bundle() -> tuple[MiniLLM, BPETokenizer]:
    set_seed(42)
    cfg, _, _ = get_preset("micro")
    tok = BPETokenizer.train(
        ["Once upon a time, a brave little fox found a bright lantern in the forest."] * 20,
        vocab_size=340,
        seed=42,
    )
    model = MiniLLM(cfg).eval()
    return model, tok


def test_deterministic_generation_and_streaming_callback() -> None:
    model, tok = _build_micro_bundle()
    streamed: list[str] = []
    res1 = generate_completion(
        model, tok, "Once upon a time", max_new_tokens=16, temperature=0.8, top_k=20, top_p=0.9, seed=7,
        on_token=streamed.append,
    )
    res2 = generate_completion(
        model, tok, "Once upon a time", max_new_tokens=16, temperature=0.8, top_k=20, top_p=0.9, seed=7
    )
    assert res1.token_ids == res2.token_ids
    assert "".join(streamed) == res1.text
    assert res1.generated_tokens <= 16
    assert res1.tokens_per_sec > 0.0


def test_chat_session_sliding_turn_eviction_within_max_seq_len() -> None:
    model, tok = _build_micro_bundle()
    # micro max_seq_len == 128; push enough multi-turn history to force eviction
    session = ChatSession(model, tok, device="cpu", max_new_tokens=20, temperature=0.0)
    total_trimmed = 0
    for i in range(6):
        res, trimmed = session.send(
            f"Write a short story number {i} about a fox and a rabbit in the forest.",
            collect_inspect=True,
            seed=i,
        )
        total_trimmed += trimmed
        assert res.prompt_tokens + res.generated_tokens <= model.config.max_seq_len
        summary = format_chat_turn_inspection(tok, res)
        assert "[inspect]" in summary

    assert total_trimmed >= 1, "Expected older turns to be evicted when exceeding max_seq_len=128"
    assert len(session.history) >= 1


def test_all_five_inspection_modes_and_subprocess_memory_benchmark(tmp_path: Path) -> None:
    model, tok = _build_micro_bundle()

    # 1. inspect tokens
    tok_out = format_token_inspection(tok, "Once upon a time, a tiny robot")
    assert "bytes/tok" in tok_out

    # 2. inspect next
    next_out = format_next_token_inspection(model, tok, "Once upon a time", top_k=5)
    assert "Top-5 next token candidates" in next_out
    assert "<|bos|>" in next_out

    # 3. inspect attn
    attn_out = format_attention_ascii(model, tok, "Lily lost her red ball", layer=-1, head="avg")
    assert "Attention Map" in attn_out
    assert "avg(" in attn_out

    # 4. inspect history
    metrics_path = tmp_path / "metrics.jsonl"
    rows = [
        {"stage": "pretrain", "step": 1, "train_loss": 6.5, "val_loss": 6.4, "tokens_per_sec": 1200, "peak_rss_mb": 210, "elapsed_sec": 1.0},
        {"stage": "pretrain", "step": 10, "train_loss": 4.2, "val_loss": None, "tokens_per_sec": 1500, "peak_rss_mb": 220, "elapsed_sec": 5.0},
        {"stage": "pretrain", "step": 20, "train_loss": 2.9, "val_loss": 3.1, "tokens_per_sec": 1600, "peak_rss_mb": 225, "elapsed_sec": 10.0},
    ]
    metrics_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    hist_out = format_history_ascii(metrics_path)
    assert "Training History" in hist_out
    assert "best_val=3.1000" in hist_out

    # 5. inspect memory (isolated subprocesses FP32 vs INT8)
    fp32_path = tmp_path / "fp32.pt"
    int8_path = tmp_path / "int8.pt"
    save_checkpoint(fp32_path, model, tok, stage="sft")
    save_checkpoint(int8_path, quantize_model_int8(model), tok, stage="sft")

    fp32_stats = benchmark_checkpoint_isolated(fp32_path, device_name="cpu", gen_tokens=8)
    int8_stats = benchmark_checkpoint_isolated(int8_path, device_name="cpu", gen_tokens=8)
    assert fp32_stats["peak_rss_mb"] > 0.0
    assert int8_stats["weight_memory_mb"] < fp32_stats["weight_memory_mb"] * 0.35

    report = format_memory_report(fp32_stats, int8_stats)
    assert "FP32 vs INT8 Benchmark" in report
