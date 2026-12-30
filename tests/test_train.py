"""Integration tests for Stage 1 pretraining, resume, and Stage 2 masked SFT on micro preset."""

from __future__ import annotations

import json
import math
from pathlib import Path

from mini_llm.config import SFTConfig, TrainConfig, get_preset
from mini_llm.data import tokenize_pretrain_file, tokenize_sft_file
from mini_llm.quantize import load_checkpoint
from mini_llm.tokenizer import BPETokenizer
from mini_llm.train import cosine_lr, run_pretrain, run_sft


def test_cosine_lr_schedule_shape() -> None:
    lr0 = cosine_lr(0, 100, max_lr=1e-3, min_lr_ratio=0.1, warmup_ratio=0.1)
    lr_peak = cosine_lr(9, 100, max_lr=1e-3, min_lr_ratio=0.1, warmup_ratio=0.1)
    lr_end = cosine_lr(100, 100, max_lr=1e-3, min_lr_ratio=0.1, warmup_ratio=0.1)
    assert lr0 < lr_peak
    assert math.isclose(lr_peak, 1e-3, rel_tol=1e-6)
    assert math.isclose(lr_end, 1e-4, rel_tol=1e-6)


def test_micro_pretrain_resume_and_sft_end_to_end(tmp_path: Path) -> None:
    model_cfg, _, _ = get_preset("micro")

    stories = [
        "Once upon a time, a little fox found a bright lantern in the forest and smiled.",
        "A brave girl helped the little bird find its warm nest near the tall green tree.",
        "The kind rabbit shared a sweet red apple with the fox under the sunny sky.",
    ] * 40

    tok = BPETokenizer.train(stories, vocab_size=360, seed=42)
    # Match config vocab_size to trained tokenizer or keep >= vocab_size (here 1024 >= 360 works directly!)

    pre_train_jsonl = tmp_path / "pre_train.jsonl"
    pre_val_jsonl = tmp_path / "pre_val.jsonl"
    for path in (pre_train_jsonl, pre_val_jsonl):
        with path.open("w", encoding="utf-8") as f:
            for s in stories:
                f.write(json.dumps({"text": s}) + "\n")

    train_bin = tmp_path / "pretrain_train.bin"
    val_bin = tmp_path / "pretrain_val.bin"
    tokenize_pretrain_file(pre_train_jsonl, tok, train_bin)
    tokenize_pretrain_file(pre_val_jsonl, tok, val_bin)

    train_cfg = TrainConfig(
        token_budget=20_000,
        micro_batch_size=4,
        grad_accum_steps=1,
        seq_len=32,
        lr=3e-3,
        eval_interval=5,
        eval_batches=2,
        log_interval=5,
        save_interval=10,
        seed=42,
    )

    run_dir = tmp_path / "run_micro"
    summary1 = run_pretrain(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        tokenizer=tok,
        train_bin=train_bin,
        val_bin=val_bin,
        out_dir=run_dir,
        device_name="cpu",
        max_steps_override=12,
    )
    assert summary1.steps_completed == 12
    assert summary1.best_checkpoint.exists()
    assert summary1.latest_checkpoint.exists()

    # Check loss dropped across steps
    metrics = [json.loads(line) for line in summary1.metrics_path.read_text().splitlines()]
    assert metrics[-1]["train_loss"] < metrics[0]["train_loss"]

    # Test --resume continues cleanly to step 20 and appends metrics
    summary2 = run_pretrain(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        tokenizer=tok,
        train_bin=train_bin,
        val_bin=val_bin,
        out_dir=run_dir,
        device_name="cpu",
        resume=True,
        max_steps_override=20,
    )
    assert summary2.steps_completed == 20
    metrics_after = [json.loads(line) for line in summary2.metrics_path.read_text().splitlines()]
    assert len(metrics_after) > len(metrics)
    assert metrics_after[-1]["step"] == 20

    # Stage 2: SFT on synthetic 1A single + 2-turn chat examples
    sft_jsonl = tmp_path / "sft.jsonl"
    sft_samples = [
        [["Write a story about a fox.", "Once upon a time, a little fox found a bright lantern."]],
        [
            ["Write a story about a bird.", "A brave girl helped the little bird find its nest."],
            ["Summarize that story.", "A girl helped a bird find its nest."],
        ],
    ] * 12
    with sft_jsonl.open("w", encoding="utf-8") as f:
        for turns in sft_samples:
            f.write(json.dumps({"turns": turns}) + "\n")

    sft_train_pt = tmp_path / "sft_train.pt"
    sft_val_pt = tmp_path / "sft_val.pt"
    tokenize_sft_file(sft_jsonl, tok, sft_train_pt, max_seq_len=model_cfg.max_seq_len)
    tokenize_sft_file(sft_jsonl, tok, sft_val_pt, max_seq_len=model_cfg.max_seq_len)

    sft_cfg = SFTConfig(
        epochs=2,
        micro_batch_size=4,
        grad_accum_steps=1,
        lr=1e-3,
        eval_interval=5,
        eval_batches=2,
        log_interval=5,
        save_interval=10,
        seed=42,
    )
    sft_summary = run_sft(
        base_checkpoint=summary2.best_checkpoint,
        sft_cfg=sft_cfg,
        train_sft_pt=sft_train_pt,
        val_sft_pt=sft_val_pt,
        out_dir=run_dir,
        device_name="cpu",
        max_steps_override=12,
    )
    assert sft_summary.steps_completed == 12
    assert math.isfinite(sft_summary.final_train_loss)
    assert math.isfinite(sft_summary.best_val_loss)

    loaded_sft = load_checkpoint(sft_summary.best_checkpoint, device="cpu")
    assert loaded_sft.stage == "sft"
    assert loaded_sft.tokenizer.merges == tok.merges
