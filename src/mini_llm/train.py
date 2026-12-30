"""Stage 1 (Pretraining) and Stage 2 (Chat SFT) training loops with resume & memory safety."""

from __future__ import annotations

import json
import math
import random
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mini_llm.config import ModelConfig, SFTConfig, TrainConfig
from mini_llm.data import MemmapTokenDataset, SFTDataset, collate_sft_batch
from mini_llm.device import (
    autocast_context,
    get_accelerator_memory_mb,
    get_peak_rss_mb,
    resolve_device,
    resolve_dtype,
    set_seed,
    synchronize_device,
)
from mini_llm.model import MiniLLM
from mini_llm.quantize import QUANT_NONE, load_checkpoint, save_checkpoint
from mini_llm.tokenizer import BPETokenizer


def build_optimizer(model: MiniLLM, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Create AdamW with weight decay applied strictly to 2D+ weight matrices (not RMSNorm 1D)."""
    seen: set[int] = set()
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []

    for param in model.parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def cosine_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr_ratio: float = 0.1,
    warmup_ratio: float = 0.05,
) -> float:
    """Linear warmup followed by cosine decay down to `max_lr * min_lr_ratio`."""
    min_lr = max_lr * min_lr_ratio
    if max_steps <= 1:
        return max_lr
    warmup_steps = max(1, int(max_steps * warmup_ratio))
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def _append_metric(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


class _GracefulStop:
    """Context manager catching SIGINT (Ctrl+C) to trigger a clean checkpoint save."""

    def __init__(self) -> None:
        self.requested = False
        self._prev_handler: Any = None

    def _handle(self, signum: int, frame: Any) -> None:
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        print("\n[train] Interrupt received — finishing current step and saving latest checkpoint...")

    def __enter__(self) -> _GracefulStop:
        try:
            self._prev_handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handle)
        except ValueError:
            # Non-main thread (e.g. certain test runners)
            self._prev_handler = None
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._prev_handler is not None:
            signal.signal(signal.SIGINT, self._prev_handler)


@torch.no_grad()
def evaluate_pretrain_loss(
    model: MiniLLM,
    val_ds: MemmapTokenDataset,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    dtype: torch.dtype,
    manual_attn: bool = False,
) -> float:
    model.eval()
    rng = np.random.default_rng(12345)
    losses: list[float] = []
    for _ in range(eval_batches):
        x, y = val_ds.sample_batch(batch_size, rng, device)
        with autocast_context(device, dtype):
            out = model(x, targets=y, manual_attn=manual_attn)
            assert out.loss is not None
            losses.append(float(out.loss.item()))
    model.train()
    return float(sum(losses) / max(1, len(losses)))


@torch.no_grad()
def evaluate_sft_loss(
    model: MiniLLM,
    val_ds: SFTDataset,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    dtype: torch.dtype,
    manual_attn: bool = False,
) -> float:
    model.eval()
    losses: list[float] = []
    total_examples = len(val_ds)
    for b_idx in range(eval_batches):
        start = (b_idx * batch_size) % total_examples
        batch_examples = [val_ds[(start + i) % total_examples] for i in range(min(batch_size, total_examples))]
        x, y = collate_sft_batch(batch_examples, device=device)
        if int((y != -100).sum().item()) == 0:
            continue
        with autocast_context(device, dtype):
            out = model(x, targets=y, manual_attn=manual_attn)
            assert out.loss is not None
            if torch.isfinite(out.loss).item():
                losses.append(float(out.loss.item()))
    model.train()
    return float(sum(losses) / max(1, len(losses)))


@dataclass
class TrainSummary:
    stage: str
    steps_completed: int
    final_train_loss: float
    best_val_loss: float
    best_checkpoint: Path
    latest_checkpoint: Path
    metrics_path: Path


def run_pretrain(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    tokenizer: BPETokenizer,
    train_bin: str | Path,
    val_bin: str | Path,
    out_dir: str | Path,
    device_name: str = "auto",
    dtype_name: str = "auto",
    grad_checkpoint: bool = False,
    manual_attn: bool = False,
    resume: bool = False,
    max_steps_override: int | None = None,
) -> TrainSummary:
    """Stage 1: Token-budgeted causal language model pretraining."""
    run_dir = Path(out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pt"
    latest_path = run_dir / "latest.pt"
    metrics_path = run_dir / "metrics.jsonl"

    device = resolve_device(device_name)
    dtype = resolve_dtype(device, dtype_name)
    set_seed(train_cfg.seed)

    train_ds = MemmapTokenDataset(train_bin, seq_len=train_cfg.seq_len)
    val_ds = MemmapTokenDataset(val_bin, seq_len=train_cfg.seq_len)

    active_cfg = model_cfg.with_dropout(train_cfg.dropout)
    if tokenizer.vocab_size > active_cfg.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) exceeds model vocab_size ({active_cfg.vocab_size})"
        )
    max_steps = train_cfg.max_steps if max_steps_override is None else max_steps_override
    start_step = 0
    best_val_loss = float("inf")

    if resume and latest_path.exists():
        loaded = load_checkpoint(latest_path, device=device, load_train_state=True)
        model = loaded.model
        optimizer = build_optimizer(model, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
        if loaded.train_state:
            optimizer.load_state_dict(loaded.train_state["optimizer_state"])
            start_step = int(loaded.train_state["step"])
            best_val_loss = float(loaded.train_state["best_val_loss"])
            if "torch_rng_state" in loaded.train_state:
                torch.set_rng_state(loaded.train_state["torch_rng_state"].cpu())
        print(f"[pretrain] Resumed from {latest_path} at step {start_step}/{max_steps} (best_val={best_val_loss:.4f})")
    else:
        model = MiniLLM(active_cfg).to(device)
        optimizer = build_optimizer(model, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    model.grad_checkpoint = grad_checkpoint
    model.train()

    use_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    rng = np.random.default_rng(train_cfg.seed + start_step)
    final_train_loss = float("nan")
    t_start = time.perf_counter()

    print(
        f"[pretrain] preset={active_cfg.name} params={model.count_parameters():,} "
        f"device={device.type} dtype={dtype} steps={max_steps} "
        f"tok/step={train_cfg.tokens_per_step:,} grad_ckpt={grad_checkpoint}"
    )

    def _save_latest(step_done: int) -> None:
        save_checkpoint(
            latest_path,
            model,
            tokenizer,
            stage="pretrain",
            quantization=QUANT_NONE,
            train_state={
                "step": step_done,
                "best_val_loss": best_val_loss,
                "optimizer_state": optimizer.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
            },
        )

    step = start_step
    with _GracefulStop() as stopper:
        for step in range(start_step + 1, max_steps + 1):
            step_t0 = time.perf_counter()
            lr = cosine_lr(step - 1, max_steps, train_cfg.lr, train_cfg.min_lr_ratio, train_cfg.warmup_ratio)
            _set_optimizer_lr(optimizer, lr)

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for _ in range(train_cfg.grad_accum_steps):
                x, y = train_ds.sample_batch(train_cfg.micro_batch_size, rng, device)
                with autocast_context(device, dtype):
                    out = model(x, targets=y, manual_attn=manual_attn)
                    assert out.loss is not None
                    loss = out.loss / float(train_cfg.grad_accum_steps)
                accum_loss += float(loss.item())
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            synchronize_device(device)
            step_dt = max(1e-6, time.perf_counter() - step_t0)
            tok_per_sec = float(train_cfg.tokens_per_step) / step_dt
            final_train_loss = accum_loss

            val_loss_logged: float | None = None
            if step == 1 or step % train_cfg.eval_interval == 0 or step == max_steps:
                val_loss = evaluate_pretrain_loss(
                    model, val_ds, train_cfg.micro_batch_size, train_cfg.eval_batches, device, dtype, manual_attn
                )
                val_loss_logged = val_loss
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(best_path, model, tokenizer, stage="pretrain", quantization=QUANT_NONE)

            if step == 1 or step % train_cfg.log_interval == 0 or val_loss_logged is not None or step == max_steps:
                rss_mb = get_peak_rss_mb()
                accel_mb = get_accelerator_memory_mb(device)
                record = {
                    "stage": "pretrain",
                    "step": step,
                    "max_steps": max_steps,
                    "train_loss": round(final_train_loss, 5),
                    "val_loss": round(val_loss_logged, 5) if val_loss_logged is not None else None,
                    "lr": lr,
                    "tokens_per_sec": round(tok_per_sec, 1),
                    "peak_rss_mb": round(rss_mb, 1),
                    "accel_mb": round(accel_mb, 1) if accel_mb is not None else None,
                    "elapsed_sec": round(time.perf_counter() - t_start, 1),
                }
                _append_metric(metrics_path, record)
                val_str = f" val={val_loss_logged:.4f}" if val_loss_logged is not None else ""
                print(
                    f"[pretrain] step {step:>5}/{max_steps} | loss={final_train_loss:.4f}{val_str} | "
                    f"lr={lr:.2e} | {tok_per_sec:,.0f} tok/s | rss={rss_mb:.0f} MB"
                )

            if step % train_cfg.save_interval == 0 or step == max_steps:
                _save_latest(step)

            if stopper.requested:
                _save_latest(step)
                break

    if not best_path.exists():
        save_checkpoint(best_path, model, tokenizer, stage="pretrain", quantization=QUANT_NONE)

    return TrainSummary(
        stage="pretrain",
        steps_completed=step,
        final_train_loss=final_train_loss,
        best_val_loss=best_val_loss,
        best_checkpoint=best_path,
        latest_checkpoint=latest_path,
        metrics_path=metrics_path,
    )


def run_sft(
    base_checkpoint: str | Path,
    sft_cfg: SFTConfig,
    train_sft_pt: str | Path,
    val_sft_pt: str | Path,
    out_dir: str | Path,
    device_name: str = "auto",
    dtype_name: str = "auto",
    grad_checkpoint: bool = False,
    manual_attn: bool = False,
    resume: bool = False,
    max_steps_override: int | None = None,
) -> TrainSummary:
    """Stage 2: Supervised Fine-Tuning with assistant-only loss masking and dynamic padding."""
    run_dir = Path(out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "sft_best.pt"
    latest_path = run_dir / "sft_latest.pt"
    metrics_path = run_dir / "sft_metrics.jsonl"

    device = resolve_device(device_name)
    dtype = resolve_dtype(device, dtype_name)
    set_seed(sft_cfg.seed)

    train_ds = SFTDataset(train_sft_pt)
    val_ds = SFTDataset(val_sft_pt)

    examples_per_step = sft_cfg.micro_batch_size * sft_cfg.grad_accum_steps
    steps_per_epoch = max(1, math.ceil(len(train_ds) / examples_per_step))
    max_steps = (steps_per_epoch * sft_cfg.epochs) if max_steps_override is None else max_steps_override

    start_step = 0
    best_val_loss = float("inf")

    if resume and latest_path.exists():
        loaded = load_checkpoint(latest_path, device=device, load_train_state=True)
        model = loaded.model
        tokenizer = loaded.tokenizer
        optimizer = build_optimizer(model, lr=sft_cfg.lr, weight_decay=sft_cfg.weight_decay)
        if loaded.train_state:
            optimizer.load_state_dict(loaded.train_state["optimizer_state"])
            start_step = int(loaded.train_state["step"])
            best_val_loss = float(loaded.train_state["best_val_loss"])
            if "torch_rng_state" in loaded.train_state:
                torch.set_rng_state(loaded.train_state["torch_rng_state"].cpu())
        print(f"[sft] Resumed from {latest_path} at step {start_step}/{max_steps} (best_val={best_val_loss:.4f})")
    else:
        loaded = load_checkpoint(base_checkpoint, device="cpu", load_train_state=False)
        tokenizer = loaded.tokenizer
        sft_model_cfg = loaded.config.with_dropout(sft_cfg.dropout)
        model = MiniLLM(sft_model_cfg)
        model.load_state_dict(loaded.model.state_dict())
        model.to(device)
        optimizer = build_optimizer(model, lr=sft_cfg.lr, weight_decay=sft_cfg.weight_decay)

    model.grad_checkpoint = grad_checkpoint
    model.train()

    use_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # Deterministic shuffled index stream across epochs
    py_rng = random.Random(sft_cfg.seed)
    order: list[int] = []
    for _ in range(max(1, math.ceil((max_steps * examples_per_step) / len(train_ds)) + 1)):
        epoch_ids = list(range(len(train_ds)))
        py_rng.shuffle(epoch_ids)
        order.extend(epoch_ids)

    cursor = start_step * examples_per_step
    final_train_loss = float("nan")
    t_start = time.perf_counter()

    print(
        f"[sft] examples={len(train_ds):,} val={len(val_ds):,} "
        f"device={device.type} dtype={dtype} steps={max_steps} dropout={sft_cfg.dropout}"
    )

    def _save_latest(step_done: int) -> None:
        save_checkpoint(
            latest_path,
            model,
            tokenizer,
            stage="sft",
            quantization=QUANT_NONE,
            train_state={
                "step": step_done,
                "best_val_loss": best_val_loss,
                "optimizer_state": optimizer.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
            },
        )

    step = start_step
    with _GracefulStop() as stopper:
        for step in range(start_step + 1, max_steps + 1):
            step_t0 = time.perf_counter()
            lr = cosine_lr(step - 1, max_steps, sft_cfg.lr, sft_cfg.min_lr_ratio, sft_cfg.warmup_ratio)
            _set_optimizer_lr(optimizer, lr)

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            valid_micros = 0
            step_tokens = 0

            for _ in range(sft_cfg.grad_accum_steps):
                batch_idxs = [order[(cursor + i) % len(order)] for i in range(sft_cfg.micro_batch_size)]
                cursor += sft_cfg.micro_batch_size
                batch_examples = [train_ds[idx] for idx in batch_idxs]
                x, y = collate_sft_batch(batch_examples, device=device)
                step_tokens += int(x.numel())
                if int((y != -100).sum().item()) == 0:
                    continue

                with autocast_context(device, dtype):
                    out = model(x, targets=y, manual_attn=manual_attn)
                    assert out.loss is not None
                    loss = out.loss / float(sft_cfg.grad_accum_steps)
                accum_loss += float(loss.item())
                valid_micros += 1
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            if valid_micros > 0:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), sft_cfg.grad_clip)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                final_train_loss = accum_loss * (float(sft_cfg.grad_accum_steps) / float(valid_micros))

            synchronize_device(device)
            step_dt = max(1e-6, time.perf_counter() - step_t0)
            tok_per_sec = float(step_tokens) / step_dt

            val_loss_logged: float | None = None
            if step == 1 or step % sft_cfg.eval_interval == 0 or step == max_steps:
                val_loss = evaluate_sft_loss(
                    model, val_ds, sft_cfg.micro_batch_size, sft_cfg.eval_batches, device, dtype, manual_attn
                )
                val_loss_logged = val_loss
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    # Save inference-clean dropout=0.0 copy for best SFT checkpoint
                    save_checkpoint(best_path, model, tokenizer, stage="sft", quantization=QUANT_NONE)

            if step == 1 or step % sft_cfg.log_interval == 0 or val_loss_logged is not None or step == max_steps:
                rss_mb = get_peak_rss_mb()
                record = {
                    "stage": "sft",
                    "step": step,
                    "max_steps": max_steps,
                    "train_loss": round(final_train_loss, 5),
                    "val_loss": round(val_loss_logged, 5) if val_loss_logged is not None else None,
                    "lr": lr,
                    "tokens_per_sec": round(tok_per_sec, 1),
                    "peak_rss_mb": round(rss_mb, 1),
                    "elapsed_sec": round(time.perf_counter() - t_start, 1),
                }
                _append_metric(metrics_path, record)
                val_str = f" val={val_loss_logged:.4f}" if val_loss_logged is not None else ""
                print(
                    f"[sft] step {step:>5}/{max_steps} | loss={final_train_loss:.4f}{val_str} | "
                    f"lr={lr:.2e} | {tok_per_sec:,.0f} tok/s | rss={rss_mb:.0f} MB"
                )

            if step % sft_cfg.save_interval == 0 or step == max_steps:
                _save_latest(step)

            if stopper.requested:
                _save_latest(step)
                break

    if not best_path.exists():
        save_checkpoint(best_path, model, tokenizer, stage="sft", quantization=QUANT_NONE)

    return TrainSummary(
        stage="sft",
        steps_completed=step,
        final_train_loss=final_train_loss,
        best_val_loss=best_val_loss,
        best_checkpoint=best_path,
        latest_checkpoint=latest_path,
        metrics_path=metrics_path,
    )
