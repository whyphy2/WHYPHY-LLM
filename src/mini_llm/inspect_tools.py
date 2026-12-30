"""Educational pure-ASCII terminal inspection and subprocess memory benchmarking tools."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from mini_llm.data import MemmapTokenDataset, SFTDataset, collate_sft_batch
from mini_llm.device import get_peak_rss_mb, resolve_device
from mini_llm.generate import GenerationResult, generate_tokens
from mini_llm.model import MiniLLM
from mini_llm.quantize import load_checkpoint
from mini_llm.tokenizer import BOS_ID, BPETokenizer


def format_token_inspection(
    tokenizer: BPETokenizer,
    text: str,
    allow_special: bool = False,
) -> str:
    """Format exact token IDs, piece boundaries, and UTF-8 compression ratio."""
    items = tokenizer.inspect_tokens(text, allow_special=allow_special)
    raw_bytes = len(text.encode("utf-8"))
    n_tok = len(items)
    ratio = (raw_bytes / n_tok) if n_tok > 0 else 0.0

    lines = [
        f"Input chars : {len(text)} | UTF-8 bytes: {raw_bytes} | Tokens: {n_tok} | Ratio: {ratio:.2f} bytes/tok",
        "Pieces:",
    ]
    row = "  " + " ".join(f"[{tid}:{piece}]" for tid, piece, _ in items)
    lines.append(row)
    return "\n".join(lines)


@torch.no_grad()
def format_next_token_inspection(
    model: MiniLLM,
    tokenizer: BPETokenizer,
    prompt: str,
    top_k: int = 5,
    device: str | torch.device = "cpu",
    add_bos: bool = True,
) -> str:
    """Show exact prompt tokens and top-k next-token probabilities with ASCII bars."""
    target_device = torch.device(device)
    model.eval()

    ids = tokenizer.encode(prompt, allow_special=False)
    if add_bos:
        ids = [BOS_ID, *ids]
    if len(ids) > model.config.max_seq_len:
        ids = ids[-model.config.max_seq_len :]

    tokens_tensor = torch.tensor([ids], dtype=torch.long, device=target_device)
    logits = model(tokens_tensor).logits[0, -1].float()
    if logits.numel() > tokenizer.vocab_size:
        logits = logits.clone()
        logits[tokenizer.vocab_size :] = float("-inf")
    probs = F.softmax(logits, dim=-1)

    k = min(top_k, logits.numel())
    vals, idxs = torch.topk(probs, k=k)

    prompt_str = " ".join(f"[{tid}:{tokenizer.token_display(tid)}]" for tid in ids)
    lines = [
        f"Prompt tokens ({len(ids)}): {prompt_str}",
        "",
        f"Top-{k} next token candidates:",
    ]
    bar_width = 20
    for rank, (prob, tid) in enumerate(zip(vals.tolist(), idxs.tolist(), strict=True), start=1):
        filled = int(round(prob * bar_width))
        bar = "█" * filled + "░" * (bar_width - filled)
        piece = tokenizer.token_display(int(tid))
        logit_val = float(logits[int(tid)].item())
        lines.append(f"  {rank:>2}. {piece:<16} ({prob * 100:5.1f}%)  {bar}  logit={logit_val:6.2f}")

    return "\n".join(lines)


@torch.no_grad()
def format_attention_ascii(
    model: MiniLLM,
    tokenizer: BPETokenizer,
    prompt: str,
    layer: int = -1,
    head: str | int = "avg",
    device: str | torch.device = "cpu",
    add_bos: bool = True,
    max_tokens: int = 16,
) -> str:
    """Render an ASCII attention heatmap using the explicit manual attention path."""
    target_device = torch.device(device)
    model.eval()

    ids = tokenizer.encode(prompt, allow_special=False)
    if add_bos:
        ids = [BOS_ID, *ids]
    if len(ids) > max_tokens:
        ids = ids[:max_tokens]

    tokens_tensor = torch.tensor([ids], dtype=torch.long, device=target_device)
    out = model(tokens_tensor, return_attentions=True, manual_attn=True)
    assert out.attentions is not None

    n_layers = len(out.attentions)
    layer_idx = layer if layer >= 0 else n_layers + layer
    if not (0 <= layer_idx < n_layers):
        raise ValueError(f"Layer index {layer} out of range (0..{n_layers - 1})")

    attn_layer = out.attentions[layer_idx][0].float().cpu()  # (n_heads, T, T)
    if isinstance(head, str) and head.lower() == "avg":
        matrix = attn_layer.mean(dim=0)  # (T, T)
        head_label = f"avg({attn_layer.size(0)} heads)"
    else:
        head_idx = int(head)
        if not (0 <= head_idx < attn_layer.size(0)):
            raise ValueError(f"Head index {head_idx} out of range (0..{attn_layer.size(0) - 1})")
        matrix = attn_layer[head_idx]
        head_label = f"head {head_idx}"

    labels = [tokenizer.token_display(tid).strip("'\"")[:7] for tid in ids]
    palette = " ·:-=+*#%@"

    lines = [
        f"Attention Map | layer {layer_idx}/{n_layers - 1} | {head_label} | scale: '{palette}' (0.0 -> 1.0)",
        "",
    ]
    header = " " * 10 + " ".join(f"{i:>3}" for i in range(len(ids))) + " | top attended"
    lines.append(header)
    lines.append(" " * 10 + "-" * (4 * len(ids) + 18))

    for q_idx in range(len(ids)):
        row_vals = matrix[q_idx]
        cells: list[str] = []
        for k_idx in range(len(ids)):
            if k_idx > q_idx:
                cells.append("  .")
            else:
                val = float(row_vals[k_idx].item())
                glyph = palette[min(len(palette) - 1, int(round(val * (len(palette) - 1))))]
                cells.append(f"  {glyph}")
        top_k_idx = int(row_vals[: q_idx + 1].argmax().item())
        top_val = float(row_vals[top_k_idx].item())
        q_lbl = f"{q_idx:>2}:{labels[q_idx]:<6}"
        lines.append(f"{q_lbl} " + " ".join(cells) + f" | -> {top_k_idx}:{labels[top_k_idx]} ({top_val:.2f})")

    return "\n".join(lines)


def format_history_ascii(
    metrics_path: str | Path,
    width: int = 56,
    height: int = 10,
) -> str:
    """Render pure-ASCII training loss curve and summary stats from a metrics JSONL file."""
    path = Path(metrics_path)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        return f"No metrics found in {path}"

    steps = [int(r["step"]) for r in records]
    losses = [float(r["train_loss"]) for r in records if r.get("train_loss") is not None]
    val_points = [(int(r["step"]), float(r["val_loss"])) for r in records if r.get("val_loss") is not None]
    tok_speeds = [float(r["tokens_per_sec"]) for r in records if r.get("tokens_per_sec") is not None]
    peak_rss = max((float(r.get("peak_rss_mb", 0.0)) for r in records), default=0.0)
    elapsed = float(records[-1].get("elapsed_sec", 0.0))
    stage = str(records[-1].get("stage", "train"))

    all_vals = losses + [v for _, v in val_points]
    lo = min(all_vals)
    hi = max(all_vals)
    if math.isclose(lo, hi):
        hi = lo + 1.0

    grid = [[" " for _ in range(width)] for _ in range(height)]
    s_min, s_max = min(steps), max(steps)
    s_span = max(1, s_max - s_min)

    def _plot(step_val: int, loss_val: float, ch: str) -> None:
        col = int(round((step_val - s_min) / s_span * (width - 1)))
        row = int(round((hi - loss_val) / (hi - lo) * (height - 1)))
        row = max(0, min(height - 1, row))
        col = max(0, min(width - 1, col))
        grid[row][col] = ch

    for r in records:
        if r.get("train_loss") is not None:
            _plot(int(r["step"]), float(r["train_loss"]), "*")
    for s_val, v_loss in val_points:
        _plot(s_val, v_loss, "V")

    lines = [
        f"Training History ({stage}) — {path.name}",
        f"Legend: '*' = train_loss, 'V' = val_loss | steps {s_min}..{s_max}",
        "",
    ]
    for r_idx, row_chars in enumerate(grid):
        y_val = hi - (r_idx / max(1, height - 1)) * (hi - lo)
        lines.append(f"{y_val:6.3f} |" + "".join(row_chars))
    lines.append("       +" + "-" * width)
    lines.append(f"        step {s_min:<10}{' ' * max(1, width - 26)}step {s_max:>10}")
    lines.append("")

    avg_tps = sum(tok_speeds) / max(1, len(tok_speeds))
    best_val_str = f"{min(v for _, v in val_points):.4f}" if val_points else "n/a"
    lines.append(
        f"Summary: start_loss={losses[0]:.4f} -> final_loss={losses[-1]:.4f} | "
        f"best_val={best_val_str} | avg={avg_tps:,.0f} tok/s | peak_rss={peak_rss:.0f} MB | elapsed={elapsed:.1f}s"
    )
    return "\n".join(lines)


def format_chat_turn_inspection(tokenizer: BPETokenizer, result: GenerationResult) -> str:
    """Concise per-turn inspection summary for `mini-llm chat --inspect`."""
    rss_mb = get_peak_rss_mb()
    lines = [
        f"  [inspect] prompt={result.prompt_tokens} tok | gen={result.generated_tokens} tok ({result.stopped_by}) | "
        f"mean_top1={result.mean_top1_prob * 100:.1f}% | {result.tokens_per_sec:.1f} tok/s | rss={rss_mb:.0f} MB"
    ]
    if result.first_token_top5:
        top_str = ", ".join(
            f"{tokenizer.token_display(tid)}:{p * 100:.0f}%" for tid, p, _ in result.first_token_top5
        )
        lines.append(f"  [inspect] 1st token top-5: {top_str}")
    if result.most_uncertain_step is not None:
        snap = result.most_uncertain_step
        top_str = ", ".join(f"{tokenizer.token_display(tid)}:{p * 100:.0f}%" for tid, p, _ in snap.top5)
        lines.append(
            f"  [inspect] highest-entropy step #{snap.step_idx} "
            f"(H={snap.entropy:.2f}, picked={tokenizer.token_display(snap.chosen_id)}): {top_str}"
        )
    return "\n".join(lines)


@torch.no_grad()
def _compute_validation_perplexity(
    model: MiniLLM,
    val_data: Path,
    device: torch.device,
    max_batches: int = 16,
) -> float | None:
    model.eval()
    if val_data.suffix == ".bin":
        ds = MemmapTokenDataset(val_data, seq_len=min(256, model.config.max_seq_len))
        rng = np.random.default_rng(12345)
        losses: list[float] = []
        for _ in range(max_batches):
            x, y = ds.sample_batch(4, rng, device)
            out = model(x, targets=y)
            assert out.loss is not None
            losses.append(float(out.loss.item()))
        mean_loss = sum(losses) / max(1, len(losses))
        return math.exp(min(20.0, mean_loss))

    if val_data.suffix == ".pt":
        sft_ds = SFTDataset(val_data)
        valid_idxs, _ = sft_ds.valid_indices_for(model.config.max_seq_len)
        losses = []
        n = len(valid_idxs)
        if n == 0:
            return None
        for b in range(min(max_batches, max(1, n // 4))):
            idxs = [valid_idxs[(b * 4 + i) % n] for i in range(min(4, n))]
            x, y = collate_sft_batch([sft_ds[i] for i in idxs], device=device)
            if int((y != -100).sum().item()) == 0:
                continue
            out = model(x, targets=y)
            assert out.loss is not None
            losses.append(float(out.loss.item()))
        if not losses:
            return None
        mean_loss = sum(losses) / len(losses)
        return math.exp(min(20.0, mean_loss))

    return None


def _run_single_checkpoint_benchmark(
    ckpt_path: str | Path,
    device_name: str = "cpu",
    gen_tokens: int = 32,
    val_data: str | Path | None = None,
) -> dict[str, Any]:
    """Executed inside an isolated subprocess for uncontaminated peak RSS measurement."""
    path = Path(ckpt_path)
    device = resolve_device(device_name)
    loaded = load_checkpoint(path, device=device)
    model = loaded.model.eval()

    bench_prompt = (
        "# Language: python\ndef " if loaded.tokenizer.pretoken_mode == "code" else "Once upon a time, a little"
    )
    prompt_ids = [BOS_ID, *loaded.tokenizer.encode(bench_prompt, allow_special=False)]
    # Warmup 2 tokens then benchmark `gen_tokens`
    _ = generate_tokens(model, loaded.tokenizer, prompt_ids, max_new_tokens=2, temperature=0.0, device=device)
    res = generate_tokens(
        model,
        loaded.tokenizer,
        prompt_ids,
        max_new_tokens=gen_tokens,
        temperature=0.0,
        device=device,
        seed=42,
    )

    ppl: float | None = None
    if val_data is not None and Path(val_data).exists():
        ppl = _compute_validation_perplexity(model, Path(val_data), device=device)

    mb = 1024.0 * 1024.0
    return {
        "checkpoint": str(path),
        "stage": loaded.stage,
        "quantization": loaded.quantization,
        "device": device.type,
        "params": model.count_parameters(),
        "file_size_mb": round(path.stat().st_size / mb, 2),
        "weight_memory_mb": round(model.weight_memory_bytes() / mb, 2),
        "kv_cache_fp16_mb": round(loaded.config.kv_cache_bytes(bytes_per_elem=2) / mb, 2),
        "kv_cache_fp32_mb": round(loaded.config.kv_cache_bytes(bytes_per_elem=4) / mb, 2),
        "peak_rss_mb": round(get_peak_rss_mb(), 1),
        "tokens_per_sec": round(res.tokens_per_sec, 1),
        "val_perplexity": round(ppl, 3) if ppl is not None else None,
    }


def benchmark_checkpoint_isolated(
    ckpt_path: str | Path,
    device_name: str = "cpu",
    gen_tokens: int = 32,
    val_data: str | Path | None = None,
) -> dict[str, Any]:
    """Run checkpoint benchmark in an isolated child process for accurate peak RSS."""
    code = (
        "import json, sys; "
        "from mini_llm.inspect_tools import _run_single_checkpoint_benchmark; "
        "res = _run_single_checkpoint_benchmark(sys.argv[1], sys.argv[2], int(sys.argv[3]), "
        "None if sys.argv[4] == '' else sys.argv[4]); "
        "print(json.dumps(res))"
    )
    cmd = [
        sys.executable,
        "-c",
        code,
        str(ckpt_path),
        device_name,
        str(gen_tokens),
        "" if val_data is None else str(val_data),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def format_memory_report(
    base_stats: dict[str, Any],
    quant_stats: dict[str, Any] | None = None,
) -> str:
    """Format single-checkpoint or FP32-vs-INT8 side-by-side memory/speed/perplexity report."""
    if quant_stats is None:
        ppl_str = "n/a" if base_stats["val_perplexity"] is None else f"{base_stats['val_perplexity']:.3f}"
        return "\n".join(
            [
                f"Memory & Inference Profile ({base_stats['quantization']} | device={base_stats['device']})",
                f"  Checkpoint      : {base_stats['checkpoint']}",
                f"  Parameters      : {base_stats['params']:,}",
                f"  File size       : {base_stats['file_size_mb']:.2f} MB",
                f"  Weight memory   : {base_stats['weight_memory_mb']:.2f} MB",
                f"  KV-cache (max)  : {base_stats['kv_cache_fp16_mb']:.2f} MB (FP16) / {base_stats['kv_cache_fp32_mb']:.2f} MB (FP32)",
                f"  Peak process RSS: {base_stats['peak_rss_mb']:.1f} MB (isolated subprocess)",
                f"  Decode speed    : {base_stats['tokens_per_sec']:.1f} tok/s",
                f"  Val perplexity  : {ppl_str}",
            ]
        )

    size_ratio = base_stats["file_size_mb"] / max(0.01, quant_stats["file_size_mb"])
    weight_ratio = base_stats["weight_memory_mb"] / max(0.01, quant_stats["weight_memory_mb"])
    base_ppl = "n/a" if base_stats["val_perplexity"] is None else f"{base_stats['val_perplexity']:.3f}"
    q_ppl = "n/a" if quant_stats["val_perplexity"] is None else f"{quant_stats['val_perplexity']:.3f}"
    ppl_delta = (
        f"{quant_stats['val_perplexity'] - base_stats['val_perplexity']:+.3f}"
        if base_stats["val_perplexity"] is not None and quant_stats["val_perplexity"] is not None
        else "n/a"
    )

    lines = [
        f"FP32 vs INT8 Benchmark (device={base_stats['device']}, isolated subprocesses)",
        f"  {'Metric':<20} | {'FP32':>12} | {'INT8':>12} | {'Delta / Ratio':>14}",
        "  " + "-" * 66,
        f"  {'File size (MB)':<20} | {base_stats['file_size_mb']:>12.2f} | {quant_stats['file_size_mb']:>12.2f} | {size_ratio:>12.2f}x",
        f"  {'Weight RAM (MB)':<20} | {base_stats['weight_memory_mb']:>12.2f} | {quant_stats['weight_memory_mb']:>12.2f} | {weight_ratio:>12.2f}x",
        f"  {'Peak RSS (MB)':<20} | {base_stats['peak_rss_mb']:>12.1f} | {quant_stats['peak_rss_mb']:>12.1f} | {quant_stats['peak_rss_mb'] - base_stats['peak_rss_mb']:>+11.1f} MB",
        f"  {'Speed (tok/s)':<20} | {base_stats['tokens_per_sec']:>12.1f} | {quant_stats['tokens_per_sec']:>12.1f} | {quant_stats['tokens_per_sec'] - base_stats['tokens_per_sec']:>+10.1f} t/s",
        f"  {'Val perplexity':<20} | {base_ppl:>12} | {q_ppl:>12} | {ppl_delta:>14}",
    ]
    return "\n".join(lines)
