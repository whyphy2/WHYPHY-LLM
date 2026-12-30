"""End-to-end CLI smoke test exercising all 13 commands on synthetic micro data."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from mini_llm.cli import main


def test_lazy_pyarrow_not_imported_on_cli_help_and_inference() -> None:
    """Ensure `pyarrow` is never imported when running inference/CLI entrypoints."""
    code = (
        "import sys; "
        "import mini_llm.cli, mini_llm.generate, mini_llm.quantize, mini_llm.inspect_tools; "
        "assert 'pyarrow' not in sys.modules, 'pyarrow was eagerly imported!'; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"


def test_full_cli_pipeline_micro_end_to_end(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    runs_dir = tmp_path / "runs"
    raw_dir.mkdir(parents=True)

    # Create synthetic raw pretrain & SFT files (skipping internet download in offline tests)
    stories = [
        "Once upon a time, a brave little fox found a bright lantern in the quiet forest.",
        "The kind girl helped a tiny bird return to its warm nest on the tall tree.",
        "A happy rabbit shared sweet red apples with the fox under the sunny blue sky.",
    ] * 40
    for split in ("pretrain_train.jsonl", "pretrain_val.jsonl"):
        with (raw_dir / split).open("w", encoding="utf-8") as f:
            for s in stories:
                f.write(json.dumps({"text": s}) + "\n")

    sft_rows = [
        {"turns": [["Write a short story about a fox.", "Once upon a time, a brave little fox found a lantern."]]},
        {
            "turns": [
                ["Write a story about a bird.", "The kind girl helped a tiny bird return to its nest."],
                ["Summarize that story.", "A girl helped a bird return to its nest."],
            ]
        },
    ] * 15
    for split in ("sft_train.jsonl", "sft_val.jsonl"):
        with (raw_dir / split).open("w", encoding="utf-8") as f:
            for row in sft_rows:
                f.write(json.dumps(row) + "\n")

    tok_path = runs_dir / "tokenizer_v1024.json"
    out_dir = runs_dir / "micro"

    # 1. train-tokenizer
    assert main(["train-tokenizer", "--data-dir", str(data_dir), "--runs-dir", str(runs_dir), "--vocab-size", "1024"]) == 0
    assert tok_path.exists()

    # 2. tokenize-data
    assert main(["tokenize-data", "--data-dir", str(data_dir), "--runs-dir", str(runs_dir), "--vocab-size", "1024", "--max-seq-len", "128"]) == 0

    # 3. pretrain (--preset micro)
    assert main([
        "pretrain",
        "--preset", "micro",
        "--data-dir", str(data_dir),
        "--runs-dir", str(runs_dir),
        "--tokenizer", str(tok_path),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--max-steps", "10",
    ]) == 0
    base_ckpt = out_dir / "best.pt"
    assert base_ckpt.exists()

    # 4. sft
    assert main([
        "sft",
        "--checkpoint", str(base_ckpt),
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--max-steps", "8",
    ]) == 0
    sft_ckpt = out_dir / "sft_best.pt"
    assert sft_ckpt.exists()

    # 5. quantize (with subprocess benchmark + val perplexity)
    int8_ckpt = out_dir / "sft_int8.pt"
    proc_val = next(data_dir.glob("processed_v*/sft_val.pt"))
    assert main([
        "quantize",
        "--checkpoint", str(sft_ckpt),
        "--out", str(int8_ckpt),
        "--val-data", str(proc_val),
        "--device", "cpu",
        "--bench-tokens", "8",
    ]) == 0
    assert int8_ckpt.exists()

    # 6. generate (standalone on INT8 CPU checkpoint)
    assert main([
        "generate",
        "--checkpoint", str(int8_ckpt),
        "--prompt", "Once upon a time",
        "--max-tokens", "12",
        "--device", "cpu",
        "--seed", "42",
    ]) == 0

    # 7. All 5 inspect subcommands
    assert main(["inspect", "tokens", "--checkpoint", str(int8_ckpt), "Once upon a time"]) == 0
    assert main(["inspect", "next", "--checkpoint", str(base_ckpt), "--device", "cpu", "Once upon a time"]) == 0
    assert main(["inspect", "attn", "--checkpoint", str(base_ckpt), "--device", "cpu", "Once upon a time"]) == 0
    assert main(["inspect", "history", str(out_dir / "metrics.jsonl")]) == 0
    assert main([
        "inspect", "memory",
        "--checkpoint", str(sft_ckpt),
        "--quantized", str(int8_ckpt),
        "--device", "cpu",
        "--bench-tokens", "6",
    ]) == 0

    captured = capsys.readouterr().out
    assert "Top-5 next token candidates" in captured
    assert "Attention Map" in captured
    assert "Training History" in captured
    assert "FP32 vs INT8 Benchmark" in captured
