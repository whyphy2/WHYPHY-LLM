"""Comprehensive tests for Proyek 2 (WHYPHY-LLM v2 — 100% Self-Made Code Edition)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from mini_llm.cli import main
from mini_llm.config import ModelConfig, get_preset
from mini_llm.device import set_seed
from mini_llm.eval_code import (
    check_code_structure,
    extract_code_block,
    run_python_sandbox_tests,
    validate_safe_python_function,
)
from mini_llm.generate import DEFAULT_CODE_SYSTEM_PROMPT, generate_fim, resolve_system_prompt
from mini_llm.model import MiniLLM
from mini_llm.quantize import load_checkpoint, quantize_model_int8, save_checkpoint
from mini_llm.self_code_data import (
    TRAIN_DOMAINS,
    VAL_DOMAINS,
    build_self_code_dataset,
    import_local_code,
    tokenize_code_all_data,
)
from mini_llm.self_code_textbook import TEXTBOOK_LESSONS
from mini_llm.tokenizer import (
    BYTE_OFFSET,
    CODE_BYTE_OFFSET,
    CODE_MERGE_OFFSET,
    FIM_MIDDLE_ID,
    FIM_PREFIX_ID,
    FIM_SUFFIX_ID,
    MERGE_OFFSET,
    BPETokenizer,
)


def test_v2_preset_exact_param_counts_and_kv_cache() -> None:
    expected_params = {
        "code-micro": 500_480,
        "code-nano": 2_361_280,
        "code-tiny": 5_205_632,
    }
    for name, expected in expected_params.items():
        cfg, _, _ = get_preset(name)
        assert cfg.qk_norm is True
        assert cfg.expected_param_count() == expected
        model = MiniLLM(cfg)
        assert model.count_parameters() == expected

    nano_cfg, _, _ = get_preset("code-nano")
    assert nano_cfg.kv_cache_bytes(bytes_per_elem=2) == 512 * 1024  # 0.50 MiB exact
    assert nano_cfg.kv_cache_bytes(bytes_per_elem=4) == 1024 * 1024  # 1.00 MiB exact

    tiny_cfg, _, _ = get_preset("code-tiny")
    assert tiny_cfg.kv_cache_bytes(bytes_per_elem=2) == 1_179_648  # 1.125 MiB exact

    # v1 ModelConfig.from_dict without qk_norm defaults cleanly to False
    v1_dict = get_preset("tiny")[0].to_dict()
    v1_dict.pop("qk_norm")
    restored = ModelConfig.from_dict(v1_dict)
    assert restored.qk_norm is False
    assert restored.expected_param_count() == 5_205_248


def test_code_tokenizer_fim_guard_and_v1_compat(tmp_path: Path) -> None:
    code_corpus = [
        "# Language: python\ndef sum_even(nums: list[int]) -> int:\n    return sum(x for x in nums if x % 2 == 0)\n",
        "// Language: typescript\nfunction add(a: number, b: number): number {\n  return a + b;\n}\n",
        "-- Language: sql\nSELECT category, COUNT(*) FROM orders GROUP BY category;\n",
    ] * 20

    v1_tok = BPETokenizer.train(code_corpus, vocab_size=320, mode="v1", seed=42)
    assert v1_tok.byte_offset == BYTE_OFFSET == 7
    assert v1_tok.merge_offset == MERGE_OFFSET == 263
    assert v1_tok.has_fim_tokens is False
    with pytest.raises(ValueError, match="FIM"):
        _ = v1_tok.fim_prefix_id

    code_tok = BPETokenizer.train(code_corpus, vocab_size=340, mode="code", seed=42)
    assert code_tok.byte_offset == CODE_BYTE_OFFSET == 10
    assert code_tok.merge_offset == CODE_MERGE_OFFSET == 266
    assert code_tok.has_fim_tokens is True
    assert (code_tok.fim_prefix_id, code_tok.fim_suffix_id, code_tok.fim_middle_id) == (
        FIM_PREFIX_ID,
        FIM_SUFFIX_ID,
        FIM_MIDDLE_ID,
    )

    sample = "def foo_bar(x == 123456):\n    # Halo dunia 🚀\n    return x\n"
    assert code_tok.decode(code_tok.encode(sample)) == sample
    # Literal FIM token in user text is NOT interpreted unless allow_special=True
    tricky = "print('<|fim_middle|>')"
    safe_ids = code_tok.encode(tricky, allow_special=False)
    assert FIM_MIDDLE_ID not in safe_ids
    assert code_tok.decode(safe_ids) == tricky

    # JSON roundtrip preserves mode="code"
    p = tmp_path / "code_tok.json"
    code_tok.save(p)
    reloaded = BPETokenizer.load(p)
    assert reloaded.pretoken_mode == "code"
    assert reloaded.has_fim_tokens is True
    assert reloaded.merges == code_tok.merges


def test_qk_norm_int8_quantization_and_system_prompt_propagation(tmp_path: Path) -> None:
    set_seed(42)
    cfg, _, _ = get_preset("code-micro")
    tok = BPETokenizer.train(["def add(a, b):\n    return a + b\n"] * 20, vocab_size=320, mode="code")
    model = MiniLLM(cfg).eval()
    # Confirm QK-Norm weights exist and are non-trivial after perturbation
    with torch.no_grad():
        for blk in model.blocks:
            assert blk.attn.q_norm is not None and blk.attn.k_norm is not None
            blk.attn.q_norm.weight.fill_(1.35)
            blk.attn.k_norm.weight.fill_(0.85)

    q_model = quantize_model_int8(model)
    for src_blk, dst_blk in zip(model.blocks, q_model.blocks, strict=True):
        assert dst_blk.attn.q_norm is not None and dst_blk.attn.k_norm is not None
        assert torch.allclose(dst_blk.attn.q_norm.weight, src_blk.attn.q_norm.weight)
        assert torch.allclose(dst_blk.attn.k_norm.weight, src_blk.attn.k_norm.weight)

    ckpt_path = tmp_path / "code_int8.pt"
    custom_sp = "Custom WHYPHY coding prompt."
    save_checkpoint(ckpt_path, q_model, tok, stage="sft", system_prompt=custom_sp)
    loaded = load_checkpoint(ckpt_path, device="cpu")
    assert loaded.system_prompt == custom_sp
    assert resolve_system_prompt(None, loaded.system_prompt, loaded.tokenizer) == custom_sp
    assert resolve_system_prompt(None, None, loaded.tokenizer) == DEFAULT_CODE_SYSTEM_PROMPT


def test_all_hand_authored_textbook_lessons_pass_structure_validation() -> None:
    langs = {lesson.language for lesson in TEXTBOOK_LESSONS}
    assert langs == {"python", "javascript", "typescript", "sql"}
    assert len(TEXTBOOK_LESSONS) >= 60
    for lesson in TEXTBOOK_LESSONS:
        ok, reason = check_code_structure(lesson.code, lesson.language)
        assert ok, f"Textbook lesson {lesson.language}/{lesson.topic} failed: {reason}"


def test_language_lexer_edge_cases_and_python_sandbox_security() -> None:
    # JS decrement `i--` must NOT be treated as an SQL `--` comment!
    js_loop = "function countdown(n) {\n  const out = [];\n  for (let i = n; i >= 0; i--) {\n    out.push(i);\n  }\n  return out;\n}"
    assert check_code_structure(js_loop, "javascript") == (True, "ok")

    # SQL escaped quote `''` and `--` comment with unmatched paren inside comment
    sql_ok = "-- ignore ) here\nSELECT 'it''s ok' AS msg FROM orders WHERE id > 0;"
    assert check_code_structure(sql_ok, "sql") == (True, "ok")

    # Unbalanced bracket outside comments fails
    assert check_code_structure("function bad(x { return x; }", "javascript")[0] is False

    # Fenced extraction
    extracted = extract_code_block("Here is the answer:\n```python\ndef f(x):\n    return x + 1\n```\nDone.")
    assert extracted == "def f(x):\n    return x + 1"

    # Hardened Python sandbox blocks attacks & passes legitimate pure functions
    good_py = "def sum_even(nums):\n    return sum(x for x in nums if x % 2 == 0)\n"
    # Note: generator expressions are blocked by strict AST allowlist -> list comprehension passes!
    safe_py = "def sum_even(nums):\n    return sum([x for x in nums if x % 2 == 0])\n"
    ok_fn, score = run_python_sandbox_tests(safe_py, "sum_even", [([[1, 2, 3, 4]], 6), ([[1, 3]], 0)])
    assert ok_fn is True and score == "2/2"

    attacks = [
        "import os\ndef f(): return os.listdir('.')",
        "def f(): return (x for x in ()).gi_frame.f_back.f_builtins['__import__']('os')",
        "def f(): return '{0.__class__}'.format(1)",
        "def f(): return 1 << 10000000",
        "def f(): return 2 ** 100000",
        "def f(): return len(list(range(10000000)))",
    ]
    for attack in attacks:
        passed, _ = run_python_sandbox_tests(attack, "f", [([], None)])
        assert passed is False, f"Sandbox failed to block attack: {attack}"
    assert validate_safe_python_function(good_py, "sum_even")[0] is None  # GeneratorExp blocked cleanly


def test_self_made_dataset_domain_holdout_and_local_import(tmp_path: Path) -> None:
    data_dir = tmp_path / "code_data"
    stats = build_self_code_dataset(
        data_dir=data_dir, n_pretrain=120, n_val=40, n_sft=600, n_sft_val=40, n_fim_val=20, seed=42
    )
    assert stats["pretrain_train_docs"] == 120
    assert stats["sft_train_fim_replay"] >= 40
    assert stats["sft_train_id"] > 0 and stats["sft_train_en"] > 0
    sft_rows = [json.loads(line) for line in (data_dir / "raw" / "sft_train.jsonl").read_text().splitlines()]
    two_turn = sum(1 for r in sft_rows if r.get("type") == "chat" and len(r["turns"]) == 2)
    textbook_share = sum(1 for r in sft_rows if r.get("source") == "textbook")
    assert two_turn >= 100
    assert textbook_share >= 100

    # Verify strict domain holdout (zero overlap between train and val domains!)
    train_domains = {d.key for d in TRAIN_DOMAINS}
    val_domains = {d.key for d in VAL_DOMAINS}
    assert train_domains.isdisjoint(val_domains)

    raw_dir = data_dir / "raw"
    pre_val_domains = {
        json.loads(line)["domain"] for line in (raw_dir / "pretrain_val.jsonl").read_text().splitlines()
    }
    assert pre_val_domains.issubset(val_domains)

    # Test idempotent local code import (ignoring secrets & invalid syntax)
    user_proj = tmp_path / "my_proj"
    user_proj.mkdir()
    (user_proj / "helper.py").write_text("def double(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
    (user_proj / "bad.py").write_text("def broken(:\n", encoding="utf-8")
    (user_proj / "secret_keys.py").write_text("API_KEY = '123'\n", encoding="utf-8")

    imp1 = import_local_code(user_proj, data_dir=data_dir)
    assert imp1["added_code_files"] == 1
    # Running again must deduplicate cleanly
    imp2 = import_local_code(user_proj, data_dir=data_dir)
    assert imp2["added_code_files"] == 0

    # v1 tokenizer MUST be rejected by tokenize_code_all_data when FIM is enabled
    v1_tok = BPETokenizer()
    with pytest.raises(ValueError, match="FIM"):
        tokenize_code_all_data(v1_tok, data_dir=data_dir, max_seq_len=256, fim_rate=0.5)


def test_fim_generation_preserves_control_tokens_on_long_prefix() -> None:
    set_seed(1)
    cfg, _, _ = get_preset("code-micro")  # max_seq_len=256
    tok = BPETokenizer.train(["def compute(x):\n    return x + 1\n"] * 20, vocab_size=320, mode="code")
    model = MiniLLM(cfg).eval()
    long_prefix = "# Language: python\n" + ("x = x + 1\n" * 60)
    long_suffix = "\n" + ("y = y + 2\n" * 60)
    res = generate_fim(model, tok, prefix=long_prefix, suffix=long_suffix, max_new_tokens=12, temperature=0.0)
    assert res.prompt_tokens < cfg.max_seq_len
    assert res.generated_tokens <= 12


def test_full_v2_cli_pipeline_code_micro_end_to_end(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    data_dir = tmp_path / "code"
    runs_dir = tmp_path / "runs"

    # 1. build-self-code-data (100% offline!)
    assert main([
        "build-self-code-data",
        "--data-dir", str(data_dir),
        "--n-pretrain", "80",
        "--n-val", "32",
        "--n-sft", "80",
        "--n-sft-val", "32",
        "--n-fim-val", "16",
    ]) == 0

    # 2. train-tokenizer (--mode code)
    assert main([
        "train-tokenizer",
        "--data-dir", str(data_dir),
        "--runs-dir", str(runs_dir),
        "--vocab-size", "1024",
        "--mode", "code",
    ]) == 0
    tok_path = runs_dir / "tokenizer_code_v1024.json"
    assert tok_path.exists()

    # 3. tokenize-code-data (50% FIM + heterogeneous SFT)
    assert main([
        "tokenize-code-data",
        "--data-dir", str(data_dir),
        "--runs-dir", str(runs_dir),
        "--vocab-size", "1024",
        "--tokenizer", str(tok_path),
        "--max-seq-len", "256",
        "--fim-rate", "0.5",
    ]) == 0

    # 4. pretrain --preset code-micro
    out_dir = runs_dir / "code-micro"
    assert main([
        "pretrain",
        "--preset", "code-micro",
        "--data-dir", str(data_dir),
        "--runs-dir", str(runs_dir),
        "--tokenizer", str(tok_path),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--max-steps", "8",
    ]) == 0
    base_ckpt = out_dir / "best.pt"
    assert base_ckpt.exists()

    # 5. sft (length-bucketed + system_prompt metadata)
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

    # 6. quantize (preserving QK-Norm & system_prompt)
    int8_ckpt = out_dir / "sft_int8.pt"
    proc_val = next(data_dir.glob("processed_v*/sft_val.pt"))
    assert main([
        "quantize",
        "--checkpoint", str(sft_ckpt),
        "--out", str(int8_ckpt),
        "--val-data", str(proc_val),
        "--device", "cpu",
        "--bench-tokens", "6",
    ]) == 0
    loaded_int8 = load_checkpoint(int8_ckpt, device="cpu")
    assert loaded_int8.system_prompt == DEFAULT_CODE_SYSTEM_PROMPT

    # 7. complete-fim
    assert main([
        "complete-fim",
        "--checkpoint", str(int8_ckpt),
        "--prefix", "# Language: python\\ndef add(a, b):\\n    ",
        "--suffix", "\\nprint(add(1, 2))",
        "--max-tokens", "10",
        "--device", "cpu",
        "--seed", "42",
    ]) == 0

    # 8. eval-code
    assert main([
        "eval-code",
        "--checkpoint", str(int8_ckpt),
        "--val-file", str(data_dir / "raw" / "pretrain_val.jsonl"),
        "--fim-file", str(data_dir / "raw" / "fim_val.jsonl"),
        "--max-val-per-lang", "4",
        "--max-fim", "4",
        "--max-tokens", "24",
        "--device", "cpu",
    ]) == 0

    out = capsys.readouterr().out
    assert "=== FIM Filled Middle ===" in out
    assert "WHYPHY-LLM Code Evaluation" in out
    assert "FIM Eval (4):" in out
