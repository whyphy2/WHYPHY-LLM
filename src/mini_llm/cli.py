"""Unified CLI entrypoint for `mini-llm` covering Proyek 1 (Stories) and Proyek 2 (Code v2)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from mini_llm.config import MODEL_PRESETS, get_preset
from mini_llm.data import iter_raw_stories, prepare_data, tokenize_all_data
from mini_llm.device import get_peak_rss_mb, resolve_device
from mini_llm.eval_code import evaluate_code_checkpoint, format_eval_code_report
from mini_llm.generate import (
    ChatSession,
    generate_completion,
    generate_fim,
    resolve_system_prompt,
)
from mini_llm.inspect_tools import (
    benchmark_checkpoint_isolated,
    format_attention_ascii,
    format_chat_turn_inspection,
    format_history_ascii,
    format_memory_report,
    format_next_token_inspection,
    format_token_inspection,
)
from mini_llm.quantize import QUANT_INT8, load_checkpoint, quantize_model_int8, save_checkpoint
from mini_llm.self_code_data import (
    build_self_code_dataset,
    import_local_code,
    iter_code_tokenizer_texts,
    tokenize_code_all_data,
)
from mini_llm.tokenizer import BPETokenizer
from mini_llm.train import run_pretrain, run_sft


def _default_tokenizer_path(runs_dir: str | Path, vocab_size: int, is_code: bool) -> Path:
    prefix = "tokenizer_code_v" if is_code else "tokenizer_v"
    return Path(runs_dir) / f"{prefix}{vocab_size}.json"


def _cmd_prepare_data(args: argparse.Namespace) -> int:
    stats = prepare_data(
        data_dir=args.data_dir,
        max_stories=args.max_stories,
        max_val_stories=args.max_val_stories,
        max_sft=args.max_sft,
        max_sft_val=args.max_sft_val,
        seed=args.seed,
        keep_raw_parquet=args.keep_parquet,
    )
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_build_self_code_data(args: argparse.Namespace) -> int:
    stats = build_self_code_dataset(
        data_dir=args.data_dir,
        n_pretrain=args.n_pretrain,
        n_val=args.n_val,
        n_sft=args.n_sft,
        n_sft_val=args.n_sft_val,
        n_fim_val=args.n_fim_val,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_import_local_code(args: argparse.Namespace) -> int:
    stats = import_local_code(
        source_dir=args.source,
        data_dir=args.data_dir,
        sft_file=args.sft_file,
    )
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_train_tokenizer(args: argparse.Namespace) -> int:
    raw_train = Path(args.data_dir) / "raw" / "pretrain_train.jsonl"
    if not raw_train.exists():
        raise FileNotFoundError(
            f"Missing {raw_train}. Run `mini-llm prepare-data` or `mini-llm build-self-code-data` first."
        )
    is_code = args.mode == "code"
    out_path = Path(args.out) if args.out else _default_tokenizer_path(args.runs_dir, args.vocab_size, is_code)
    print(
        f"[train-tokenizer] Training Byte-Level BPE (mode={args.mode}, vocab_size={args.vocab_size}, "
        f"max_chars={args.max_chars:,})..."
    )
    texts = iter_code_tokenizer_texts(args.data_dir) if is_code else iter_raw_stories(raw_train)
    tok = BPETokenizer.train(
        texts,
        vocab_size=args.vocab_size,
        max_chars=args.max_chars,
        seed=args.seed,
        mode=args.mode,
    )
    tok.save(out_path)
    print(f"[train-tokenizer] Saved {tok.vocab_size} tokens ({len(tok.merges)} merges, mode={args.mode}) -> {out_path}")
    return 0


def _cmd_tokenize_data(args: argparse.Namespace) -> int:
    tok_path = Path(args.tokenizer) if args.tokenizer else _default_tokenizer_path(args.runs_dir, args.vocab_size, False)
    tok = BPETokenizer.load(tok_path)
    print(f"[tokenize-data] Loaded tokenizer ({tok.vocab_size} tokens) from {tok_path}")
    stats = tokenize_all_data(tok, data_dir=args.data_dir, max_seq_len=args.max_seq_len)
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_tokenize_code_data(args: argparse.Namespace) -> int:
    tok_path = Path(args.tokenizer) if args.tokenizer else _default_tokenizer_path(args.runs_dir, args.vocab_size, True)
    tok = BPETokenizer.load(tok_path)
    print(
        f"[tokenize-code-data] Loaded tokenizer ({tok.vocab_size} tokens, mode={tok.pretoken_mode}) from {tok_path}"
    )
    stats = tokenize_code_all_data(
        tok,
        data_dir=args.data_dir,
        max_seq_len=args.max_seq_len,
        fim_rate=args.fim_rate,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_pretrain(args: argparse.Namespace) -> int:
    model_cfg, train_cfg, _ = get_preset(args.preset)
    is_code = model_cfg.name.startswith("code-")
    tok_path = (
        Path(args.tokenizer)
        if args.tokenizer
        else _default_tokenizer_path(args.runs_dir, model_cfg.vocab_size, is_code)
    )
    tok = BPETokenizer.load(tok_path)

    proc_dir = Path(args.data_dir) / f"processed_v{tok.vocab_size}"
    train_bin = Path(args.train_bin) if args.train_bin else proc_dir / "pretrain_train.bin"
    val_bin = Path(args.val_bin) if args.val_bin else proc_dir / "pretrain_val.bin"
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.runs_dir) / model_cfg.name

    summary = run_pretrain(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        tokenizer=tok,
        train_bin=train_bin,
        val_bin=val_bin,
        out_dir=out_dir,
        device_name=args.device,
        dtype_name=args.dtype,
        grad_checkpoint=args.grad_checkpoint,
        manual_attn=args.manual_attn,
        resume=args.resume,
        max_steps_override=args.max_steps,
    )
    print(
        f"[pretrain] Done! steps={summary.steps_completed} best_val={summary.best_val_loss:.4f} "
        f"best={summary.best_checkpoint}"
    )
    return 0


def _cmd_sft(args: argparse.Namespace) -> int:
    ckpt_path = Path(args.checkpoint)
    loaded = load_checkpoint(ckpt_path, device="cpu", load_train_state=False)
    preset_name = args.preset or loaded.config.name
    _, _, sft_cfg = get_preset(preset_name)

    proc_dir = Path(args.data_dir) / f"processed_v{loaded.tokenizer.vocab_size}"
    train_pt = Path(args.train_pt) if args.train_pt else proc_dir / "sft_train.pt"
    val_pt = Path(args.val_pt) if args.val_pt else proc_dir / "sft_val.pt"
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent

    summary = run_sft(
        base_checkpoint=ckpt_path,
        sft_cfg=sft_cfg,
        train_sft_pt=train_pt,
        val_sft_pt=val_pt,
        out_dir=out_dir,
        device_name=args.device,
        dtype_name=args.dtype,
        grad_checkpoint=args.grad_checkpoint,
        manual_attn=args.manual_attn,
        resume=args.resume,
        max_steps_override=args.max_steps,
    )
    print(
        f"[sft] Done! steps={summary.steps_completed} best_val={summary.best_val_loss:.4f} "
        f"best={summary.best_checkpoint}"
    )
    return 0


def _cmd_quantize(args: argparse.Namespace) -> int:
    ckpt_path = Path(args.checkpoint)
    out_path = Path(args.out) if args.out else ckpt_path.with_name(f"{ckpt_path.stem}_int8.pt")
    loaded = load_checkpoint(ckpt_path, device="cpu")
    q_model = quantize_model_int8(loaded.model)
    save_checkpoint(
        out_path,
        q_model,
        loaded.tokenizer,
        stage=loaded.stage,
        quantization=QUANT_INT8,
        system_prompt=loaded.system_prompt,
    )
    print(f"[quantize] Saved INT8 checkpoint -> {out_path}")

    if not args.skip_benchmark:
        fp32_stats = benchmark_checkpoint_isolated(
            ckpt_path, device_name=args.device, gen_tokens=args.bench_tokens, val_data=args.val_data
        )
        int8_stats = benchmark_checkpoint_isolated(
            out_path, device_name=args.device, gen_tokens=args.bench_tokens, val_data=args.val_data
        )
        print()
        print(format_memory_report(fp32_stats, int8_stats))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    loaded = load_checkpoint(args.checkpoint, device=device)

    print(args.prompt, end="", flush=True)
    res = generate_completion(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        device=device,
        seed=args.seed,
        on_token=lambda piece: print(piece, end="", flush=True),
    )
    print(
        f"\n\n[stats: {res.generated_tokens} tokens | {res.tokens_per_sec:.1f} tok/s | "
        f"stop={res.stopped_by} | rss={get_peak_rss_mb():.0f} MB]"
    )
    return 0


def _cmd_complete_fim(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    loaded = load_checkpoint(args.checkpoint, device=device)
    # Allow escaped newlines in CLI flags like --prefix "def add(a, b):\n    "
    prefix = args.prefix.replace("\\n", "\n")
    suffix = args.suffix.replace("\\n", "\n")

    res = generate_fim(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        prefix=prefix,
        suffix=suffix,
        max_new_tokens=args.max_tokens,
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        device=device,
        seed=args.seed,
    )
    print("=== FIM Filled Middle ===")
    print(res.text)
    print("\n=== Reconstructed Code ===")
    print(prefix + res.text + suffix)
    print(
        f"\n[stats: {res.generated_tokens} tokens | {res.tokens_per_sec:.1f} tok/s | "
        f"stop={res.stopped_by} | rss={get_peak_rss_mb():.0f} MB]"
    )
    return 0


def _cmd_eval_code(args: argparse.Namespace) -> int:
    report = evaluate_code_checkpoint(
        checkpoint_path=args.checkpoint,
        val_file=args.val_file,
        fim_file=args.fim_file,
        device_name=args.device,
        prompt_mode=args.prompt_mode,
        max_val_per_lang=args.max_val_per_lang,
        max_fim_samples=args.max_fim,
        max_new_tokens=args.max_tokens,
    )
    print(format_eval_code_report(report))
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    loaded = load_checkpoint(args.checkpoint, device=device)
    weight_mb = loaded.model.weight_memory_bytes() / (1024.0 * 1024.0)
    system_prompt = resolve_system_prompt(args.system, loaded.system_prompt, loaded.tokenizer)

    print(
        f"Loaded {loaded.quantization} model ({loaded.model.count_parameters():,} params | "
        f"{weight_mb:.2f} MB weights | stage={loaded.stage} | mode={loaded.tokenizer.pretoken_mode} | device={device.type})"
    )
    print("Commands: /reset  /inspect on|off  /stats  /quit\n")

    session = ChatSession(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        device=device,
        system_prompt=system_prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    inspect_on = bool(args.inspect)

    while True:
        try:
            user_text = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_text:
            continue

        if user_text == "/quit":
            print("Bye!")
            break
        if user_text == "/reset":
            session.reset()
            print("[chat] Conversation history cleared.")
            continue
        if user_text.startswith("/inspect"):
            parts = user_text.split()
            if len(parts) == 2 and parts[1].lower() in {"on", "off"}:
                inspect_on = parts[1].lower() == "on"
            else:
                inspect_on = not inspect_on
            print(f"[chat] Inspect mode: {'ON' if inspect_on else 'OFF'}")
            continue
        if user_text == "/stats":
            print(
                f"[stats] turns={len(session.history)} | weights={weight_mb:.2f} MB | "
                f"peak_rss={get_peak_rss_mb():.0f} MB | device={device.type}"
            )
            continue

        print("AI  > ", end="", flush=True)
        res, trimmed = session.send(
            user_text,
            collect_inspect=inspect_on,
            on_token=lambda piece: print(piece, end="", flush=True),
        )
        print()
        if trimmed > 0:
            print(f"[context trimmed: dropped {trimmed} oldest turn(s) to fit {loaded.config.max_seq_len} tokens]")
        if inspect_on:
            print(format_chat_turn_inspection(loaded.tokenizer, res))
        else:
            print(
                f"[stats: {res.generated_tokens} tokens | {res.tokens_per_sec:.1f} tok/s | "
                f"peak RAM: {get_peak_rss_mb():.0f} MB]"
            )
        print()
    return 0


def _cmd_inspect_tokens(args: argparse.Namespace) -> int:
    if args.checkpoint:
        tok = load_checkpoint(args.checkpoint, device="cpu").tokenizer
    else:
        tok_path = Path(args.tokenizer) if args.tokenizer else Path("runs/tokenizer_v4096.json")
        tok = BPETokenizer.load(tok_path)
    print(format_token_inspection(tok, args.text, allow_special=args.allow_special))
    return 0


def _cmd_inspect_next(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    loaded = load_checkpoint(args.checkpoint, device=device)
    print(
        format_next_token_inspection(
            loaded.model,
            loaded.tokenizer,
            args.prompt,
            top_k=args.top_k,
            device=device,
        )
    )
    return 0


def _cmd_inspect_attn(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    loaded = load_checkpoint(args.checkpoint, device=device)
    head_arg: str | int = args.head if args.head.lower() == "avg" else int(args.head)
    print(
        format_attention_ascii(
            loaded.model,
            loaded.tokenizer,
            args.prompt,
            layer=args.layer,
            head=head_arg,
            device=device,
            max_tokens=args.max_tokens,
        )
    )
    return 0


def _cmd_inspect_history(args: argparse.Namespace) -> int:
    print(format_history_ascii(args.metrics))
    return 0


def _cmd_inspect_memory(args: argparse.Namespace) -> int:
    base_stats = benchmark_checkpoint_isolated(
        args.checkpoint, device_name=args.device, gen_tokens=args.bench_tokens, val_data=args.val_data
    )
    quant_stats = (
        benchmark_checkpoint_isolated(
            args.quantized, device_name=args.device, gen_tokens=args.bench_tokens, val_data=args.val_data
        )
        if args.quantized
        else None
    )
    print(format_memory_report(base_stats, quant_stats))
    return 0


def build_parser() -> argparse.ArgumentParser:
    preset_choices = sorted(MODEL_PRESETS)
    parser = argparse.ArgumentParser(
        prog="mini-llm",
        description="WHYPHY-LLM: Memory-efficient modern Mini-LLM built from scratch in PyTorch (Stories v1 + Self-Made Code v2).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # prepare-data (v1 TinyStories)
    p_prep = sub.add_parser("prepare-data", help="Stream curated TinyStories & TinyStoriesInstruct subsets (v1)")
    p_prep.add_argument("--data-dir", default="data")
    p_prep.add_argument("--max-stories", type=int, default=180_000)
    p_prep.add_argument("--max-val-stories", type=int, default=4_000)
    p_prep.add_argument("--max-sft", type=int, default=25_000)
    p_prep.add_argument("--max-sft-val", type=int, default=1_500)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--keep-parquet", action="store_true")
    p_prep.set_defaults(func=_cmd_prepare_data)

    # build-self-code-data (v2 100% offline self-made 4-language dataset)
    p_bcode = sub.add_parser(
        "build-self-code-data",
        help="Generate 100% offline verified 4-language bilingual (ID/EN) code dataset (zero public downloads)",
    )
    p_bcode.add_argument("--data-dir", default="data/code")
    p_bcode.add_argument("--n-pretrain", type=int, default=10_000)
    p_bcode.add_argument("--n-val", type=int, default=800)
    p_bcode.add_argument("--n-sft", type=int, default=10_000)
    p_bcode.add_argument("--n-sft-val", type=int, default=600)
    p_bcode.add_argument("--n-fim-val", type=int, default=160)
    p_bcode.add_argument("--seed", type=int, default=42)
    p_bcode.set_defaults(func=_cmd_build_self_code_data)

    # import-local-code (v2 user custom code importer)
    p_imp = sub.add_parser(
        "import-local-code",
        help="Import your own local .py/.js/.ts/.sql files (and optional SFT JSONL) into data/code/raw/",
    )
    p_imp.add_argument("--source", required=True)
    p_imp.add_argument("--sft-file", default=None)
    p_imp.add_argument("--data-dir", default="data/code")
    p_imp.set_defaults(func=_cmd_import_local_code)

    # train-tokenizer
    p_tok = sub.add_parser("train-tokenizer", help="Train Byte-Level BPE tokenizer from scratch (v1 or code mode)")
    p_tok.add_argument("--data-dir", default="data")
    p_tok.add_argument("--runs-dir", default="runs")
    p_tok.add_argument("--vocab-size", type=int, default=4096)
    p_tok.add_argument("--mode", default="v1", choices=["v1", "code"])
    p_tok.add_argument("--max-chars", type=int, default=12_000_000)
    p_tok.add_argument("--seed", type=int, default=42)
    p_tok.add_argument("--out", default=None)
    p_tok.set_defaults(func=_cmd_train_tokenizer)

    # tokenize-data (v1)
    p_tdata = sub.add_parser("tokenize-data", help="Encode v1 datasets to uint16 memmap & packed SFT tensors")
    p_tdata.add_argument("--data-dir", default="data")
    p_tdata.add_argument("--runs-dir", default="runs")
    p_tdata.add_argument("--vocab-size", type=int, default=4096)
    p_tdata.add_argument("--tokenizer", default=None)
    p_tdata.add_argument("--max-seq-len", type=int, default=512)
    p_tdata.set_defaults(func=_cmd_tokenize_data)

    # tokenize-code-data (v2 with FIM + heterogeneous SFT)
    p_tcode = sub.add_parser(
        "tokenize-code-data",
        help="Encode v2 code datasets with 50% PSM FIM pretraining & bilingual SFT + FIM replay",
    )
    p_tcode.add_argument("--data-dir", default="data/code")
    p_tcode.add_argument("--runs-dir", default="runs")
    p_tcode.add_argument("--vocab-size", type=int, default=4096)
    p_tcode.add_argument("--tokenizer", default=None)
    p_tcode.add_argument("--max-seq-len", type=int, default=768)
    p_tcode.add_argument("--fim-rate", type=float, default=0.5)
    p_tcode.add_argument("--seed", type=int, default=42)
    p_tcode.set_defaults(func=_cmd_tokenize_code_data)

    # pretrain
    p_pre = sub.add_parser("pretrain", help="Stage 1: Pretrain base language model")
    p_pre.add_argument("--preset", default="small", choices=preset_choices)
    p_pre.add_argument("--data-dir", default="data")
    p_pre.add_argument("--runs-dir", default="runs")
    p_pre.add_argument("--tokenizer", default=None)
    p_pre.add_argument("--train-bin", default=None)
    p_pre.add_argument("--val-bin", default=None)
    p_pre.add_argument("--out-dir", default=None)
    p_pre.add_argument("--device", default="auto")
    p_pre.add_argument("--dtype", default="auto")
    p_pre.add_argument("--grad-checkpoint", action="store_true")
    p_pre.add_argument("--manual-attn", action="store_true")
    p_pre.add_argument("--resume", action="store_true")
    p_pre.add_argument("--max-steps", type=int, default=None)
    p_pre.set_defaults(func=_cmd_pretrain)

    # sft
    p_sft = sub.add_parser("sft", help="Stage 2: Supervised fine-tuning with length-bucketed batching")
    p_sft.add_argument("--checkpoint", required=True)
    p_sft.add_argument("--preset", default=None, choices=preset_choices)
    p_sft.add_argument("--data-dir", default="data")
    p_sft.add_argument("--train-pt", default=None)
    p_sft.add_argument("--val-pt", default=None)
    p_sft.add_argument("--out-dir", default=None)
    p_sft.add_argument("--device", default="auto")
    p_sft.add_argument("--dtype", default="auto")
    p_sft.add_argument("--grad-checkpoint", action="store_true")
    p_sft.add_argument("--manual-attn", action="store_true")
    p_sft.add_argument("--resume", action="store_true")
    p_sft.add_argument("--max-steps", type=int, default=None)
    p_sft.set_defaults(func=_cmd_sft)

    # quantize
    p_q = sub.add_parser("quantize", help="Quantize checkpoint to from-scratch per-channel INT8")
    p_q.add_argument("--checkpoint", required=True)
    p_q.add_argument("--out", default=None)
    p_q.add_argument("--val-data", default=None)
    p_q.add_argument("--device", default="cpu")
    p_q.add_argument("--bench-tokens", type=int, default=32)
    p_q.add_argument("--skip-benchmark", action="store_true")
    p_q.set_defaults(func=_cmd_quantize)

    # generate
    p_gen = sub.add_parser("generate", help="Generate text/code completion from a checkpoint")
    p_gen.add_argument("--checkpoint", required=True)
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--max-tokens", type=int, default=160)
    p_gen.add_argument("--temp", type=float, default=0.8)
    p_gen.add_argument("--top-k", type=int, default=40)
    p_gen.add_argument("--top-p", type=float, default=0.9)
    p_gen.add_argument("--device", default="auto")
    p_gen.add_argument("--seed", type=int, default=None)
    p_gen.set_defaults(func=_cmd_generate)

    # complete-fim
    p_fim = sub.add_parser("complete-fim", help="Fill-in-the-Middle (FIM) code completion between prefix and suffix")
    p_fim.add_argument("--checkpoint", required=True)
    p_fim.add_argument("--prefix", required=True)
    p_fim.add_argument("--suffix", default="")
    p_fim.add_argument("--max-tokens", type=int, default=160)
    p_fim.add_argument("--temp", type=float, default=0.2)
    p_fim.add_argument("--top-k", type=int, default=40)
    p_fim.add_argument("--top-p", type=float, default=0.9)
    p_fim.add_argument("--device", default="auto")
    p_fim.add_argument("--seed", type=int, default=None)
    p_fim.set_defaults(func=_cmd_complete_fim)

    # eval-code
    p_ev = sub.add_parser("eval-code", help="Evaluate code model (4-lang PPL, Python sandbox, delimiter lexer, FIM)")
    p_ev.add_argument("--checkpoint", required=True)
    p_ev.add_argument("--val-file", default="data/code/raw/pretrain_val.jsonl")
    p_ev.add_argument("--fim-file", default="data/code/raw/fim_val.jsonl")
    p_ev.add_argument("--prompt-mode", default="auto", choices=["auto", "base", "chat"])
    p_ev.add_argument("--max-val-per-lang", type=int, default=80)
    p_ev.add_argument("--max-fim", type=int, default=40)
    p_ev.add_argument("--max-tokens", type=int, default=160)
    p_ev.add_argument("--device", default="cpu")
    p_ev.set_defaults(func=_cmd_eval_code)

    # chat
    p_chat = sub.add_parser("chat", help="Interactive multi-turn chat in terminal")
    p_chat.add_argument("--checkpoint", required=True)
    p_chat.add_argument("--device", default="auto")
    p_chat.add_argument("--inspect", action="store_true")
    p_chat.add_argument("--temp", type=float, default=0.7)
    p_chat.add_argument("--top-k", type=int, default=40)
    p_chat.add_argument("--top-p", type=float, default=0.9)
    p_chat.add_argument("--max-tokens", type=int, default=180)
    p_chat.add_argument("--system", default=None)
    p_chat.set_defaults(func=_cmd_chat)

    # inspect subcommands
    p_ins = sub.add_parser("inspect", help="Inspect tokens, probabilities, attention, loss history, and memory")
    ins_sub = p_ins.add_subparsers(dest="inspect_cmd", required=True)

    pi_tok = ins_sub.add_parser("tokens", help="Show exact token breakdown and compression ratio")
    pi_tok.add_argument("text")
    pi_tok.add_argument("--tokenizer", default=None)
    pi_tok.add_argument("--checkpoint", default=None)
    pi_tok.add_argument("--allow-special", action="store_true")
    pi_tok.set_defaults(func=_cmd_inspect_tokens)

    pi_next = ins_sub.add_parser("next", help="Show top-k next-token probability bars and logits")
    pi_next.add_argument("prompt")
    pi_next.add_argument("--checkpoint", required=True)
    pi_next.add_argument("--top-k", type=int, default=5)
    pi_next.add_argument("--device", default="auto")
    pi_next.set_defaults(func=_cmd_inspect_next)

    pi_attn = ins_sub.add_parser("attn", help="Show pure-ASCII attention heatmap via manual attention")
    pi_attn.add_argument("prompt")
    pi_attn.add_argument("--checkpoint", required=True)
    pi_attn.add_argument("--layer", type=int, default=-1)
    pi_attn.add_argument("--head", default="avg")
    pi_attn.add_argument("--max-tokens", type=int, default=16)
    pi_attn.add_argument("--device", default="auto")
    pi_attn.set_defaults(func=_cmd_inspect_attn)

    pi_hist = ins_sub.add_parser("history", help="Render ASCII loss curve from metrics.jsonl")
    pi_hist.add_argument("metrics")
    pi_hist.set_defaults(func=_cmd_inspect_history)

    pi_mem = ins_sub.add_parser("memory", help="Run isolated subprocess memory/speed/perplexity benchmark")
    pi_mem.add_argument("--checkpoint", required=True)
    pi_mem.add_argument("--quantized", default=None)
    pi_mem.add_argument("--val-data", default=None)
    pi_mem.add_argument("--device", default="cpu")
    pi_mem.add_argument("--bench-tokens", type=int, default=32)
    pi_mem.set_defaults(func=_cmd_inspect_memory)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
