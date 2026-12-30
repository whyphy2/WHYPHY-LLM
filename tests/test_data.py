"""Unit tests for TinyStoriesInstruct parser, 1A converter, chat loss masking, and memmap."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from mini_llm.data import (
    DEFAULT_SYSTEM_PROMPT,
    MemmapTokenDataset,
    SFTDataset,
    collate_sft_batch,
    convert_instruct_block_to_turns,
    format_chat_tokens,
    parse_instruct_block,
    tokenize_pretrain_file,
    tokenize_sft_file,
)
from mini_llm.tokenizer import (
    ASSISTANT_ID,
    BOS_ID,
    EOS_ID,
    EOT_ID,
    PAD_ID,
    SYSTEM_ID,
    USER_ID,
    BPETokenizer,
)

SAMPLE_INSTRUCT_BLOCK = """
Summary: A brave fox finds a glowing lantern and helps a lost rabbit get home.
Words: brave, lantern, forest
Features: Dialogue, MoralValue
Story: Once upon a time, a brave little fox walked through the quiet forest.
He found a bright lantern beside a tall pine tree.
"Hello!" said a lost rabbit. The fox used the lantern to guide the rabbit home safely.
"""


def _make_tokenizer() -> BPETokenizer:
    corpus = [
        SAMPLE_INSTRUCT_BLOCK,
        "You are a helpful storytelling assistant.",
        "Write a short story using these words: brave, lantern, forest.",
        "Can you summarize that story in one or two sentences?",
    ] * 10
    return BPETokenizer.train(corpus, vocab_size=340, seed=42)


def test_parse_instruct_block_and_1a_converter() -> None:
    block = parse_instruct_block(SAMPLE_INSTRUCT_BLOCK)
    assert block is not None
    assert "brave fox" in block.summary
    assert block.words == "brave, lantern, forest"
    assert "Dialogue" in block.features
    assert "bright lantern" in block.story

    # Invalid / empty blocks return None
    assert parse_instruct_block("Words: cat, dog\nStory: hi") is None

    # Across many draws, converter produces both single-turn and 2-turn conversations
    rng = random.Random(42)
    lengths = [len(convert_instruct_block_to_turns(block, rng)) for _ in range(100)]
    assert 1 in lengths
    assert 2 in lengths
    two_turn_ratio = sum(1 for x in lengths if x == 2) / len(lengths)
    assert 0.15 < two_turn_ratio < 0.55


def test_parse_instruct_block_with_summary_after_story() -> None:
    # Real TinyStoriesInstruct records often place the summary after the story body
    block = parse_instruct_block(
        "Words: brave, lantern, forest\n"
        "Story: \n"
        "Once upon a time, a brave little fox found a lantern.\n"
        "\n"
        "He carried it home through the forest.\n"
        "Summary: A brave fox finds a lantern and takes it home.\n"
    )
    assert block is not None
    assert block.story == (
        "Once upon a time, a brave little fox found a lantern.\n"
        "\n"
        "He carried it home through the forest."
    )
    assert block.summary == "A brave fox finds a lantern and takes it home."
    assert block.words == "brave, lantern, forest"


def test_chat_template_and_exact_assistant_only_loss_mask() -> None:
    tok = _make_tokenizer()
    turns = [
        ("Write a short story about a fox.", "Once upon a time, a fox smiled."),
        ("Summarize it.", "A fox smiled."),
    ]
    ids, mask = format_chat_tokens(tok, turns, system_prompt=DEFAULT_SYSTEM_PROMPT)

    assert ids[0] == BOS_ID and mask[0] == 0
    assert ids[1] == SYSTEM_ID and mask[1] == 0
    assert ids[-1] == EOS_ID and mask[-1] == 0  # trailing EOS never trained in multi-turn

    # Verify every token with mask == 1 decodes strictly to assistant bodies + their closing <|eot|>
    unmasked_tokens = [tid for tid, m in zip(ids, mask, strict=True) if m == 1]
    decoded_unmasked = tok.decode(unmasked_tokens, skip_special=False)
    assert decoded_unmasked == "Once upon a time, a fox smiled.<|eot|>A fox smiled.<|eot|>"

    # Control tokens other than assistant-closing <|eot|> must be masked
    for tid, m in zip(ids, mask, strict=True):
        if tid in {BOS_ID, EOS_ID, SYSTEM_ID, USER_ID, ASSISTANT_ID}:
            assert m == 0

    # Verify collate_sft_batch causal shift alignment
    x, y = collate_sft_batch(
        [(torch.tensor(ids, dtype=torch.int32), torch.tensor(mask, dtype=torch.uint8))],
        device=torch.device("cpu"),
    )
    assert x.shape == (1, len(ids) - 1)
    assert y.shape == (1, len(ids) - 1)
    # First non-masked target must be the first token of Turn 1 assistant body ("Once...")
    valid_targets = [int(t) for t in y[0].tolist() if t != -100]
    assert tok.decode(valid_targets, skip_special=False) == decoded_unmasked


def test_pretrain_memmap_delimiters_and_sft_drop_overlength(tmp_path: Path) -> None:
    tok = _make_tokenizer()

    # Pretrain JSONL -> uint16 memmap
    pre_jsonl = tmp_path / "pretrain.jsonl"
    stories = ["Once upon a time a fox ran.", "The little bird sang happily."] * 10
    with pre_jsonl.open("w", encoding="utf-8") as f:
        for s in stories:
            f.write(json.dumps({"text": s}) + "\n")

    bin_path = tmp_path / "pretrain.bin"
    n_tokens = tokenize_pretrain_file(pre_jsonl, tok, bin_path)
    assert n_tokens > 40

    raw_mem = np.memmap(bin_path, dtype=np.uint16, mode="r")
    assert int(raw_mem[0]) == BOS_ID
    assert int(raw_mem[-1]) == EOS_ID

    ds = MemmapTokenDataset(bin_path, seq_len=16)
    x, y = ds.sample_batch(4, np.random.default_rng(0), torch.device("cpu"))
    assert x.shape == (4, 16)
    assert y.shape == (4, 16)
    assert torch.equal(x[:, 1:], y[:, :-1])

    # SFT JSONL with one normal example and one intentionally over-length example
    sft_jsonl = tmp_path / "sft.jsonl"
    with sft_jsonl.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"turns": [["Tell a story.", "A fox ran home."]]}) + "\n")
        f.write(json.dumps({"turns": [["Tell a long story.", "fox " * 200]]}) + "\n")

    sft_pt = tmp_path / "sft.pt"
    stats = tokenize_sft_file(sft_jsonl, tok, sft_pt, max_seq_len=64)
    assert stats["kept"] == 1
    assert stats["dropped"] == 1

    sft_ds = SFTDataset(sft_pt)
    assert len(sft_ds) == 1
    # Test dynamic right padding across unequal-length examples
    ex0 = sft_ds[0]
    short_ids = ex0[0][:10]
    short_mask = ex0[1][:10]
    bx, by = collate_sft_batch([ex0, (short_ids, short_mask)], device=torch.device("cpu"))
    assert bx.shape[0] == 2
    assert (bx[1, 9:] == PAD_ID).all().item()
    assert (by[1, 9:] == -100).all().item()
