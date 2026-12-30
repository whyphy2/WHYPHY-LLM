"""Streaming dataset preparation, TinyStoriesInstruct 1A converter, and memmap/SFT loaders.

Design invariants:
- `pyarrow` is imported lazily inside Parquet readers so inference commands keep RSS minimal.
- Raw TinyStoriesInstruct (2.66 GB) is streamed over HTTP and stopped early once `--max-sft`
  valid blocks are parsed (keeping total data footprint well under 1.5 GB).
- Pretraining stories are serialized as `<|bos|> + story + <|eos|>` in flat `uint16` memmap files.
- SFT conversations use explicit literal `\\n` tokens and assistant-only loss masking
  (training strictly on assistant content + closing `<|eot|>`, never `<|eos|>`).
- SFT examples exceeding `max_seq_len` are dropped (never truncated) to prevent NaN loss.
"""

from __future__ import annotations

import json
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch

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

TINYSTORIES_TRAIN_SHARD0_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    "data/train-00000-of-00004-2d5a1467fff1081b.parquet"
)
TINYSTORIES_VAL_SHARD_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    "data/validation-00000-of-00001-869c898b519ad725.parquet"
)
TINYSTORIES_INSTRUCT_TRAIN_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/resolve/main/"
    "TinyStories-Instruct-train.txt"
)
TINYSTORIES_INSTRUCT_VAL_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/resolve/main/"
    "TinyStories-Instruct-valid.txt"
)

DEFAULT_SYSTEM_PROMPT = "You are a helpful storytelling assistant."


@dataclass(frozen=True)
class InstructBlock:
    """Parsed fields from one `<|endoftext|>`-delimited TinyStoriesInstruct record."""

    story: str
    summary: str = ""
    words: str = ""
    features: str = ""
    random_sentence: str = ""


def parse_instruct_block(raw_block: str) -> InstructBlock | None:
    """Parse a TinyStoriesInstruct block into structured fields.

    Returns None if the block lacks a usable non-empty Story body.
    """
    text = raw_block.strip()
    if not text:
        return None

    summary = ""
    words = ""
    features = ""
    random_sentence = ""
    story_lines: list[str] = []
    in_story = False

    for line in text.splitlines():
        stripped = line.strip()
        lower = stripped.lower()
        # Fields can appear before or after the story, so any field label ends the story body
        if lower.startswith(("summary:", "words:", "features:", "random sentence:")):
            in_story = False

        if in_story:
            story_lines.append(line)
        elif lower.startswith("summary:"):
            summary = stripped.split(":", 1)[1].strip()
        elif lower.startswith("words:"):
            words = stripped.split(":", 1)[1].strip()
        elif lower.startswith("features:"):
            features = stripped.split(":", 1)[1].strip()
        elif lower.startswith("random sentence:"):
            random_sentence = stripped.split(":", 1)[1].strip()
        elif lower.startswith("story:"):
            in_story = True
            first_part = stripped.split(":", 1)[1].strip()
            if first_part:
                story_lines.append(first_part)

    story = "\n".join(story_lines).strip()
    if len(story) < 20:
        return None

    return InstructBlock(
        story=story,
        summary=summary,
        words=words,
        features=features,
        random_sentence=random_sentence,
    )


def _format_feature_clause(features: str) -> str:
    cleaned = [f.strip() for f in features.split(",") if f.strip()]
    if not cleaned:
        return ""
    readable = ", ".join(cleaned)
    return f" Include these story elements: {readable}."


def convert_instruct_block_to_turns(
    block: InstructBlock,
    rng: random.Random,
) -> list[tuple[str, str]]:
    """Convert one InstructBlock into natural single-turn (~65%) or 2-turn (~35%) chat turns (Option 1A)."""
    want_two_turn = bool(block.summary) and (bool(block.words) or bool(block.features)) and rng.random() < 0.35

    if want_two_turn:
        if block.words:
            t1_templates = [
                f"Write a short story using these words: {block.words}.{_format_feature_clause(block.features)}",
                f"Please write a simple story that includes the words: {block.words}.",
                f"Can you tell me a story with the words {block.words}?",
            ]
        else:
            t1_templates = [
                f"Write a short story with these elements: {block.features}.",
                f"Tell me a short story featuring: {block.features}.",
            ]
        t2_templates = [
            "Can you summarize that story in one or two sentences?",
            "What is the main summary of the story you just wrote?",
            "Give me a short summary of that story.",
        ]
        return [
            (rng.choice(t1_templates).strip(), block.story),
            (rng.choice(t2_templates), block.summary),
        ]

    # Single-turn candidates
    candidates: list[tuple[str, str]] = []
    if block.words:
        candidates.append(
            (
                rng.choice(
                    [
                        f"Write a short story using these words: {block.words}.{_format_feature_clause(block.features)}",
                        f"Write a story that includes: {block.words}.",
                    ]
                ).strip(),
                block.story,
            )
        )
    if block.summary:
        candidates.append(
            (
                rng.choice(
                    [
                        f"Write a short story based on this summary: {block.summary}",
                        f"Turn this summary into a short story: {block.summary}",
                    ]
                ),
                block.story,
            )
        )
        # Reverse task: Story -> Summary
        candidates.append(
            (
                rng.choice(
                    [
                        f"Summarize the following story in one or two sentences:\n{block.story}",
                        f"What happens in this story? Give a brief summary:\n{block.story}",
                    ]
                ),
                block.summary,
            )
        )
    if block.random_sentence:
        candidates.append(
            (
                f'Write a short story that includes this sentence: "{block.random_sentence}"',
                block.story,
            )
        )
    if not candidates:
        candidates.append(("Write a short children's story.", block.story))

    return [rng.choice(candidates)]


def format_chat_tokens(
    tokenizer: BPETokenizer,
    turns: Sequence[tuple[str, str]],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> tuple[list[int], list[int]]:
    """Encode a multi-turn conversation into (token_ids, loss_mask) using exact §5.2d template.

    Template (literal newlines included):
      <|bos|><|system|>\\n{system}<|eot|>\\n
      <|user|>\\n{user_1}<|eot|>\\n
      <|assistant|>\\n{assistant_1}<|eot|>\\n
      ...
      <|assistant|>\\n{assistant_k}<|eot|><|eos|>

    `loss_mask[i] == 1` ONLY for assistant response tokens and the `<|eot|>` closing each
    assistant turn. System, user, headers, `<|bos|>`, and trailing `<|eos|>` have mask 0.
    """
    if not turns:
        raise ValueError("Conversation must have at least one (user, assistant) turn")

    nl = tokenizer.encode("\n", allow_special=False)
    ids: list[int] = [
        BOS_ID,
        SYSTEM_ID,
        *nl,
        *tokenizer.encode(system_prompt, allow_special=False),
        EOT_ID,
        *nl,
    ]
    mask: list[int] = [0] * len(ids)

    n_turns = len(turns)
    for idx, (user_msg, assistant_msg) in enumerate(turns):
        user_prefix = [
            USER_ID,
            *nl,
            *tokenizer.encode(user_msg, allow_special=False),
            EOT_ID,
            *nl,
            ASSISTANT_ID,
            *nl,
        ]
        ids.extend(user_prefix)
        mask.extend([0] * len(user_prefix))

        asst_tokens = [*tokenizer.encode(assistant_msg, allow_special=False), EOT_ID]
        ids.extend(asst_tokens)
        mask.extend([1] * len(asst_tokens))

        if idx < n_turns - 1:
            ids.extend(nl)
            mask.extend([0] * len(nl))

    ids.append(EOS_ID)
    mask.append(0)
    return ids, mask


def format_chat_prompt_ids(
    tokenizer: BPETokenizer,
    history: Sequence[tuple[str, str]],
    user_message: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[int]:
    """Encode system + past turns + current user prompt ending at `<|assistant|>\\n`."""
    nl = tokenizer.encode("\n", allow_special=False)
    ids: list[int] = [
        BOS_ID,
        SYSTEM_ID,
        *nl,
        *tokenizer.encode(system_prompt, allow_special=False),
        EOT_ID,
        *nl,
    ]
    for prev_user, prev_asst in history:
        ids.extend(
            [
                USER_ID,
                *nl,
                *tokenizer.encode(prev_user, allow_special=False),
                EOT_ID,
                *nl,
                ASSISTANT_ID,
                *nl,
                *tokenizer.encode(prev_asst, allow_special=False),
                EOT_ID,
                *nl,
            ]
        )
    ids.extend(
        [
            USER_ID,
            *nl,
            *tokenizer.encode(user_message, allow_special=False),
            EOT_ID,
            *nl,
            ASSISTANT_ID,
            *nl,
        ]
    )
    return ids


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "mini-llm/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest


def _iter_parquet_stories(parquet_path: Path, max_stories: int) -> Iterator[str]:
    """Lazily import pyarrow and stream story strings from a TinyStories Parquet shard."""
    import pyarrow.parquet as pq  # Lazy import: never loaded during chat/generate

    pf = pq.ParquetFile(parquet_path)
    yielded = 0
    for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
        col = batch.column(0).to_pylist()
        for text in col:
            if not isinstance(text, str):
                continue
            cleaned = text.strip()
            if len(cleaned) >= 20:
                yield cleaned
                yielded += 1
                if yielded >= max_stories:
                    return


def _stream_instruct_blocks(url: str, max_blocks: int) -> list[InstructBlock]:
    """Stream TinyStoriesInstruct over HTTP and close immediately once `max_blocks` are parsed."""
    blocks: list[InstructBlock] = []
    req = urllib.request.Request(url, headers={"User-Agent": "mini-llm/0.1"})
    buffer: list[str] = []

    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace")
            if "<|endoftext|>" in line:
                before, _, after = line.partition("<|endoftext|>")
                if before:
                    buffer.append(before)
                parsed = parse_instruct_block("".join(buffer))
                buffer.clear()
                if parsed is not None:
                    blocks.append(parsed)
                    if len(blocks) >= max_blocks:
                        break
                if after.strip():
                    buffer.append(after)
            else:
                buffer.append(line)

    return blocks


def prepare_data(
    data_dir: str | Path = "data",
    max_stories: int = 180_000,
    max_val_stories: int = 4_000,
    max_sft: int = 25_000,
    max_sft_val: int = 1_500,
    seed: int = 42,
    keep_raw_parquet: bool = False,
) -> dict[str, Any]:
    """Download curated TinyStories + streamed TinyStoriesInstruct subsets into `data/raw/`."""
    raw_dir = Path(data_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_pq = raw_dir / "tinystories_train_shard0.parquet"
    val_pq = raw_dir / "tinystories_val.parquet"

    print(f"[prepare-data] Downloading TinyStories train shard 0 (~249 MB)...")
    _download_file(TINYSTORIES_TRAIN_SHARD0_URL, train_pq)
    print(f"[prepare-data] Downloading TinyStories validation shard (~10 MB)...")
    _download_file(TINYSTORIES_VAL_SHARD_URL, val_pq)

    pretrain_train_path = raw_dir / "pretrain_train.jsonl"
    pretrain_val_path = raw_dir / "pretrain_val.jsonl"

    n_train = 0
    with pretrain_train_path.open("w", encoding="utf-8") as f:
        for story in _iter_parquet_stories(train_pq, max_stories):
            f.write(json.dumps({"text": story}) + "\n")
            n_train += 1

    n_val = 0
    with pretrain_val_path.open("w", encoding="utf-8") as f:
        for story in _iter_parquet_stories(val_pq, max_val_stories):
            f.write(json.dumps({"text": story}) + "\n")
            n_val += 1

    if not keep_raw_parquet:
        train_pq.unlink(missing_ok=True)
        val_pq.unlink(missing_ok=True)

    print(f"[prepare-data] Streaming TinyStoriesInstruct train (stopping at {max_sft} blocks)...")
    sft_train_blocks = _stream_instruct_blocks(TINYSTORIES_INSTRUCT_TRAIN_URL, max_sft)
    print(f"[prepare-data] Streaming TinyStoriesInstruct valid (stopping at {max_sft_val} blocks)...")
    sft_val_blocks = _stream_instruct_blocks(TINYSTORIES_INSTRUCT_VAL_URL, max_sft_val)

    rng = random.Random(seed)
    sft_train_path = raw_dir / "sft_train.jsonl"
    sft_val_path = raw_dir / "sft_val.jsonl"

    def _write_sft(path: Path, blocks: list[InstructBlock]) -> tuple[int, int]:
        single_count = 0
        two_turn_count = 0
        with path.open("w", encoding="utf-8") as f:
            for blk in blocks:
                turns = convert_instruct_block_to_turns(blk, rng)
                if len(turns) == 1:
                    single_count += 1
                else:
                    two_turn_count += 1
                f.write(json.dumps({"turns": turns}) + "\n")
        return single_count, two_turn_count

    tr_single, tr_two = _write_sft(sft_train_path, sft_train_blocks)
    va_single, va_two = _write_sft(sft_val_path, sft_val_blocks)

    stats = {
        "pretrain_train_stories": n_train,
        "pretrain_val_stories": n_val,
        "sft_train_examples": tr_single + tr_two,
        "sft_train_single_turn": tr_single,
        "sft_train_two_turn": tr_two,
        "sft_val_examples": va_single + va_two,
        "raw_dir": str(raw_dir),
    }
    return stats


def iter_raw_stories(jsonl_path: str | Path) -> Iterator[str]:
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get("text", "")
            if text:
                yield str(text)


def iter_raw_sft_turns(jsonl_path: str | Path) -> Iterator[list[tuple[str, str]]]:
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            turns = [(str(u), str(a)) for u, a in obj["turns"]]
            if turns:
                yield turns


def tokenize_pretrain_file(
    jsonl_path: str | Path,
    tokenizer: BPETokenizer,
    out_bin_path: str | Path,
) -> int:
    """Encode stories as `<|bos|> + story + <|eos|>` into flat uint16 binary file."""
    if tokenizer.vocab_size > 65535:
        raise ValueError(f"uint16 memmap requires vocab_size <= 65535, got {tokenizer.vocab_size}")

    out_path = Path(out_bin_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_tokens = 0
    chunk_buf: list[int] = []
    flush_threshold = 250_000

    with out_path.open("wb") as out_f:
        for story in iter_raw_stories(jsonl_path):
            story_ids = tokenizer.encode(story, allow_special=False)
            chunk_buf.append(BOS_ID)
            chunk_buf.extend(story_ids)
            chunk_buf.append(EOS_ID)
            if len(chunk_buf) >= flush_threshold:
                arr = np.asarray(chunk_buf, dtype=np.uint16)
                arr.tofile(out_f)
                total_tokens += len(chunk_buf)
                chunk_buf.clear()
        if chunk_buf:
            arr = np.asarray(chunk_buf, dtype=np.uint16)
            arr.tofile(out_f)
            total_tokens += len(chunk_buf)

    return total_tokens


def tokenize_sft_file(
    jsonl_path: str | Path,
    tokenizer: BPETokenizer,
    out_pt_path: str | Path,
    max_seq_len: int = 512,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, int]:
    """Encode SFT conversations, dropping examples > max_seq_len to prevent truncated `<|eot|>` / NaNs."""
    out_path = Path(out_pt_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept_ids: list[torch.Tensor] = []
    kept_masks: list[torch.Tensor] = []
    dropped = 0
    total_assistant_tokens = 0

    for turns in iter_raw_sft_turns(jsonl_path):
        ids, mask = format_chat_tokens(tokenizer, turns, system_prompt=system_prompt)
        if len(ids) > max_seq_len or sum(mask[1:]) == 0:
            dropped += 1
            continue
        kept_ids.append(torch.tensor(ids, dtype=torch.int32))
        kept_masks.append(torch.tensor(mask, dtype=torch.uint8))
        total_assistant_tokens += int(sum(mask[1:]))

    # Pack into flat contiguous tensors + offsets for fast weights_only=True loading
    offsets = [0]
    for t in kept_ids:
        offsets.append(offsets[-1] + len(t))

    flat_ids = torch.cat(kept_ids) if kept_ids else torch.empty(0, dtype=torch.int32)
    flat_masks = torch.cat(kept_masks) if kept_masks else torch.empty(0, dtype=torch.uint8)
    offsets_t = torch.tensor(offsets, dtype=torch.int64)

    payload = {
        "flat_ids": flat_ids,
        "flat_masks": flat_masks,
        "offsets": offsets_t,
        "max_seq_len": int(max_seq_len),
        "vocab_size": int(tokenizer.vocab_size),
        "system_prompt": str(system_prompt),
    }
    torch.save(payload, out_path)
    return {
        "kept": len(kept_ids),
        "dropped": dropped,
        "assistant_tokens": total_assistant_tokens,
    }


def tokenize_all_data(
    tokenizer: BPETokenizer,
    data_dir: str | Path = "data",
    max_seq_len: int = 512,
) -> dict[str, Any]:
    """Tokenize raw pretrain & SFT splits into `data/processed_v{vocab_size}/`."""
    base = Path(data_dir)
    raw_dir = base / "raw"
    proc_dir = base / f"processed_v{tokenizer.vocab_size}"
    proc_dir.mkdir(parents=True, exist_ok=True)

    pretrain_train_toks = tokenize_pretrain_file(
        raw_dir / "pretrain_train.jsonl", tokenizer, proc_dir / "pretrain_train.bin"
    )
    pretrain_val_toks = tokenize_pretrain_file(
        raw_dir / "pretrain_val.jsonl", tokenizer, proc_dir / "pretrain_val.bin"
    )
    sft_train_stats = tokenize_sft_file(
        raw_dir / "sft_train.jsonl", tokenizer, proc_dir / "sft_train.pt", max_seq_len=max_seq_len
    )
    sft_val_stats = tokenize_sft_file(
        raw_dir / "sft_val.jsonl", tokenizer, proc_dir / "sft_val.pt", max_seq_len=max_seq_len
    )
    return {
        "processed_dir": str(proc_dir),
        "pretrain_train_tokens": pretrain_train_toks,
        "pretrain_val_tokens": pretrain_val_toks,
        "sft_train": sft_train_stats,
        "sft_val": sft_val_stats,
    }


class MemmapTokenDataset:
    """Zero-RAM-bloat streaming window sampler over a flat `uint16` memmap file."""

    def __init__(self, bin_path: str | Path, seq_len: int) -> None:
        self.path = Path(bin_path)
        self.seq_len = seq_len
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.n_tokens = len(self.data)
        if self.n_tokens <= seq_len + 1:
            raise ValueError(
                f"Token file {self.path} has only {self.n_tokens} tokens, need > {seq_len + 1}"
            )

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = self.n_tokens - self.seq_len - 1
        starts = rng.integers(0, max_start, size=batch_size)
        x_np = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y_np = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in starts]).astype(np.int64)
        return (
            torch.from_numpy(x_np).to(device, non_blocking=False),
            torch.from_numpy(y_np).to(device, non_blocking=False),
        )


class SFTDataset:
    """Packed in-memory index of tokenized SFT conversations loaded with weights_only=True."""

    def __init__(self, pt_path: str | Path) -> None:
        payload = torch.load(Path(pt_path), map_location="cpu", weights_only=True)
        self.flat_ids: torch.Tensor = payload["flat_ids"]
        self.flat_masks: torch.Tensor = payload["flat_masks"]
        self.offsets: torch.Tensor = payload["offsets"]
        raw_sp = payload.get("system_prompt")
        self.system_prompt: str | None = str(raw_sp) if raw_sp is not None else None
        self.n_examples = int(len(self.offsets) - 1)
        if self.n_examples <= 0:
            raise ValueError(f"SFT dataset {pt_path} contains 0 usable examples")

    def example_length(self, idx: int) -> int:
        return int(self.offsets[idx + 1].item() - self.offsets[idx].item())

    def valid_indices_for(self, max_seq_len: int) -> tuple[list[int], int]:
        """Return (indices fitting within max_seq_len, skipped_count)."""
        kept: list[int] = []
        skipped = 0
        for idx in range(self.n_examples):
            seq_len = self.example_length(idx)
            # Causal shift uses ids[:-1] (length seq_len - 1 <= max_seq_len)
            if seq_len >= 2 and (seq_len - 1) <= max_seq_len:
                kept.append(idx)
            else:
                skipped += 1
        return kept, skipped

    def __len__(self) -> int:
        return self.n_examples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = int(self.offsets[idx].item())
        end = int(self.offsets[idx + 1].item())
        return self.flat_ids[start:end], self.flat_masks[start:end]


def collate_sft_batch(
    examples: Sequence[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    pad_id: int = PAD_ID,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build dynamically right-padded `(inputs, targets)` tensors with assistant-only loss masking.

    Causal LM shift alignment:
      input[t]  = seq[t]
      target[t] = seq[t + 1] if mask[t + 1] == 1 else -100
    """
    max_input_len = max(len(ids) - 1 for ids, _ in examples)
    bsz = len(examples)
    x = torch.full((bsz, max_input_len), pad_id, dtype=torch.long)
    y = torch.full((bsz, max_input_len), -100, dtype=torch.long)

    for row, (ids, mask) in enumerate(examples):
        seq_len = len(ids) - 1
        x[row, :seq_len] = ids[:-1].long()
        shifted_targets = ids[1:].long()
        shifted_mask = mask[1:].bool()
        y[row, :seq_len] = torch.where(shifted_mask, shifted_targets, torch.full_like(shifted_targets, -100))

    return x.to(device), y.to(device)
