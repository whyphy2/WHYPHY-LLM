"""Byte-Level BPE tokenizer written from scratch in pure Python.

Token ID layout (non-overlapping, zero <unk> for any UTF-8 text):
  0..6               : Fixed special control tokens
  7..262             : 256 raw UTF-8 byte values (token_id = byte + 7)
  263..vocab_size-1  : Learned BPE merge tokens
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|eot|>",
)

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SYSTEM_ID = 3
USER_ID = 4
ASSISTANT_ID = 5
EOT_ID = 6

SPECIAL_TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
ID_TO_SPECIAL_TOKEN: dict[int, str] = {idx: tok for idx, tok in enumerate(SPECIAL_TOKENS)}

BYTE_OFFSET = len(SPECIAL_TOKENS)  # 7
MERGE_OFFSET = BYTE_OFFSET + 256  # 263

# Partition-complete pre-tokenizer: "".join(PRETOKEN_PATTERN.findall(s)) == s for all UTF-8 strings.
PRETOKEN_PATTERN = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\n+|[^\S\n]+")
SPECIAL_SPLIT_PATTERN = re.compile("(" + "|".join(re.escape(tok) for tok in SPECIAL_TOKENS) + ")")


def _apply_merge_to_seq(seq: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Replace all non-overlapping occurrences of `pair` in `seq` with `new_id`."""
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    """Deterministic Byte-Level BPE tokenizer with explicit control tokens."""

    def __init__(self, merges: Sequence[tuple[int, int]] | None = None) -> None:
        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for (a, b) in (merges or [])]
        self._merge_ranks: dict[tuple[int, int], int] = {}
        self._pair_to_id: dict[tuple[int, int], int] = {}
        self._id_to_bytes: dict[int, bytes] = {BYTE_OFFSET + b: bytes([b]) for b in range(256)}
        self._encode_cache: dict[str, tuple[int, ...]] = {}
        self._max_cache_size = 100_000

        for rank, pair in enumerate(self.merges):
            new_id = MERGE_OFFSET + rank
            a, b = pair
            self._merge_ranks[pair] = rank
            self._pair_to_id[pair] = new_id
            self._id_to_bytes[new_id] = self._id_to_bytes[a] + self._id_to_bytes[b]

    @property
    def vocab_size(self) -> int:
        return MERGE_OFFSET + len(self.merges)

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def bos_id(self) -> int:
        return BOS_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    @property
    def eot_id(self) -> int:
        return EOT_ID

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 4096,
        max_chars: int = 12_000_000,
        seed: int = 42,
    ) -> BPETokenizer:
        """Train a deterministic Byte-Level BPE tokenizer from an iterable of strings.

        Uses frequency-weighted unique pre-tokenized chunks and an inverted pair index
        so training 4,096 tokens on ~12M chars finishes in seconds in pure Python.
        """
        if vocab_size <= MERGE_OFFSET:
            raise ValueError(f"vocab_size must be > {MERGE_OFFSET}, got {vocab_size}")

        # Collect bounded sample deterministically
        rng = random.Random(seed)
        collected: list[str] = []
        total_chars = 0
        for text in texts:
            if not text:
                continue
            collected.append(text)
            total_chars += len(text)
            if total_chars >= max_chars:
                break

        rng.shuffle(collected)

        # Count unique pre-tokenized chunks
        chunk_str_counts: Counter[str] = Counter()
        for text in collected:
            chunk_str_counts.update(PRETOKEN_PATTERN.findall(text))

        # Represent each unique chunk as tuple of initial byte token IDs
        words: list[tuple[int, ...]] = []
        freqs: list[int] = []
        for chunk, freq in sorted(chunk_str_counts.items()):
            token_seq = tuple(b + BYTE_OFFSET for b in chunk.encode("utf-8"))
            if len(token_seq) >= 2:
                words.append(token_seq)
                freqs.append(freq)

        # Build initial pair counts and inverted index: pair -> set of word indices
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for idx, seq in enumerate(words):
            f = freqs[idx]
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                pair_counts[pair] += f
                pair_to_words[pair].add(idx)

        target_merges = vocab_size - MERGE_OFFSET
        merges: list[tuple[int, int]] = []

        for rank in range(target_merges):
            # Drop exhausted pairs lazily
            best_pair: tuple[int, int] | None = None
            best_key: tuple[int, int, int] | None = None
            for pair, count in pair_counts.items():
                if count <= 0:
                    continue
                # Deterministic tie-breaking: highest count, then lexicographically smallest (a, b)
                key = (count, -pair[0], -pair[1])
                if best_key is None or key > best_key:
                    best_key = key
                    best_pair = pair

            if best_pair is None or best_key is None or best_key[0] < 2:
                break

            new_id = MERGE_OFFSET + rank
            merges.append(best_pair)

            affected_indices = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)

            for idx in affected_indices:
                old_seq = words[idx]
                f = freqs[idx]
                # Remove old pair contributions for this word
                for i in range(len(old_seq) - 1):
                    p = (old_seq[i], old_seq[i + 1])
                    if p != best_pair:
                        new_count = pair_counts.get(p, 0) - f
                        if new_count <= 0:
                            pair_counts.pop(p, None)
                        else:
                            pair_counts[p] = new_count
                        s = pair_to_words.get(p)
                        if s is not None:
                            s.discard(idx)

                new_seq = _apply_merge_to_seq(old_seq, best_pair, new_id)
                words[idx] = new_seq

                # Add new pair contributions for this word
                for i in range(len(new_seq) - 1):
                    p = (new_seq[i], new_seq[i + 1])
                    pair_counts[p] += f
                    pair_to_words[p].add(idx)

        return cls(merges=merges)

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        cached = self._encode_cache.get(chunk)
        if cached is not None:
            return cached

        seq: list[int] = [b + BYTE_OFFSET for b in chunk.encode("utf-8")]
        if len(seq) >= 2 and self._merge_ranks:
            while len(seq) >= 2:
                best_pair: tuple[int, int] | None = None
                best_rank: int | None = None
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    rank = self._merge_ranks.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                new_id = self._pair_to_id[best_pair]
                a, b = best_pair
                merged: list[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(seq[i])
                        i += 1
                seq = merged

        result = tuple(seq)
        if len(self._encode_cache) < self._max_cache_size:
            self._encode_cache[chunk] = result
        return result

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in PRETOKEN_PATTERN.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Encode a string into token IDs.

        By default (`allow_special=False`), literal special token strings like `<|eot|>`
        inside user text are byte-encoded safely rather than interpreted as control tokens.
        """
        if not text:
            return []
        if not allow_special:
            return self._encode_plain(text)

        ids: list[int] = []
        for part in SPECIAL_SPLIT_PATTERN.split(text):
            if not part:
                continue
            special_id = SPECIAL_TOKEN_TO_ID.get(part)
            if special_id is not None:
                ids.append(special_id)
            else:
                ids.extend(self._encode_plain(part))
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = False) -> str:
        """Decode token IDs back into a UTF-8 string."""
        parts: list[str] = []
        byte_buf = bytearray()

        for raw_id in ids:
            tid = int(raw_id)
            if tid in ID_TO_SPECIAL_TOKEN:
                if byte_buf:
                    parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                if not skip_special:
                    parts.append(ID_TO_SPECIAL_TOKEN[tid])
            elif tid in self._id_to_bytes:
                byte_buf.extend(self._id_to_bytes[tid])
            else:
                raise ValueError(f"Unknown token ID {tid} (vocab_size={self.vocab_size})")

        if byte_buf:
            parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def token_display(self, token_id: int) -> str:
        """Human-readable representation of a single token ID for CLI inspection."""
        tid = int(token_id)
        if tid in ID_TO_SPECIAL_TOKEN:
            return ID_TO_SPECIAL_TOKEN[tid]
        raw = self._id_to_bytes.get(tid)
        if raw is None:
            return f"<invalid:{tid}>"
        text = raw.decode("utf-8", errors="replace")
        return repr(text)

    def inspect_tokens(self, text: str, allow_special: bool = False) -> list[tuple[int, str, int]]:
        """Return list of (token_id, display_piece, byte_len) for a text string."""
        ids = self.encode(text, allow_special=allow_special)
        out: list[tuple[int, str, int]] = []
        for tid in ids:
            byte_len = 0 if tid in ID_TO_SPECIAL_TOKEN else len(self._id_to_bytes[tid])
            out.append((tid, self.token_display(tid), byte_len))
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain primitives (safe for JSON and torch.load(weights_only=True))."""
        return {
            "vocab_size": self.vocab_size,
            "special_tokens": list(SPECIAL_TOKENS),
            "merges": [[a, b] for (a, b) in self.merges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BPETokenizer:
        specials = tuple(data.get("special_tokens", SPECIAL_TOKENS))
        if specials != SPECIAL_TOKENS:
            raise ValueError(f"Incompatible special_tokens: expected {SPECIAL_TOKENS}, got {specials}")
        merges = [(int(pair[0]), int(pair[1])) for pair in data.get("merges", [])]
        return cls(merges=merges)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
